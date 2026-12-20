"""Run the archived FastViT ablation on a freshly prepared dataset."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import inspect
import json
from pathlib import Path

import torch
from torch import nn

import benchmark_backbones
import fastvit_flower_specialized
import train_fastvit900_specialized as archived
import train_fastvit900_staged as staged
import train_flower900_benchmark as comparison
from fastvit_flower_specialized import FastViTFlowerSpecialized


EXPECTED_PARAMETERS = {
    "baseline": 2087475,
    "pscf": 2192980,
    "fsag": 2161997,
    "pscf_fsag": 2267502,
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), "utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text("utf-8"))


def metadata(data):
    classes = [r["label"] for r in read_json(data / "classes.json")]
    with (data / "annotations.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: r["relative_path"])
    if len(classes) != 3:
        raise ValueError("The archived specialized model requires three classes")
    if len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Image identifiers must be unique")
    groups = {}
    for row in rows:
        previous = groups.setdefault(row["group_id"], row["split"])
        if previous != row["split"]:
            raise ValueError("A source group crosses dataset partitions")
    return classes, rows


def validate_cache(cache, rows, classes, split):
    selected = [r for r in rows if r["split"] == split]
    if cache["image_ids"] != [r["image_id"] for r in selected]:
        raise ValueError(f"{split} feature cache belongs to another dataset")
    if cache["labels"].tolist() != [classes.index(r["label"]) for r in selected]:
        raise ValueError(f"{split} cached labels differ from annotations")
    if cache["groups"] != [r["group_id"] for r in selected]:
        raise ValueError(f"{split} cached groups differ from annotations")
    if len(cache["features"]) != len(selected):
        raise ValueError(f"{split} feature count differs from annotations")


def input_protocol(args, classes):
    prior = read_json(args.comparison / "protocol.json")
    if comparison.package_path(prior["data"]) != args.data.resolve():
        raise ValueError("Comparison was trained on another dataset")
    if prior["classes"] != classes or prior["epochs_per_phase"] != args.epochs:
        raise ValueError("Comparison classes or training budget differ")
    if prior["seeds"] != args.seeds:
        raise ValueError("Comparison seed list differs")
    dataset_hashes = {
        name: sha(args.data / name)
        for name in ("annotations.csv", "classes.json", "checksums.sha256", "split_spec.json")
    }
    for name, digest in prior["dataset_hashes"].items():
        if dataset_hashes.get(name) != digest:
            raise ValueError("Comparison dataset changed")
    index = read_json(args.comparison / "cache_index.json")
    cache_hashes = {}
    for split in ("train", "val"):
        name = f"fastvit_t8_{split}_prefix.pt"
        cache_hashes[name] = sha(args.comparison / name)
        if cache_hashes[name] != index[name]:
            raise ValueError("Comparison feature cache changed")
    prior_runs = read_json(args.comparison / "validation_runs.json")
    head_hashes = {}
    for seed in args.seeds:
        run = next(r for r in prior_runs if
                   (r["name"], r["variant"], r["seed"]) == ("fastvit_t8", "frozen", seed))
        path = args.comparison / run["checkpoint"]
        head_hashes[path.name] = sha(path)
        if head_hashes[path.name] != run["checkpoint_sha256"]:
            raise ValueError("A phase-A head changed")
    source_paths = [Path(__file__).resolve()] + [
        Path(inspect.getfile(module)).resolve() for module in (
            archived, staged, fastvit_flower_specialized,
            comparison, benchmark_backbones,
        )
    ]
    weight = Path(staged.WEIGHTS)
    if sha(weight) != prior["weights"]["fastvit_t8"]["sha256"]:
        raise ValueError("Ablation and comparison use different ImageNet weights")
    return {
        "dataset": comparison.relative_path(args.data),
        "classes": classes,
        "dataset_hashes": dataset_hashes,
        "comparison": comparison.relative_path(args.comparison),
        "comparison_protocol_sha256": sha(args.comparison / "protocol.json"),
        "cache_hashes": cache_hashes,
        "phase_a_head_hashes": head_hashes,
        "source_hashes": {comparison.relative_path(path): sha(path) for path in source_paths},
        "pretrained_weight": comparison.relative_path(weight),
        "pretrained_weight_sha256": sha(weight),
        "epochs": args.epochs,
        "seeds": args.seeds,
        "variants": list(archived.VARIANTS),
        "optimizer": "AdamW",
        "weight_decay": 1e-4,
        "batch_size": 128,
        "head_lr": 5e-5,
        "tail_lr": 2e-6,
        "module_lr": 5e-4,
        "scheduler": "CosineAnnealingLR",
        "label_smoothing": .05,
        "gradient_clip": 1.0,
        "consistency_temperature": 2,
        "consistency_weight": .25,
        "amp": False,
        "bn_running_stats_frozen": True,
        "bn_affine_trainable": True,
        "independent_pristine_tail_per_run": True,
        "selection": "earliest highest validation macro-F1 including epoch zero",
        "torch": str(torch.__version__),
        "timm": str(__import__("timm").__version__),
    }


def pristine_tail(device):
    backbone = staged.load_backbone()
    tail = nn.Sequential(backbone.stages[3], backbone.final_conv).to(device).eval()
    return tail


def load_model(pristine, warm_state, variant, state, device):
    model = FastViTFlowerSpecialized(copy.deepcopy(pristine), warm_state, variant).to(device)
    model.load_state_dict(state, strict=True)
    return model.eval()


def train(args, device, classes, rows, protocol):
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists():
        if not args.resume:
            raise FileExistsError("Use --resume for an existing ablation directory")
        if read_json(protocol_path) != protocol:
            raise ValueError("Resume inputs, code, or configuration changed")
    else:
        if any(args.output.iterdir()):
            raise FileExistsError("Choose a fresh ablation directory")
        write_json(protocol_path, protocol)
    lock_path = args.output / "selection_lock.json"
    if lock_path.exists():
        validate_lock(args.output)
        print("Ablation training already complete", flush=True)
        return
    caches = {}
    for split in ("train", "val"):
        cache = torch.load(args.comparison / f"fastvit_t8_{split}_prefix.pt",
                           map_location="cpu", weights_only=True)
        validate_cache(cache, rows, classes, split)
        caches[split] = (cache["features"].to(device), cache["labels"].to(device))
    pristine = pristine_tail(device)
    runs_path = args.output / "run_results.json"
    runs = read_json(runs_path) if runs_path.exists() else []
    done = {(r["variant"], r["seed"]) for r in runs}
    if len(done) != len(runs):
        raise ValueError("Duplicate ablation runs in resume metadata")
    for run in runs:
        if sha(args.output / run["checkpoint"]) != run["checkpoint_sha256"]:
            raise ValueError("A completed checkpoint changed")
    phase_a_runs = read_json(args.comparison / "validation_runs.json")
    for variant in archived.VARIANTS:
        for seed in args.seeds:
            if (variant, seed) in done:
                continue
            warm_state = torch.load(
                args.comparison / f"fastvit_t8_frozen_seed{seed}.pth",
                map_location="cpu", weights_only=True,
            )["state_dict"]
            # The fixed archive resets the tail for each independent experiment.
            run = archived.run_one(variant, seed, copy.deepcopy(pristine), warm_state,
                                   caches["train"], caches["val"], args, args.output)
            phase_a = next(r for r in phase_a_runs if
                           (r["name"], r["variant"], r["seed"]) ==
                           ("fastvit_t8", "frozen", seed))
            if run["initial_validation"] != phase_a["validation"]:
                raise AssertionError("Ablation initialization differs from phase A")
            if run["trainable_parameters"] != EXPECTED_PARAMETERS[variant]:
                raise AssertionError("Trainable parameter count differs from fixed archive")
            checkpoint_path = args.output / run["checkpoint"]
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model = load_model(pristine, warm_state, variant, checkpoint["state_dict"], device)
            # Report the selected state, not the final epoch returned by the old helper.
            run["last_epoch_validation"] = run["validation"]
            run["validation"] = staged.metric(archived.infer(model, caches["val"][0]),
                                               caches["val"][1], len(classes))
            checkpoint.update({
                "classes": classes,
                "dataset_hashes": protocol["dataset_hashes"],
                "protocol_sha256": sha(protocol_path),
                "validation": run["validation"],
                "epochs_trained": args.epochs,
                "trainable_parameters": run["trainable_parameters"],
            })
            torch.save(checkpoint, checkpoint_path)
            run["checkpoint_sha256"] = sha(checkpoint_path)
            run["independent_tail_per_run"] = True
            run["bn_affine_trainable"] = True
            run["epochs_trained"] = args.epochs
            runs.append(run)
            write_json(runs_path, runs)
            del model, checkpoint
            if device.type == "cuda":
                torch.cuda.empty_cache()
    summary = archived.aggregate(runs, "validation")
    write_json(args.output / "validation_summary.json", summary)
    write_json(args.output / "summary.json", {
        "dataset": comparison.relative_path(args.data),
        "training": {
            "backbone": "FastViT-T8", "variants": list(archived.VARIANTS),
            "epochs": args.epochs, "seeds": args.seeds,
            "same_config": True, "independent_tail_per_run": True,
            "mode": "warm-start final-stage fine-tuning with frozen BN",
        },
        "models": summary,
    })
    write_json(lock_path, {
        "protocol_sha256": sha(protocol_path),
        "run_results_sha256": sha(runs_path),
        "validation_summary_sha256": sha(args.output / "validation_summary.json"),
        "selected_checkpoints": {r["checkpoint"]: r["checkpoint_sha256"] for r in runs},
        "test_seen_this_training": False,
        "selection": protocol["selection"],
    })


def validate_lock(output):
    lock = read_json(output / "selection_lock.json")
    for name, key in (
        ("protocol.json", "protocol_sha256"),
        ("run_results.json", "run_results_sha256"),
        ("validation_summary.json", "validation_summary_sha256"),
    ):
        if sha(output / name) != lock[key]:
            raise ValueError("A validation selection lock input changed")
    for name, digest in lock["selected_checkpoints"].items():
        if sha(output / name) != digest:
            raise ValueError("A selected checkpoint changed")
    return lock


def evaluate(args, device, classes, rows, protocol):
    if read_json(args.output / "protocol.json") != protocol:
        raise ValueError("Evaluation inputs differ from training")
    lock = validate_lock(args.output)
    destination = args.output / "evaluation.json"
    if destination.exists():
        if not args.resume:
            raise FileExistsError("Evaluation already exists")
        print("Ablation test evaluation already complete", flush=True)
        return
    runs = read_json(args.output / "run_results.json")
    expected = {(variant, seed) for variant in archived.VARIANTS for seed in args.seeds}
    if {(r["variant"], r["seed"]) for r in runs} != expected:
        raise ValueError("All ablation runs must finish before testing")
    prefix, unused_tail, unused_dim = benchmark_backbones.split_backbone("fastvit_t8")
    del unused_tail, unused_dim
    prefix = prefix.to(device)
    # Test features are opened only after validation selection has been locked.
    cache = comparison.extract(args.data, rows, classes, "test", prefix,
                               device, args.output, "fastvit_t8")
    validate_cache(cache, rows, classes, "test")
    del prefix
    x, y = cache["features"].to(device), cache["labels"].to(device)
    pristine = pristine_tail(device)
    tested = []
    predictions = []
    for run in runs:
        checkpoint = torch.load(args.output / run["checkpoint"], map_location="cpu", weights_only=True)
        warm = {"weight": checkpoint["state_dict"]["head.weight"],
                "bias": checkpoint["state_dict"]["head.bias"]}
        model = load_model(pristine, warm, run["variant"], checkpoint["state_dict"], device)
        logits = archived.infer(model, x)
        guessed = logits.argmax(1).cpu().tolist()
        test = staged.metric(logits, y, len(classes))
        tested.append({**{key: run[key] for key in (
            "variant", "seed", "best_epoch", "trainable_parameters", "checkpoint", "checkpoint_sha256",
        )}, "test": test, "predictions": guessed})
        for image_id, actual, guess in zip(cache["image_ids"], cache["labels"].tolist(), guessed):
            predictions.append({
                "variant": run["variant"], "seed": run["seed"], "image_id": image_id,
                "true_index": actual, "true_label": classes[actual],
                "predicted_index": guess, "predicted_label": classes[guess],
                "correct": int(actual == guess),
            })
        del model, logits, checkpoint
    payload = {
        "classes": classes,
        "test_image_count": len(y),
        "selection": lock,
        "summary": archived.aggregate(tested, "test"),
        "runs": tested,
        "test_image_ids": cache["image_ids"],
        "test_labels": cache["labels"].tolist(),
        "test_groups": cache["groups"],
        "test_cache_sha256": sha(args.output / "fastvit_t8_test_prefix.pt"),
        "test_used_for_checkpoint_selection": False,
    }
    with (args.output / "test_predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    write_json(destination, payload)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("train", "evaluate", "all"), default="all")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs != 150 or args.seeds != [11, 22, 33]:
        raise ValueError("This reproduction preserves 150 epochs and seeds 11, 22, 33")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes, rows = metadata(args.data)
    protocol = input_protocol(args, classes)
    if args.phase in ("train", "all"):
        train(args, device, classes, rows, protocol)
    if args.phase in ("evaluate", "all"):
        evaluate(args, device, classes, rows, protocol)


if __name__ == "__main__":
    main()
