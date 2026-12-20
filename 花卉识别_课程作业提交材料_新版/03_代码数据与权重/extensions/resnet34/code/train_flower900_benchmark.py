"""ResNet-34 reproduction runner derived after training; original sources retained separately."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import os
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision import transforms

from resnet34_adapter import MODELS, SPECS, WarmClassifier, split_backbone, weight_path

ROOT = Path(__file__).resolve().parents[1]
DATA = (ROOT / "../../data/new_flowers_70_15_15").resolve()
SOURCES = [
    Path(__file__),
    Path(__file__).with_name("resnet34_adapter.py"),
]

def package_path(value):
    return (ROOT / value).resolve()


def relative_path(value):
    return Path(os.path.relpath(Path(value).resolve(), ROOT)).as_posix()


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def metadata(data):
    names = [r["label"] for r in json.loads((data / "classes.json").read_text("utf-8"))]
    with (data / "annotations.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = sorted(csv.DictReader(handle), key=lambda r: r["relative_path"])
    if not rows or len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Expected nonempty data with unique image IDs")
    if set(r["label"] for r in rows) != set(names):
        raise ValueError("Class metadata differs from annotation labels")
    if any(r["split"] not in ("train", "val", "test") for r in rows):
        raise ValueError("Unknown dataset partition")
    groups = defaultdict(set)
    duplicate_splits = defaultdict(set)
    for row in rows:
        groups[row["group_id"]].add(row["split"])
        duplicate_splits[row["sha256"]].add(row["split"])
    if any(len(v) != 1 for v in groups.values()):
        raise ValueError("Cross-partition source group")
    if any(len(v) != 1 for v in duplicate_splits.values()):
        raise ValueError("Cross-partition duplicate image")
    counts = Counter((r["label"], r["split"]) for r in rows)
    spec = json.loads((data / "split_spec.json").read_text("utf-8"))
    expected = spec["counts_per_class"]
    for name in names:
        class_expected = expected[name] if name in expected else expected
        if [counts[(name, s)] for s in ("train", "val", "test")] != [
            class_expected[s] for s in ("train", "val", "test")
        ]:
            raise ValueError("Unexpected class counts")
    return names, rows


@torch.no_grad()
def extract(data, rows, names, split, prefix, device, output, model_name):
    Image.MAX_IMAGE_PIXELS = 200_000_000
    transform = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
    ])
    selected = [r for r in rows if r["split"] == split]
    features = []
    for start in range(0, len(selected), 64):
        images = []
        for row in selected[start:start + 64]:
            path = data / row["relative_path"]
            if sha(path) != row["sha256"]:
                raise ValueError(f"Changed image: {path}")
            with Image.open(path) as image:
                images.append(transform(image.convert("RGB")))
        features.append(prefix(torch.stack(images).to(device)).cpu())
    payload = {
        "features": torch.cat(features),
        "labels": torch.tensor([names.index(r["label"]) for r in selected]),
        "image_ids": [r["image_id"] for r in selected],
        "groups": [r["group_id"] for r in selected],
    }
    path = output / f"{model_name}_{split}_prefix.pt"
    torch.save(payload, path)
    print(f"cached {model_name}/{split}: {list(payload['features'].shape)}", flush=True)
    return payload


def metric(logits, labels, classes):
    matrix = np.zeros((classes, classes), dtype=np.int64)
    true = labels.cpu().tolist()
    predictions = logits.argmax(-1).cpu().tolist()
    for a, b in zip(true, predictions):
        matrix[a, b] += 1
    f1s = []
    for k in range(classes):
        tp = matrix[k, k]
        f1s.append(2 * tp / max(1, matrix[k].sum() + matrix[:, k].sum()))
    return {
        "accuracy": float(matrix.trace() / matrix.sum()),
        "macro_f1": float(np.mean(f1s)),
        "macro_recall": float(np.mean([matrix[i, i] / max(1, matrix[i].sum()) for i in range(classes)])),
        "per_class_recall": [float(matrix[i, i] / max(1, matrix[i].sum())) for i in range(classes)],
        "confusion_matrix": matrix.tolist(),
    }


@torch.no_grad()
def infer(model, features):
    model.eval()
    return torch.cat([model(x) for x in features.split(128)])


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cold_fit(name, seed, train, val, dimension, classes, args, parameters):
    seed_all(seed)
    x, y = train
    vx, vy = val
    model = nn.Linear(dimension, classes).to(x.device)
    initial_hash = hashlib.sha256(model.weight.detach().cpu().numpy().tobytes()).hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    generator = torch.Generator().manual_seed(10000 + seed)
    best, epoch_best, best_score = None, 0, -1
    history, start = [], time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(y), generator=generator).to(x.device)
        losses = []
        for ids in order.split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[ids]), y[ids], label_smoothing=.05)
            if not torch.isfinite(loss):
                raise FloatingPointError(name)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            losses.append(loss.detach() * len(ids))
        schedule.step()
        score = metric(infer(model, vx), vy, classes)
        history.append({
            "epoch": epoch, "train_loss": float(torch.stack(losses).sum() / len(y)),
            "val_accuracy": score["accuracy"], "val_macro_f1": score["macro_f1"],
            "val_macro_recall": score["macro_recall"],
        })
        if score["macro_f1"] > best_score:
            best_score, epoch_best = score["macro_f1"], epoch
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch in (1, 50, 100, args.epochs):
            print(f"frozen {name} seed={seed} epoch={epoch} val_f1={score['macro_f1']:.4f}", flush=True)
    model.load_state_dict(best)
    path = args.output / f"{name}_frozen_seed{seed}.pth"
    torch.save({"name": name, "variant": "frozen", "seed": seed, "state_dict": best}, path)
    return {
        "name": name, "variant": "frozen", "seed": seed, "best_epoch": epoch_best,
        "validation": metric(infer(model, vx), vy, classes), "history": history,
        "checkpoint": path.name, "checkpoint_sha256": sha(path),
        "trainable_parameters": sum(p.numel() for p in model.parameters()),
        "backbone_parameters": parameters, "feature_dimension": dimension,
        "initial_head_sha256": initial_hash, "seconds": time.perf_counter() - start,
    }


def warm_fit(name, seed, variant, tail, warm_state, train, val, classes, args, parameters):
    seed_all(seed)
    x, y = train
    vx, vy = val
    model = WarmClassifier(tail, warm_state, x, detail=variant == "warm_detail").to(x.device)
    teacher = infer(model, x).detach()
    initial = metric(infer(model, vx), vy, classes)
    best_score, epoch_best = initial["macro_f1"], 0
    best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bn_before = {
        k: v.detach().cpu().clone() for k, v in model.tail.state_dict().items()
        if "running_" in k or "num_batches_tracked" in k
    }
    tail_params = [p for p in model.tail.parameters() if p.requires_grad]
    groups = [
        {"params": tail_params, "lr": 2e-6},
        {"params": model.head.parameters(), "lr": 5e-5},
    ]
    if model.detail is not None:
        groups.append({"params": model.detail.parameters(), "lr": 5e-4})
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    generator = torch.Generator().manual_seed(10000 + seed)
    history, start = [], time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(y), generator=generator).to(x.device)
        losses = []
        for ids in order.split(128):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[ids])
            supervised = F.cross_entropy(logits, y[ids], label_smoothing=.05)
            consistency = 4 * F.kl_div(
                F.log_softmax(logits / 2, -1), F.softmax(teacher[ids] / 2, -1),
                reduction="batchmean",
            )
            loss = supervised + .25 * consistency
            if not torch.isfinite(loss):
                raise FloatingPointError(name)
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1)
            optimizer.step()
            losses.append(loss.detach() * len(ids))
        schedule.step()
        score = metric(infer(model, vx), vy, classes)
        history.append({
            "epoch": epoch, "train_loss": float(torch.stack(losses).sum() / len(y)),
            "val_accuracy": score["accuracy"], "val_macro_f1": score["macro_f1"],
            "val_macro_recall": score["macro_recall"],
        })
        if score["macro_f1"] > best_score:
            best_score, epoch_best = score["macro_f1"], epoch
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch in (1, 50, 100, args.epochs):
            print(f"{variant} {name} seed={seed} epoch={epoch} val_f1={score['macro_f1']:.4f}", flush=True)
    if any(not torch.equal(value.cpu(), bn_before[key]) for key, value in model.tail.state_dict().items() if key in bn_before):
        raise AssertionError("BN statistics changed")
    model.load_state_dict(best)
    path = args.output / f"{name}_{variant}_seed{seed}.pth"
    torch.save({
        "name": name, "variant": variant, "seed": seed, "state_dict": best,
        "best_epoch": epoch_best,
    }, path)
    return {
        "name": name, "variant": variant, "seed": seed, "best_epoch": epoch_best,
        "initial_validation": initial, "validation": metric(infer(model, vx), vy, classes),
        "history": history, "checkpoint": path.name, "checkpoint_sha256": sha(path),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "backbone_parameters": parameters, "feature_dimension": warm_state["weight"].shape[1],
        "bn_statistics_unchanged": True, "seconds": time.perf_counter() - start,
    }


def aggregate(runs, key):
    summary = []
    for name, variant in dict.fromkeys((r["name"], r["variant"]) for r in runs):
        subset = [r for r in runs if (r["name"], r["variant"]) == (name, variant)]
        row = {
            "name": name, "display": SPECS[name]["display"], "year": SPECS[name]["year"],
            "variant": variant, "seeds": [r["seed"] for r in subset],
            "backbone_parameters": subset[0]["backbone_parameters"],
            "trainable_parameters": subset[0]["trainable_parameters"],
            "feature_dimension": subset[0]["feature_dimension"],
        }
        for metric_name in ("accuracy", "macro_f1", "macro_recall"):
            values = [r[key][metric_name] for r in subset]
            row[f"{metric_name}_mean"] = float(np.mean(values))
            row[f"{metric_name}_std_ddof0"] = float(np.std(values))
        summary.append(row)
    return summary


def validate_protocol(args, protocol):
    if args.epochs != protocol["epochs_per_phase"] or args.models != protocol["models"] or args.seeds != protocol["seeds"]:
        raise ValueError("Resume settings differ from protocol")
    if args.data.resolve() != package_path(protocol["data"]):
        raise ValueError("Resume dataset differs")
    for filename, digest in protocol["dataset_hashes"].items():
        if sha(args.data / filename) != digest:
            raise ValueError("Dataset changed")
    for filename, digest in protocol["source_hashes"].items():
        if sha(package_path(filename)) != digest:
            raise ValueError("Training code changed")
    for name, info in protocol["weights"].items():
        if sha(weight_path(name)) != info["sha256"]:
            raise ValueError("Pretrained weights changed")


def screen(args, device):
    names, rows = metadata(args.data)
    if args.resume:
        protocol = json.loads((args.output / "protocol.json").read_text("utf-8"))
        validate_protocol(args, protocol)
        if (args.output / "selection_lock.json").exists():
            raise FileExistsError("Screen already finished")
    else:
        if args.output.exists():
            raise FileExistsError("Choose a fresh output directory or explicitly --resume")
        args.output.mkdir(parents=True)
        (args.output / "source_snapshot").mkdir()
        for source in SOURCES:
            shutil.copy2(source, args.output / "source_snapshot" / source.name)
        protocol = {
            "data": relative_path(args.data), "classes": names,
            "models": args.models, "seeds": args.seeds, "epochs_per_phase": args.epochs,
            "dataset_hashes": {f: sha(args.data / f) for f in ("annotations.csv", "classes.json", "checksums.sha256")},
            "source_hashes": {relative_path(s): sha(s) for s in SOURCES},
            "weights": {
                name: {"path": relative_path(weight_path(name)), "sha256": sha(weight_path(name)), **SPECS[name]}
                for name in args.models
            },
            "phase_a": "150 epochs from random linear head, frozen pretrained descriptor",
            "phase_b": "150 additional epochs; warm head from phase A; architecture-specific final semantic stage fine-tuned (see per-model cut)",
            "transform": "Resize256, CenterCrop224, ImageNet mean/std; no stochastic augmentation",
            "batch_size": 128, "optimizer": "AdamW", "weight_decay": 1e-4,
            "phase_a_lr": 5e-4, "phase_b_head_lr": 5e-5, "phase_b_tail_lr": 2e-6,
            "detail_lr": 5e-4, "label_smoothing": .05, "gradient_clip": 1,
            "warm_consistency": {"temperature": 2, "KL_weight": .25, "teacher": "fixed phase-A model"},
            "all_BN_stats_and_affine_frozen_in_phase_b": True,
            "head_selection": "validation macro-F1 only; earliest best; phase B includes epoch0",
            "architecture_selection": "validation mean macro-F1, separately within each phase",
            "torch": torch.__version__, "timm": __import__("timm").__version__,
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "amp": False, "test_previously_exposed_in_project": True,
            "extension_design": "ResNet-34-only reproduction; training formulas preserved from archived trained sources",
            "dataset_source": "campus photography",
            "pretraining_recipes_differ": True, "strict_state_dict_loading": True,
        }
        write_json(args.output / "protocol.json", protocol)
    runs_path = args.output / "validation_runs.json"
    runs = json.loads(runs_path.read_text("utf-8")) if runs_path.exists() else []
    done = {(r["name"], r["variant"], r["seed"]) for r in runs}
    for r in runs:
        if sha(args.output / r["checkpoint"]) != r["checkpoint_sha256"]:
            raise ValueError("Completed checkpoint changed")
    cache_index_path = args.output / "cache_index.json"
    cache_index = json.loads(cache_index_path.read_text("utf-8")) if cache_index_path.exists() else {}
    for name in args.models:
        prefix, tail, dimension = split_backbone(name)
        parameters = sum(p.numel() for p in prefix.parameters()) + sum(p.numel() for p in tail.parameters())
        prefix, tail = prefix.to(device), tail.to(device)
        caches = {}
        for split in ("train", "val"):
            filename = f"{name}_{split}_prefix.pt"
            path = args.output / filename
            if filename in cache_index:
                if sha(path) != cache_index[filename]:
                    raise ValueError("Cached feature file changed")
                caches[split] = torch.load(path, map_location="cpu", weights_only=True)
            else:
                caches[split] = extract(args.data, rows, names, split, prefix, device, args.output, name)
                cache_index[filename] = sha(path)
                write_json(cache_index_path, cache_index)
        x, y = caches["train"]["features"].to(device), caches["train"]["labels"].to(device)
        vx, vy = caches["val"]["features"].to(device), caches["val"]["labels"].to(device)
        descriptors, val_descriptors = infer(tail, x), infer(tail, vx)
        for seed in args.seeds:
            if (name, "frozen", seed) not in done:
                runs.append(cold_fit(name, seed, (descriptors, y), (val_descriptors, vy), dimension, len(names), args, parameters))
                write_json(runs_path, runs)
            state = torch.load(
                args.output / f"{name}_frozen_seed{seed}.pth", map_location="cpu", weights_only=True
            )["state_dict"]
            for variant in ("warm",):
                if (name, variant, seed) in done:
                    continue
                r = warm_fit(name, seed, variant, tail, state, (x, y), (vx, vy), len(names), args, parameters)
                cold = next(r for r in runs if (r["name"], r["variant"], r["seed"]) == (name, "frozen", seed))
                if abs(r["initial_validation"]["macro_f1"] - cold["validation"]["macro_f1"]) > 1e-10:
                    raise AssertionError("Warm start differs from selected frozen model")
                runs.append(r)
                write_json(runs_path, runs)
        del prefix, tail, x, y, vx, vy, descriptors, val_descriptors, caches
        if device.type == "cuda":
            torch.cuda.empty_cache()
    summary = aggregate(runs, "validation")
    ranking = {}
    for phase in ("frozen", "warm"):
        eligible = [r for r in summary if (r["variant"] == "frozen") == (phase == "frozen")]
        ranking[phase] = [
            f"{r['name']}:{r['variant']}" for r in
            sorted(eligible, key=lambda r: (-r["macro_f1_mean"], r["trainable_parameters"]))
        ]
    write_json(args.output / "validation_summary.json", summary)
    write_json(args.output / "selection_lock.json", {
        "ranking_by_validation": ranking,
        "protocol_sha256": sha(args.output / "protocol.json"),
        "validation_runs_sha256": sha(runs_path),
        "cache_index_sha256": sha(cache_index_path),
        "test_seen_this_screen": False,
    })
    print(json.dumps(summary, indent=2), flush=True)


def evaluate(args, device):
    if (args.output / "evaluation.json").exists():
        raise FileExistsError("Evaluation already exists")
    protocol = json.loads((args.output / "protocol.json").read_text("utf-8"))
    lock = json.loads((args.output / "selection_lock.json").read_text("utf-8"))
    for filename, key in [
        ("protocol.json", "protocol_sha256"), ("validation_runs.json", "validation_runs_sha256"),
        ("cache_index.json", "cache_index_sha256"),
    ]:
        if sha(args.output / filename) != lock[key]:
            raise ValueError("Locked file changed")
    args.data, args.models, args.seeds, args.epochs = (
        package_path(protocol["data"]), protocol["models"], protocol["seeds"], protocol["epochs_per_phase"]
    )
    validate_protocol(args, protocol)
    names, rows = metadata(args.data)
    old_runs = json.loads((args.output / "validation_runs.json").read_text("utf-8"))
    cache_index = json.loads((args.output / "cache_index.json").read_text("utf-8"))
    runs, test_ids, test_labels, test_groups = [], None, None, None
    for name in args.models:
        prefix, tail, dimension = split_backbone(name)
        prefix, tail = prefix.to(device), tail.to(device)
        test = extract(args.data, rows, names, "test", prefix, device, args.output, name)
        if test_ids is None:
            test_ids, test_labels, test_groups = test["image_ids"], test["labels"].tolist(), test["groups"]
        else:
            assert test["image_ids"] == test_ids and test["labels"].tolist() == test_labels
        x, y = test["features"].to(device), test["labels"].to(device)
        descriptors = infer(tail, x)
        train_path = args.output / f"{name}_train_prefix.pt"
        if sha(train_path) != cache_index[train_path.name]:
            raise ValueError("Training prefix cache changed")
        train_features = torch.load(train_path, map_location="cpu", weights_only=True)["features"].to(device)
        for old in (r for r in old_runs if r["name"] == name):
            path = args.output / old["checkpoint"]
            if sha(path) != old["checkpoint_sha256"]:
                raise ValueError("Checkpoint changed")
            state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
            if old["variant"] == "frozen":
                model = nn.Linear(dimension, len(names)).to(device)
                model.load_state_dict(state)
                logits = infer(model, descriptors)
            else:
                warm = {"weight": state["head.weight"], "bias": state["head.bias"]}
                model = WarmClassifier(tail, warm, train_features, old["variant"] == "warm_detail").to(device)
                model.load_state_dict(state, strict=True)
                logits = infer(model, x)
            runs.append({
                **{k: old[k] for k in (
                    "name", "variant", "seed", "best_epoch", "trainable_parameters",
                    "backbone_parameters", "feature_dimension",
                )},
                "test": metric(logits, y, len(names)), "predictions": logits.argmax(-1).cpu().tolist(),
                "probabilities": logits.softmax(-1).cpu().tolist(),
            })
        del prefix, tail, test, x, y, descriptors, train_features, model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_json(args.output / "evaluation.json", {
        "classes": names, "selection": lock, "summary": aggregate(runs, "test"), "runs": runs,
        "test_image_ids": test_ids, "test_labels": test_labels, "test_groups": test_groups,
        "prior_test_exposure": True,
    })
    print(json.dumps(aggregate(runs, "test"), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("screen", "evaluate"))
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds) or len(set(args.models)) != len(args.models):
        raise ValueError("Positive epoch count and unique models/seeds required")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (screen if args.phase == "screen" else evaluate)(args, device)


if __name__ == "__main__":
    main()
