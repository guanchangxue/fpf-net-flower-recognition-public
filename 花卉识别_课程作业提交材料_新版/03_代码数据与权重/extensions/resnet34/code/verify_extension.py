"""Independently audit an extended comparison archive and reload all checkpoints."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace


def read(path):
    return json.loads(path.read_text("utf-8-sig"))


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--data", type=Path)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--models-dir", type=Path, default=Path("models/comparison"))
    parser.add_argument("--output", type=Path, default=Path("results/verification.json"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    root = args.root.resolve()
    model_dir = (root / args.models_dir).resolve()
    output = (root / args.output).resolve()
    sys.path[:0] = [str(root / "code"), str(args.runtime or (root / "../../runtime").resolve())]
    import numpy as np
    import torch
    from PIL import Image
    from torch import nn
    from torchvision import transforms
    trainer = importlib.import_module("train_flower900_benchmark")
    backbone = importlib.import_module("resnet34_adapter")
    trainer.ROOT = root
    backbone.ROOT = root
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    started = time.perf_counter()
    checks = []

    def check(name, condition, **detail):
        checks.append({"check": name, "passed": bool(condition), **detail})

    def close(name, actual, expected, atol=1e-10):
        check(name, bool(np.allclose(actual, expected, atol=atol, rtol=0)),
              **({"actual": actual, "expected": expected} if not np.allclose(actual, expected, atol=atol, rtol=0) else {}))

    def metrics(logits, labels):
        matrix = np.zeros((3, 3), dtype=np.int64)
        predicted = logits.argmax(-1).cpu().tolist()
        for true, pred in zip(labels.cpu().tolist(), predicted):
            matrix[true, pred] += 1
        tp = np.diag(matrix)
        recall = tp / matrix.sum(axis=1)
        f1 = 2 * tp / (matrix.sum(axis=1) + matrix.sum(axis=0))
        return {"accuracy": float(tp.sum() / matrix.sum()),
                "macro_recall": float(recall.mean()), "macro_f1": float(f1.mean()),
                "per_class_recall": recall.tolist(), "confusion_matrix": matrix.tolist()}

    protocol = read(model_dir / "protocol.json")
    lock = read(model_dir / "selection_lock.json")
    runs = read(model_dir / "validation_runs.json")
    evaluation = read(model_dir / "evaluation.json")
    cache_index = read(model_dir / "cache_index.json")
    models = protocol["models"]
    check("ResNet-34-only active subset", models == ["resnet34"])
    check("three fixed seeds", protocol["seeds"] == [11, 22, 33])
    check("150 epochs per phase", protocol["epochs_per_phase"] == 150)
    check("previous project test exposure disclosed", protocol["test_previously_exposed_in_project"] is True and evaluation["prior_test_exposure"] is True)
    check("historical screen did not inspect test", lock["historical_screen_test_seen"] is False)
    check("subset lock disclosed as post-test export", lock["created_after_test_evaluation"] is True)
    check("locked selection copied to test evaluation", evaluation["selection"] == lock)
    for filename, lock_key in (("protocol.json", "protocol_sha256"),
                               ("validation_runs.json", "validation_runs_sha256"),
                               ("cache_index.json", "cache_index_sha256")):
        check("selection lock: " + filename, sha(model_dir / filename) == lock[lock_key])
    for relative, digest in protocol["source_hashes"].items():
        source = root / relative
        check("training source hash: " + relative, sha(source) == digest)
        snapshot = model_dir / "source_snapshot" / source.name
        check("training source snapshot: " + relative, snapshot.is_file() and sha(snapshot) == digest)
    data = args.data.resolve() if args.data else (root / protocol["data"]).resolve()
    names = [entry["label"] for entry in read(data / "classes.json")]
    check("class order", names == ["magnolia_denudata", "jacaranda_mimosifolia", "wisteria_sinensis"])
    with (data / "annotations.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: row["relative_path"])
    check("892 unique images", len(rows) == 892 and len({row["image_id"] for row in rows}) == 892)
    check("campus source for every image", all(row["source_type"] == "campus_photo" and row["campus_flag"] == "1" for row in rows))
    counts = Counter((row["label"], row["split"]) for row in rows)
    for label, expected in zip(names, ((210, 45, 45), (204, 44, 44), (210, 45, 45))):
        check("partition counts: " + label, tuple(counts[(label, s)] for s in ("train", "val", "test")) == expected)
    groups, duplicate_splits = defaultdict(set), defaultdict(set)
    for row in rows:
        groups[row["group_id"]].add(row["split"])
        duplicate_splits[row["sha256"]].add(row["split"])
        check("image hash: " + row["image_id"], sha(data / row["relative_path"]) == row["sha256"])
    check("864 recognized source groups", len(groups) == 864)
    check("source groups cannot cross partitions", all(len(v) == 1 for v in groups.values()))
    check("byte duplicates cannot cross partitions", all(len(v) == 1 for v in duplicate_splits.values()))
    check("133 recognized test source groups", len({row["group_id"] for row in rows if row["split"] == "test"}) == 133)
    for filename, digest in protocol["dataset_hashes"].items():
        check("dataset metadata hash: " + filename, sha(data / filename) == digest)
    expected_keys = {(name, variant, seed) for name in models for variant in ("frozen", "warm") for seed in [11, 22, 33]}
    run_index = {(run["name"], run["variant"], run["seed"]): run for run in runs}
    eval_index = {(run["name"], run["variant"], run["seed"]): run for run in evaluation["runs"]}
    check("6 unique selected checkpoints", len(runs) == 6 and set(run_index) == expected_keys)
    check("6 unique test runs", len(evaluation["runs"]) == 6 and set(eval_index) == expected_keys)
    check("900 complete epoch records", sum(len(run["history"]) for run in runs) == 900)
    for key, run in run_index.items():
        title = f"{key[0]}:{key[1]}:seed{key[2]}"
        history = run["history"]
        check(title + ": 150 contiguous epochs", [h["epoch"] for h in history] == list(range(1, 151)))
        check(title + ": finite history", all(math.isfinite(h["train_loss"]) and all(0 <= h[k] <= 1 for k in ("val_accuracy", "val_macro_f1", "val_macro_recall")) for h in history))
        scores = [(0, run["initial_validation"]["macro_f1"])] if key[1] == "warm" else []
        scores.extend((entry["epoch"], entry["val_macro_f1"]) for entry in history)
        best_score = max(score for _, score in scores)
        earliest = next(epoch for epoch, score in scores if score == best_score)
        check(title + ": earliest best validation F1 selection", run["best_epoch"] == earliest)
        close(title + ": selected validation F1", run["validation"]["macro_f1"], best_score)
        checkpoint = model_dir / run["checkpoint"]
        check(title + ": checkpoint hash", sha(checkpoint) == run["checkpoint_sha256"])
        if key[1] == "warm":
            check(title + ": BN statistics logged unchanged", run["bn_statistics_unchanged"] is True)
            frozen = run_index[key[0], "frozen", key[2]]
            for metric in ("accuracy", "macro_recall", "macro_f1", "confusion_matrix"):
                close(title + ": phase-A warm initialization " + metric, run["initial_validation"][metric], frozen["validation"][metric])
    test_rows = [row for row in rows if row["split"] == "test"]
    check("test image IDs", evaluation["test_image_ids"] == [row["image_id"] for row in test_rows])
    check("test labels", evaluation["test_labels"] == [names.index(row["label"]) for row in test_rows])
    check("test source groups", evaluation["test_groups"] == [row["group_id"] for row in test_rows])
    for relative, digest in cache_index.items():
        check("locked train/validation cache hash: " + relative, sha(model_dir / relative) == digest)
    original_protocol = read(root / "provenance/original_protocol.json")
    original_lock = read(root / "provenance/original_selection_lock.json")
    check("historical protocol hash matches original lock", sha(root / "provenance/original_protocol.json") == original_lock["protocol_sha256"])
    check("historical lock hash retained", sha(root / "provenance/original_selection_lock.json") == lock["historical_selection_lock_sha256"])
    check("original source hashes unchanged", set(original_protocol["source_hashes"].values()) == set(protocol["source_hashes"].values()))
    subset_manifest = read(root / "provenance/subset_manifest.json")
    for relative, digest in subset_manifest.get("post_training_reproduction_code_sha256", {}).items():
        check("post-training interface hash: " + relative, sha(root / relative) == digest)
    for record in subset_manifest["unchanged_copied_artifacts"]:
        check("unchanged source artifact: " + record["subset_relative_path"], sha(root / record["subset_relative_path"]) == record["sha256"])
    fresh_runs = []
    for name in models:
        weight = backbone.weight_path(name)
        check("pretrained weight hash: " + name, sha(weight) == protocol["weights"][name]["sha256"])
        prefix, tail, dimension = backbone.split_backbone(name)
        tail = tail.to(device).eval()
        native_bn = {key: value.detach().cpu().clone() for key, value in tail.state_dict().items()
                     if any(token in key for token in ("running_", "num_batches_tracked"))}
        bn_affine_names = []
        for module_name, module in tail.named_modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                for parameter_name, parameter in module.named_parameters(recurse=False):
                    bn_affine_names.append((module_name + "." if module_name else "") + parameter_name)
        native_affine = {key: tail.state_dict()[key].detach().cpu().clone() for key in bn_affine_names}
        caches = {}
        for split in ("val", "test"):
            payload = torch.load(model_dir / f"{name}_{split}_prefix.pt", map_location="cpu", weights_only=True)
            selected = [row for row in rows if row["split"] == split]
            check(f"{name}:{split} cached IDs", payload["image_ids"] == [row["image_id"] for row in selected])
            check(f"{name}:{split} cached groups", payload["groups"] == [row["group_id"] for row in selected])
            check(f"{name}:{split} cached labels", payload["labels"].tolist() == [names.index(row["label"]) for row in selected])
            caches[split] = (payload["features"].to(device), payload["labels"].to(device))
        prefix = prefix.to(device).eval()
        image_transform = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
            transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
        ])
        Image.MAX_IMAGE_PIXELS = 200_000_000
        fresh_prefixes = []
        with torch.no_grad():
            for start in range(0, len(test_rows), 64):
                images = []
                for row in test_rows[start:start + 64]:
                    with Image.open(data / row["relative_path"]) as image:
                        images.append(image_transform(image.convert("RGB")))
                fresh_prefixes.append(prefix(torch.stack(images).to(device)))
        fresh_prefixes = torch.cat(fresh_prefixes)
        prefix_error = float((fresh_prefixes - caches["test"][0]).abs().max())
        check("all 134 original-image test prefixes match archived cache", torch.allclose(fresh_prefixes, caches["test"][0], atol=2e-5, rtol=1e-5), max_absolute_error=prefix_error)
        del fresh_prefixes
        descriptors = {split: trainer.infer(tail, features) for split, (features, _) in caches.items()}
        for key in sorted(k for k in expected_keys if k[0] == name):
            run, test_run = run_index[key], eval_index[key]
            checkpoint = torch.load(model_dir / run["checkpoint"], map_location="cpu", weights_only=True)
            check(f"{key}: checkpoint identity", tuple(checkpoint[k] for k in ("name", "variant", "seed")) == key)
            state = checkpoint["state_dict"]
            if key[1] == "frozen":
                model = nn.Linear(dimension, 3).to(device)
                model.load_state_dict(state, strict=True)
                features = descriptors
            else:
                warm = {"weight": state["head.weight"], "bias": state["head.bias"]}
                model = backbone.WarmClassifier(tail, warm).to(device)
                model.load_state_dict(state, strict=True)
                features = {split: values[0] for split, values in caches.items()}
                model.train()
                check(f"{key}: BN stats disabled during train", all(not module.training for module in model.tail.modules() if isinstance(module, nn.modules.batchnorm._BatchNorm)))
                check(f"{key}: BN affine gradients disabled", all(not p.requires_grad for module in model.tail.modules() if isinstance(module, nn.modules.batchnorm._BatchNorm) for p in module.parameters(recurse=False)))
                for state_key, native in {**native_bn, **native_affine}.items():
                    check(f"{key}: frozen BN tensor {state_key}", torch.equal(model.tail.state_dict()[state_key].cpu(), native))
            computed_test = None
            for split in ("val", "test"):
                logits = trainer.infer(model, features[split])
                fresh = metrics(logits, caches[split][1])
                saved = run["validation"] if split == "val" else test_run["test"]
                for metric in ("accuracy", "macro_recall", "macro_f1", "per_class_recall", "confusion_matrix"):
                    close(f"{key}: fresh {split} {metric}", fresh[metric], saved[metric])
                if split == "test":
                    check(f"{key}: 134 fresh test predictions", logits.argmax(-1).cpu().tolist() == test_run["predictions"] and len(test_run["predictions"]) == 134)
                    if "probabilities" in test_run:
                        close(f"{key}: test probabilities", logits.softmax(-1).cpu().tolist(), test_run["probabilities"], atol=2e-6)
                    computed_test = fresh
            fresh_runs.append({"name": name, "variant": key[1], "seed": key[2], "test": computed_test})
            del model
        del prefix, tail, descriptors, caches
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print("Verified " + name, flush=True)
    for group_key in ((name, variant) for name in models for variant in ("frozen", "warm")):
        subset = [run for run in fresh_runs if (run["name"], run["variant"]) == group_key]
        summary = next(row for row in evaluation["summary"] if (row["name"], row["variant"]) == group_key)
        for metric in ("accuracy", "macro_recall", "macro_f1"):
            values = [run["test"][metric] for run in subset]
            close(f"{group_key}: aggregate {metric} mean", float(np.mean(values)), summary[metric + "_mean"])
            close(f"{group_key}: aggregate {metric} SD", float(np.std(values)), summary[metric + "_std_ddof0"])
    failures = [item for item in checks if not item["passed"]]
    result = {"passed": not failures, "checked_utc": datetime.now(timezone.utc).isoformat(),
              "root": str(root), "device": str(device), "seconds": time.perf_counter() - started,
              "verification_mode": "full selected checkpoint reload on validation and test cached prefixes",
              "checkpoint_count": len(expected_keys), "check_count": len(checks), "failure_count": len(failures),
              "notes": ["134 test photos are reused across seeds; each model has 402 repeated prediction events.",
                        "Cached prefix correctness is covered by per-architecture prefix/tail equivalence checks and cache hashes."],
              "checks": checks}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    print(f"Verification: {len(checks)} checks, {len(failures)} failures; {output}")
    for failure in failures[:30]:
        print("FAIL " + failure["check"])
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
