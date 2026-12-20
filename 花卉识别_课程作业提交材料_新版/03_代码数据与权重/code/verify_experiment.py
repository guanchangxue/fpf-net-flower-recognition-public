"""Verify the complete flower comparison and ablation deliverable."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path


MODELS = ["resnet18", "deit_tiny_patch16_224", "fastvit_t8"]
SEEDS = [11, 22, 33]
VARIANTS = ["baseline", "pscf", "fsag", "pscf_fsag"]
CLASSES = ["magnolia_denudata", "jacaranda_mimosifolia", "wisteria_sinensis"]
CLASS_COUNTS = [300, 292, 300]
SPLIT_COUNTS = {"train": 624, "val": 134, "test": 134}
TRAINABLE = {"baseline": 2087475, "pscf": 2192980,
             "fsag": 2161997, "pscf_fsag": 2267502}
ORIGINAL_FILES = {
    "benchmark_backbones.py", "fastvit_flower_specialized.py",
    "predict_fastvit_specialized.py", "predict_flower900_benchmark.py",
    "test_benchmark_backbones.py", "test_fastvit_specialized.py",
    "train_fastvit900_specialized.py", "train_fastvit900_staged.py",
    "train_flower900_benchmark.py",
}


def read_json(path):
    return json.loads(Path(path).read_text("utf-8"))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metric(matrix):
    total = sum(map(sum, matrix))
    accuracy = sum(matrix[i][i] for i in range(3)) / total
    f1 = statistics.mean(
        2 * matrix[i][i] / max(1, sum(matrix[i]) + sum(r[i] for r in matrix))
        for i in range(3)
    )
    recalls = [matrix[i][i] / max(1, sum(matrix[i])) for i in range(3)]
    return {"accuracy": accuracy, "macro_f1": f1, "macro_recall": statistics.mean(recalls),
            "per_class_recall": recalls, "confusion_matrix": matrix}


def from_predictions(actual, guessed):
    matrix = [[0] * 3 for _ in range(3)]
    for a, b in zip(actual, guessed):
        matrix[a][b] += 1
    return metric(matrix)


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-10)


def same_metric(actual, expected):
    return (actual["confusion_matrix"] == expected["confusion_matrix"] and
            all(close(actual[key], expected[key]) for key in ("accuracy", "macro_f1", "macro_recall")))


class Verifier:
    def __init__(self, args):
        self.args = args
        self.root = args.root.resolve()
        self.data = self.root / "data" / "new_flowers_70_15_15"
        self.comparison = self.root / "models" / "comparison"
        self.ablation = self.root / "models" / "ablation"
        self.checks = []
        self.notes = []
        self.digests = {}
        self.started = time.time()

    def check(self, condition, label, detail=None):
        entry = {"check": label, "passed": bool(condition)}
        if detail is not None:
            entry["detail"] = detail
        self.checks.append(entry)
        return bool(condition)

    def digest(self, path):
        path = Path(path)
        key = str(path.resolve())
        if key not in self.digests:
            self.digests[key] = sha(path)
        return self.digests[key]

    def hash_matches(self, path, expected, label):
        return self.check(Path(path).is_file() and self.digest(path) == expected, label)

    def stage(self, name, function):
        before = len(self.checks)
        try:
            function()
        except Exception as exc:
            self.check(False, name + ": completed without exception", repr(exc))
        failed = sum(not c["passed"] for c in self.checks[before:])
        print(f"{name}: {len(self.checks) - before} checks, {failed} failures", flush=True)

    def validate_metric(self, value, split, label, predictions=None):
        matrix = value["confusion_matrix"]
        shape_ok = len(matrix) == 3 and all(len(row) == 3 for row in matrix)
        self.check(shape_ok, label + ": 3x3 matrix")
        if not shape_ok:
            return
        self.check(all(isinstance(x, int) and x >= 0 for row in matrix for x in row),
                   label + ": nonnegative integer counts")
        selected = self.split_rows[split]
        support = [sum(r["label"] == name for r in selected) for name in CLASSES]
        self.check([sum(row) for row in matrix] == support, label + ": class support")
        recomputed = metric(matrix)
        for name in ("accuracy", "macro_f1", "macro_recall"):
            self.check(close(value[name], recomputed[name]), label + ": recomputed " + name)
        if predictions is not None:
            labels = [CLASSES.index(r["label"]) for r in selected]
            valid = (len(predictions) == len(labels) and
                     all(isinstance(x, int) and 0 <= x < 3 for x in predictions))
            self.check(valid, label + ": prediction count and range")
            if valid:
                self.check(same_metric(from_predictions(labels, predictions), recomputed),
                           label + ": predictions reproduce confusion matrix")

    def dataset(self):
        classes = read_json(self.data / "classes.json")
        self.check([x["label"] for x in classes] == CLASSES, "dataset: class order")
        self.check([x["count"] for x in classes] == CLASS_COUNTS, "dataset: class totals")
        self.rows = sorted(read_csv(self.data / "annotations.csv"), key=lambda r: r["relative_path"])
        self.check(len(self.rows) == 892, "dataset: 892 images")
        self.check(all(r["source_type"] == "campus_photo" and r["campus_flag"] == "1" for r in self.rows),
                   "dataset: all images from campus photography")
        self.check(len({r["image_id"] for r in self.rows}) == 892, "dataset: unique IDs")
        self.check(Counter(r["label"] for r in self.rows) == dict(zip(CLASSES, CLASS_COUNTS)),
                   "dataset: annotation class totals")
        self.split_rows = {s: [r for r in self.rows if r["split"] == s] for s in SPLIT_COUNTS}
        self.check({s: len(v) for s, v in self.split_rows.items()} == SPLIT_COUNTS,
                   "dataset: train/val/test counts 624/134/134")
        spec = read_json(self.data / "split_spec.json")
        self.check(spec["scheme"] == "70/15/15" and spec["seed"] == 20261103,
                   "dataset: original split scheme and seed")
        self.check(spec["overall_counts"] == SPLIT_COUNTS, "dataset: split spec totals")
        self.check(spec["source_groups"] == 864 and spec["duplicate_or_scene_groups"] == 27,
                   "dataset: reviewed source group counts")
        for label, count in zip(CLASSES, CLASS_COUNTS):
            expected = {"train": round(count * .7), "val": round(count * .15)}
            expected["test"] = count - sum(expected.values())
            actual = Counter(r["split"] for r in self.rows if r["label"] == label)
            self.check(actual == expected == spec["counts_per_class"][label],
                       "dataset: per-class split " + label)
        groups = defaultdict(set)
        bytes_groups = defaultdict(set)
        pixels = defaultdict(set)
        for row in self.rows:
            groups[row["group_id"]].add(row["split"])
            bytes_groups[row["sha256"]].add(row["split"])
            pixels[row["pixel_sha256"]].add(row["split"])
        self.check(len(groups) == 864, "dataset: actual source group count")
        for label, mapping in (("source", groups), ("byte duplicate", bytes_groups), ("pixel duplicate", pixels)):
            self.check(all(len(v) == 1 for v in mapping.values()), "dataset: no " + label + " crosses splits")
        self.check(len(bytes_groups) == 885, "dataset: 885 distinct byte hashes, 892 retained files")
        split_csv = sorted(read_csv(self.data / "splits.csv"), key=lambda r: r["image_id"])
        expected_splits = sorted(({k: r[k] for k in ("image_id", "split", "group_id")} for r in self.rows),
                                 key=lambda r: r["image_id"])
        self.check(split_csv == expected_splits, "dataset: splits.csv agrees with annotations")
        audit = read_json(self.root / "data" / "new_image_audit.json")
        audit_by_path = {str(Path(r["path"]).resolve()): r for r in audit["rows"]}
        self.check(len(audit_by_path) == 892 and not audit["invalid"], "dataset: all audited images valid")
        copied_ok, audit_ok, source_ok, missing_sources = [], [], [], []
        manifest = {}
        for line in (self.data / "checksums.sha256").read_text("utf-8").splitlines():
            digest, relative = line.split("  ", 1)
            self.check(relative not in manifest, "dataset manifest: unique path " + relative)
            manifest[relative] = digest
        self.check(set(manifest) == {r["relative_path"] for r in self.rows}, "dataset: exact checksum manifest coverage")
        copied_files = {p.relative_to(self.data).as_posix() for p in (self.data / "images").rglob("*") if p.is_file()}
        self.check(copied_files == set(manifest), "dataset: no missing or extra image copies")
        for row in self.rows:
            relative = row["relative_path"]
            copied_ok.append(self.digest(self.data / relative) == row["sha256"] == manifest[relative])
            source = Path(row["source_path"])
            original = audit_by_path.get(str(source.resolve()))
            audit_ok.append(original is not None and original["valid"] and
                            all(str(original[key]) == str(row[key]) for key in
                                ("label", "sha256", "pixel_sha256", "width", "height")))
            if source.is_file():
                source_ok.append(self.digest(source) == row["sha256"])
            else:
                missing_sources.append(str(source))
        self.check(len(copied_ok) == 892 and all(copied_ok), "dataset: all 892 copied file digests agree")
        self.check(all(audit_ok), "dataset: every copy matches original image audit")
        self.check(all(source_ok), "dataset: available original image digests agree")
        if missing_sources:
            if self.args.check_source_paths:
                self.check(False, "dataset: all original source paths accessible", missing_sources)
            else:
                self.notes.append(f"{len(missing_sources)} external image paths unavailable; archived audit and copies verified")
        provenance = read_json(self.data / "preparation_provenance.json")
        self.hash_matches(self.root / "data" / "new_image_audit.json", provenance["audit_sha256"], "dataset: archived audit digest")
        self.hash_matches(self.root / "data" / "confirmed_image_groups.json", provenance["group_review_sha256"], "dataset: group review digest")
        self.hash_matches(self.root / "code" / "prepare_dataset.py", provenance["generator_sha256"], "dataset: preparation code digest")
        self.check(provenance["images"] == 892 and provenance["input_bytes_preserved"], "dataset: byte preservation provenance")
        reviewed = read_json(self.root / "data" / "confirmed_image_groups.json")
        by_source = {str(Path(r["source_path"]).resolve()): r for r in self.rows}
        reviewed_ok = []
        for group in reviewed["groups"]:
            annotations = [by_source[str(Path(r["path"]).resolve())] for r in group]
            reviewed_ok.append(len({r["group_id"] for r in annotations}) == 1 and
                               len({r["split"] for r in annotations}) == 1)
        self.check(len(reviewed_ok) == 27 and all(reviewed_ok), "dataset: every reviewed group remains together")
        oriented = defaultdict(set)
        for row in self.rows:
            original = audit_by_path[str(Path(row["source_path"]).resolve())]
            oriented[original["oriented_pixel_sha256"]].add(row["split"])
        self.check(all(len(v) == 1 for v in oriented.values()), "dataset: no EXIF-normalized pixel duplicate crosses splits")

    def protocol(self):
        self.cp = read_json(self.comparison / "protocol.json")
        self.ap = read_json(self.ablation / "protocol.json")
        cp_expected = {
            "classes": CLASSES, "models": MODELS, "seeds": SEEDS, "epochs_per_phase": 150,
            "batch_size": 128, "optimizer": "AdamW", "weight_decay": .0001,
            "phase_a_lr": .0005, "phase_b_head_lr": .00005, "phase_b_tail_lr": .000002,
            "detail_lr": .0005, "label_smoothing": .05, "gradient_clip": 1,
            "warm_consistency": {"temperature": 2, "KL_weight": .25, "teacher": "fixed phase-A model"},
            "all_BN_stats_and_affine_frozen_in_phase_b": True, "amp": False,
            "transform": "Resize256, CenterCrop224, ImageNet mean/std; no stochastic augmentation",
            "head_selection": "validation macro-F1 only; earliest best; phase B includes epoch0",
            "strict_state_dict_loading": True,
        }
        ap_expected = {
            "classes": CLASSES, "seeds": SEEDS, "variants": VARIANTS, "epochs": 150,
            "batch_size": 128, "optimizer": "AdamW", "weight_decay": .0001,
            "head_lr": .00005, "tail_lr": .000002, "module_lr": .0005,
            "scheduler": "CosineAnnealingLR", "label_smoothing": .05, "gradient_clip": 1.0,
            "consistency_temperature": 2, "consistency_weight": .25, "amp": False,
            "bn_running_stats_frozen": True, "bn_affine_trainable": True,
            "independent_pristine_tail_per_run": True,
            "selection": "earliest highest validation macro-F1 including epoch zero",
        }
        for tag, actual, expected in (("comparison", self.cp, cp_expected), ("ablation", self.ap, ap_expected)):
            for key, value in expected.items():
                self.check(actual.get(key) == value, tag + " protocol: " + key)
            for filename, digest in actual["dataset_hashes"].items():
                self.hash_matches(self.data / filename, digest, tag + " protocol: dataset digest " + filename)
            for filename, digest in actual["source_hashes"].items():
                self.hash_matches(self.root / "code" / Path(filename).name, digest,
                                  tag + " protocol: source digest " + Path(filename).name)
        for name, info in self.cp["weights"].items():
            self.hash_matches(self.root / "weights" / "baseline_comparison" / info["local"], info["sha256"],
                              "comparison protocol: pretrained digest " + name)
        self.hash_matches(self.comparison / "protocol.json", self.ap["comparison_protocol_sha256"],
                          "ablation protocol: comparison protocol digest")
        self.check(self.ap["pretrained_weight_sha256"] == self.cp["weights"]["fastvit_t8"]["sha256"],
                   "ablation protocol: identical ImageNet weights")
        for filename, digest in self.ap["cache_hashes"].items():
            self.hash_matches(self.comparison / filename, digest, "ablation protocol: inherited feature cache " + filename)
        for filename, digest in self.ap["phase_a_head_hashes"].items():
            self.hash_matches(self.comparison / filename, digest, "ablation protocol: phase-A head " + filename)

    def sources(self):
        originals = self.root / "original_source"
        self.check({p.name for p in originals.glob("*.py")} == ORIGINAL_FILES, "sources: all nine original files archived")
        for filename in sorted(ORIGINAL_FILES):
            original = originals / filename
            self.digests[str(original.resolve())] = sha(original)
            if filename not in {"train_flower900_benchmark.py", "predict_fastvit_specialized.py",
                                "predict_flower900_benchmark.py", "train_fastvit900_staged.py",
                                "train_fastvit900_specialized.py"}:
                self.check(self.digest(original) == self.digest(self.root / "code" / filename),
                           "sources: unchanged original implementation " + filename)
            if self.args.original_package:
                external = self.args.original_package / "code" / filename
                self.hash_matches(external, self.digest(original), "sources: external original " + filename)
        old_tree = ast.parse((originals / "train_flower900_benchmark.py").read_text("utf-8"))
        new_tree = ast.parse((self.root / "code" / "train_flower900_benchmark.py").read_text("utf-8"))
        old_functions = {n.name: ast.dump(n, include_attributes=False) for n in old_tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        new_functions = {n.name: ast.dump(n, include_attributes=False) for n in new_tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        for name in ("cold_fit", "warm_fit", "seed_all", "infer"):
            self.check(old_functions[name] == new_functions[name], "sources: original comparison logic " + name)
        self.check("CosineAnnealingLR" in old_functions["cold_fit"] and "CosineAnnealingLR" in old_functions["warm_fit"],
                   "sources: original cosine scheduler preserved")
        specialized_predict = (self.root / "code" / "predict_fastvit_specialized.py").read_text("utf-8")
        self.check('names=saved["classes"]' in specialized_predict,
                   "sources: prediction reads checkpoint class order")
        self.check('prefix=torch.nn.Sequential(backbone.stem,*list(backbone.stages[:3])).to(device).eval()'
                   in specialized_predict, "sources: prediction prefix uses model device")
        for filename, expected in self.cp["source_hashes"].items():
            self.hash_matches(self.comparison / "source_snapshot" / Path(filename).name, expected,
                              "sources: comparison training snapshot " + Path(filename).name)
        if not self.args.original_package:
            self.notes.append("External original code comparison not requested; archived originals and unchanged training functions checked")

    def run_key(self, run, ablation=False):
        return (run["variant"], run["seed"]) if ablation else (run["name"], run["variant"], run["seed"])

    def histories(self):
        self.cr = read_json(self.comparison / "validation_runs.json")
        self.ar = read_json(self.ablation / "run_results.json")
        expected_c = {(m, v, s) for m in MODELS for v in ("frozen", "warm") for s in SEEDS}
        expected_a = {(v, s) for v in VARIANTS for s in SEEDS}
        for runs, expected, ablation, folder in ((self.cr, expected_c, False, self.comparison),
                                                  (self.ar, expected_a, True, self.ablation)):
            keys = [self.run_key(r, ablation) for r in runs]
            tag = "ablation" if ablation else "comparison"
            self.check(len(keys) == len(expected) and set(keys) == expected, tag + ": complete unique run matrix")
            for run in runs:
                label = tag + " " + str(self.run_key(run, ablation))
                history = run["history"]
                self.check(len(history) == 150 and [r["epoch"] for r in history] == list(range(1, 151)), label + ": all 150 epochs")
                self.check(all(math.isfinite(r["train_loss"]) and 0 <= r["val_accuracy"] <= 1 and 0 <= r["val_macro_f1"] <= 1 for r in history), label + ": finite history")
                candidates = [(r["epoch"], r["val_macro_f1"], r["val_accuracy"]) for r in history]
                if "initial_validation" in run:
                    initial = run["initial_validation"]
                    candidates.insert(0, (0, initial["macro_f1"], initial["accuracy"]))
                    self.validate_metric(initial, "val", label + " initial validation")
                best = max(candidates, key=lambda row: row[1])
                self.check(run["best_epoch"] == best[0], label + ": earliest maximal validation F1")
                self.check(close(run["validation"]["macro_f1"], best[1]) and close(run["validation"]["accuracy"], best[2]), label + ": selected validation agrees with history")
                self.validate_metric(run["validation"], "val", label + " validation")
                self.hash_matches(folder / run["checkpoint"], run["checkpoint_sha256"], label + ": checkpoint digest")
                if run["variant"] != "frozen":
                    self.check(run["bn_statistics_unchanged"] is True, label + ": BN running stats frozen")
                if ablation:
                    self.check(run["epochs_trained"] == 150 and run["trainable_parameters"] == TRAINABLE[run["variant"]], label + ": budget and trainable parameters")
                    self.check(run["independent_tail_per_run"] and run["bn_affine_trainable"], label + ": original ablation tail and BN affine behavior")
                if "initial_validation" in run:
                    model_name = "fastvit_t8" if ablation else run["name"]
                    parent = next(r for r in self.cr if (r["name"], r["variant"], r["seed"]) == (model_name, "frozen", run["seed"]))
                    self.check(run["initial_validation"] == parent["validation"], label + ": phase-A initialization")
        self.validate_aggregate(self.cr, read_json(self.comparison / "validation_summary.json"), "validation", False, "comparison validation summary")
        self.validate_aggregate(self.ar, read_json(self.ablation / "validation_summary.json"), "validation", True, "ablation validation summary")

    def validate_aggregate(self, runs, summary, metric_name, ablation, label):
        groups = defaultdict(list)
        for run in runs:
            key = run["variant"] if ablation else (run["name"], run["variant"])
            groups[key].append(run)
        actual_keys = [r["variant"] if ablation else (r["name"], r["variant"]) for r in summary]
        self.check(len(actual_keys) == len(groups) and set(actual_keys) == set(groups), label + ": group coverage")
        for row in summary:
            key = row["variant"] if ablation else (row["name"], row["variant"])
            selected = groups[key]
            self.check(row["seeds"] == [r["seed"] for r in selected] == SEEDS, label + ": seeds " + str(key))
            for name in ("accuracy", "macro_f1", "macro_recall"):
                values = [r[metric_name][name] for r in selected]
                self.check(close(row[name + "_mean"], statistics.mean(values)) and
                           close(row[name + "_std_ddof0"], statistics.pstdev(values)), label + ": mean/std " + str(key) + " " + name)
            self.check(all(r["trainable_parameters"] == row["trainable_parameters"] for r in selected), label + ": parameter count " + str(key))

    def locks(self):
        self.cl = read_json(self.comparison / "selection_lock.json")
        self.al = read_json(self.ablation / "selection_lock.json")
        for folder, lock, keys, tag in (
            (self.comparison, self.cl, {"protocol.json": "protocol_sha256", "validation_runs.json": "validation_runs_sha256", "cache_index.json": "cache_index_sha256"}, "comparison"),
            (self.ablation, self.al, {"protocol.json": "protocol_sha256", "run_results.json": "run_results_sha256", "validation_summary.json": "validation_summary_sha256"}, "ablation"),
        ):
            for filename, key in keys.items():
                self.hash_matches(folder / filename, lock[key], tag + " lock: " + filename)
        self.check(self.cl["test_seen_this_screen"] is False, "comparison lock: no test used for selection")
        self.check(self.al["test_seen_this_training"] is False, "ablation lock: no test used for selection")
        self.check(self.al["selected_checkpoints"] == {r["checkpoint"]: r["checkpoint_sha256"] for r in self.ar}, "ablation lock: all twelve selected checkpoint digests")
        summary = read_json(self.comparison / "validation_summary.json")
        ranking = {}
        for phase in ("frozen", "warm"):
            eligible = [r for r in summary if r["variant"] == phase]
            ranking[phase] = [f"{r['name']}:{r['variant']}" for r in sorted(eligible, key=lambda r: (-r["macro_f1_mean"], r["trainable_parameters"]))]
        self.check(ranking == self.cl["ranking_by_validation"], "comparison lock: ranking uses validation only")

    def evaluations(self):
        self.ce = read_json(self.comparison / "evaluation.json")
        self.ae = read_json(self.ablation / "evaluation.json")
        selected = self.split_rows["test"]
        expected_ids = [r["image_id"] for r in selected]
        expected_labels = [CLASSES.index(r["label"]) for r in selected]
        expected_groups = [r["group_id"] for r in selected]
        for value, training, lock, ablation, tag in ((self.ce, self.cr, self.cl, False, "comparison"), (self.ae, self.ar, self.al, True, "ablation")):
            self.check(value["classes"] == CLASSES, tag + " evaluation: class order")
            self.check(value["selection"] == lock, tag + " evaluation: immutable validation selection")
            self.check(value["test_image_ids"] == expected_ids and len(set(value["test_image_ids"])) == 134, tag + " evaluation: 134 unique test IDs")
            self.check(value["test_labels"] == expected_labels and value["test_groups"] == expected_groups, tag + " evaluation: labels and source groups")
            keys = [self.run_key(r, ablation) for r in value["runs"]]
            training_by_key = {self.run_key(r, ablation): r for r in training}
            self.check(len(keys) == len(training) and set(keys) == set(training_by_key), tag + " evaluation: all selected runs")
            for run in value["runs"]:
                key = self.run_key(run, ablation)
                prior = training_by_key[key]
                self.check(all(run[k] == prior[k] for k in ("best_epoch", "trainable_parameters")), tag + " evaluation: selected state " + str(key))
                self.validate_metric(run["test"], "test", tag + " test " + str(key), run["predictions"])
            self.validate_aggregate(value["runs"], value["summary"], "test", ablation, tag + " test summary")
        self.check(self.ce["prior_test_exposure"] is False and self.ae["test_used_for_checkpoint_selection"] is False, "evaluation: validation selects checkpoints")
        self.hash_matches(self.ablation / "fastvit_t8_test_prefix.pt", self.ae["test_cache_sha256"], "ablation evaluation: test cache digest")
        predictions_csv = read_csv(self.ablation / "test_predictions.csv")
        expected_csv = []
        for run in self.ae["runs"]:
            for image_id, actual, guess in zip(expected_ids, expected_labels, run["predictions"]):
                expected_csv.append({"variant": run["variant"], "seed": str(run["seed"]), "image_id": image_id,
                                     "true_index": str(actual), "true_label": CLASSES[actual], "predicted_index": str(guess),
                                     "predicted_label": CLASSES[guess], "correct": str(int(actual == guess))})
        self.check(predictions_csv == expected_csv, "ablation evaluation: prediction CSV agrees exactly")
        self.check(134 * len(SEEDS) == 402, "interpretation: 402 seed-image events use the same 134 test images")
        self.notes.append("Each configuration has 134 unique test images; 402 predictions across three seeds are repeated events, not 402 independent images")

    def load_cache(self, folder, name, split, digest=None):
        import torch
        path = folder / f"{name}_{split}_prefix.pt"
        if digest:
            self.hash_matches(path, digest, "cache digest: " + path.name + " in " + folder.name)
        cache = torch.load(path, map_location="cpu", weights_only=True)
        selected = self.split_rows[split]
        label = "cache " + folder.name + "/" + path.name
        self.check(cache["image_ids"] == [r["image_id"] for r in selected], label + ": exact ordered IDs")
        self.check(cache["labels"].tolist() == [CLASSES.index(r["label"]) for r in selected], label + ": exact labels")
        self.check(cache["groups"] == [r["group_id"] for r in selected], label + ": exact groups")
        self.check(len(cache["features"]) == len(selected) and len(cache["labels"]) == len(selected), label + ": feature/label counts")
        self.check(cache["features"].dtype == torch.float32 and bool(torch.isfinite(cache["features"]).all()), label + ": finite float32 features")
        return cache

    def caches_and_inference(self):
        import torch
        from torch import nn
        sys.path.insert(0, str(self.root / "runtime"))
        sys.path.insert(0, str(self.root / "code"))
        import benchmark_backbones as backbones
        import run_ablation as ablation_helper
        from fastvit_flower_specialized import FastViTFlowerSpecialized

        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        device = torch.device(self.args.device if self.args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
        index = read_json(self.comparison / "cache_index.json")
        expected = {f"{name}_{split}_prefix.pt" for name in MODELS for split in ("train", "val")}
        self.check(set(index) == expected, "caches: six training/validation cache digests")
        self.notes.append("Selected checkpoints reloaded strictly and inferred on validation/test cached features using " + str(device))
        print("Reloading and checking all 30 selected checkpoints", flush=True)

        @torch.no_grad()
        def infer(model, features):
            model.eval()
            return torch.cat([model(batch.to(device)) for batch in features.split(128)]).argmax(1).cpu().tolist()

        def compare_inferred(run, predictions, split, label):
            labels = [CLASSES.index(r["label"]) for r in self.split_rows[split]]
            recomputed = from_predictions(labels, predictions)
            value = run["validation"] if split == "val" else run["test"]
            self.check(same_metric(recomputed, value), label + ": fresh " + split + " inference matches stored metrics")
            if split == "test":
                self.check(predictions == run["predictions"], label + ": fresh test predictions identical")

        for name in MODELS:
            for split in ("train", "val"):
                self.load_cache(self.comparison, name, split, index[f"{name}_{split}_prefix.pt"])
            caches = {split: self.load_cache(self.comparison, name, split) for split in ("val", "test")}
            prefix, tail, dimension = backbones.split_backbone(name)
            del prefix
            tail = tail.to(device).eval()
            with torch.no_grad():
                descriptors = {split: torch.cat([tail(batch.to(device)) for batch in cache["features"].split(128)]).cpu()
                               for split, cache in caches.items()}
            test_by_key = {self.run_key(r): r for r in self.ce["runs"]}
            for run in (r for r in self.cr if r["name"] == name):
                checkpoint = torch.load(self.comparison / run["checkpoint"], map_location="cpu", weights_only=True)
                label = "inference comparison " + str(self.run_key(run))
                self.check(all(checkpoint[k] == run[k] for k in ("name", "variant", "seed")), label + ": checkpoint identity")
                state = checkpoint["state_dict"]
                if run["variant"] == "frozen":
                    model = nn.Linear(dimension, 3).to(device)
                    features = descriptors
                else:
                    warm = {"weight": state["head.weight"], "bias": state["head.bias"]}
                    model = backbones.WarmClassifier(tail, warm).to(device)
                    self.check(checkpoint["best_epoch"] == run["best_epoch"], label + ": checkpoint selected epoch")
                    features = {split: cache["features"] for split, cache in caches.items()}
                    for key, original in tail.state_dict().items():
                        if "running_" in key or "num_batches_tracked" in key:
                            self.check(torch.equal(state["tail." + key], original.cpu()), label + ": pristine BN buffer " + key)
                model.load_state_dict(state, strict=True)
                for split in ("val", "test"):
                    target = run if split == "val" else test_by_key[self.run_key(run)]
                    compare_inferred(target, infer(model, features[split]), split, label)
                del model, checkpoint
            del tail, caches, descriptors
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print("Verified comparison checkpoint inference: " + name, flush=True)
        caches = {"val": self.load_cache(self.comparison, "fastvit_t8", "val", self.ap["cache_hashes"]["fastvit_t8_val_prefix.pt"]),
                  "test": self.load_cache(self.ablation, "fastvit_t8", "test", self.ae["test_cache_sha256"])}
        pristine = ablation_helper.pristine_tail(device)
        tested = {self.run_key(r, True): r for r in self.ae["runs"]}
        for run in self.ar:
            import copy
            path = self.ablation / run["checkpoint"]
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            label = "inference ablation " + str(self.run_key(run, True))
            self.check(all(checkpoint[k] == run[k] for k in ("variant", "seed", "best_epoch", "epochs_trained", "validation", "trainable_parameters")), label + ": checkpoint metadata")
            self.check(checkpoint["classes"] == CLASSES and checkpoint["dataset_hashes"] == self.ap["dataset_hashes"], label + ": checkpoint classes and dataset")
            self.hash_matches(self.ablation / "protocol.json", checkpoint["protocol_sha256"], label + ": checkpoint protocol digest")
            state = checkpoint["state_dict"]
            warm = {"weight": state["head.weight"], "bias": state["head.bias"]}
            model = FastViTFlowerSpecialized(copy.deepcopy(pristine), warm, run["variant"]).to(device)
            self.check(sum(p.numel() for p in model.parameters() if p.requires_grad) == TRAINABLE[run["variant"]], label + ": trainable parameter count")
            model.load_state_dict(state, strict=True)
            for key, original in pristine.state_dict().items():
                if "running_" in key or "num_batches_tracked" in key:
                    self.check(torch.equal(state["tail." + key], original.cpu()), label + ": pristine BN buffer " + key)
            for split, cache in caches.items():
                target = run if split == "val" else tested[self.run_key(run, True)]
                compare_inferred(target, infer(model, cache["features"]), split, label)
            del model, checkpoint
        del pristine, caches
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print("Verified ablation checkpoint inference: all twelve", flush=True)

    def finish(self):
        failed = [c for c in self.checks if not c["passed"]]
        result = {
            "passed": not failed, "verification_mode": "full" if not self.args.skip_inference else "metadata_only",
            "root": str(self.root), "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "seconds": time.time() - self.started, "check_count": len(self.checks), "failure_count": len(failed),
            "notes": self.notes, "checks": self.checks,
            "artifact_sha256": {str(Path(path).relative_to(self.root)) if Path(path).is_relative_to(self.root) else path: digest
                                for path, digest in self.digests.items()},
            "test_sample_interpretation": {
                "unique_image_files": 134, "seeds": SEEDS,
                "prediction_events_per_configuration": 402,
                "recognized_source_groups": len({r["group_id"] for r in self.split_rows["test"]}),
                "independent_sample_count_not_inferred_from_repeated_predictions": True,
            },
        }
        output = self.root / "results" / "verification.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=True, indent=2), "utf-8")
        print(f"Verification {'PASSED' if not failed else 'FAILED'}: {len(self.checks)} checks, {len(failed)} failures; {output}", flush=True)
        for entry in failed[:12]:
            print("FAIL: " + entry["check"] + (": " + str(entry["detail"]) if "detail" in entry else ""), flush=True)
        return 0 if not failed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Final experiment package root")
    parser.add_argument("--original-package", type=Path, help="Optional original archive root containing code/")
    parser.add_argument("--check-source-paths", action="store_true", help="Require every original external image path")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--skip-inference", action="store_true", help="Metadata-only diagnostic; final verification should omit this flag")
    args = parser.parse_args()
    verifier = Verifier(args)
    for name, function in (("Dataset", verifier.dataset), ("Protocol", verifier.protocol),
                           ("Original sources", verifier.sources), ("Training histories", verifier.histories),
                           ("Selection locks", verifier.locks), ("Test evaluations", verifier.evaluations)):
        verifier.stage(name, function)
    if not args.skip_inference:
        verifier.stage("Caches and checkpoint inference", verifier.caches_and_inference)
    else:
        verifier.notes.append("Checkpoint inference explicitly skipped; this is not a full verification")
    raise SystemExit(verifier.finish())


if __name__ == "__main__":
    main()
