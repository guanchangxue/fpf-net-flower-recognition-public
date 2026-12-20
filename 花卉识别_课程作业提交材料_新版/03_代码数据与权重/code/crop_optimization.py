"""Controlled training-crop experiment for the complete FPF-Net model.

Selection uses seed 11 validation only. Test features are opened only by the
pilot-test and final-test phases. Existing ablation checkpoints are never changed.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from fastvit_flower_specialized import FastViTFlowerSpecialized
from train_fastvit900_staged import load_backbone, metric

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "new_flowers_70_15_15"
COMPARISON = ROOT / "models" / "comparison"
ABLATION = ROOT / "models" / "ablation"
CLASSES = ["magnolia_denudata", "jacaranda_mimosifolia", "wisteria_sinensis"]
STRATEGIES = {
    "random_crop": {
        "description": "Resize 256 followed by random translation crop 224",
        "scale": None,
        "ratio": None,
    },
    "random_resized_crop": {
        "description": "Resize 256 followed by mild random resized crop 224",
        "scale": [0.85, 1.0],
        "ratio": [0.9, 1.1],
    },
}


def write_json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text("utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def infer(model, features):
    model.eval()
    return torch.cat([model(batch) for batch in features.split(128)])


def load_cache(split: str, device):
    cache = torch.load(
        COMPARISON / f"fastvit_t8_{split}_prefix.pt",
        map_location="cpu",
        weights_only=True,
    )
    return cache, cache["features"].to(device), cache["labels"].to(device)


def crop_transform(name: str):
    config = STRATEGIES[name]
    if name == "random_crop":
        return transforms.RandomCrop(224)
    return transforms.RandomResizedCrop(
        224,
        scale=tuple(config["scale"]),
        ratio=tuple(config["ratio"]),
        interpolation=InterpolationMode.BILINEAR,
        antialias=True,
    )


def crop_seed(seed: int, epoch: int, image_id: str) -> int:
    digest = hashlib.sha256(f"{seed}:{epoch}:{image_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**31 - 1)


def load_training_images(image_ids):
    annotations = read_json(DATA / "annotations.json")
    rows = {row["image_id"]: row for row in annotations}
    if set(image_ids) != {row["image_id"] for row in annotations if row["split"] == "train"}:
        raise ValueError("Training cache and annotation images differ")
    resize = transforms.Resize(256)
    images = []
    Image.MAX_IMAGE_PIXELS = 200_000_000
    for index, image_id in enumerate(image_ids, 1):
        row = rows[image_id]
        path = DATA / row["relative_path"]
        if sha(path) != row["sha256"]:
            raise ValueError(f"Changed training image: {image_id}")
        with Image.open(path) as image:
            images.append(resize(image.convert("RGB")))
        if index in (1, 200, 400, len(image_ids)):
            print(f"prepared resized training images: {index}/{len(image_ids)}", flush=True)
    return images


def make_crop_batch(indices, images, image_ids, strategy, epoch, seed, device):
    crop = crop_transform(strategy)
    to_tensor = transforms.ToTensor()
    normalize = transforms.Normalize(
        (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    )
    tensors = []
    for index in indices:
        image_id = image_ids[index]
        # Isolate crop randomness from model DropPath and preserve reproducibility.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(crop_seed(seed, epoch, image_id))
            cropped = crop(images[index])
        tensors.append(normalize(to_tensor(cropped)))
    return torch.stack(tensors).to(device)


def pristine_tail(device):
    backbone = load_backbone()
    return nn.Sequential(backbone.stages[3], backbone.final_conv).to(device).eval()


def train_one(strategy, seed, prefix, tail, train_cache, val_cache, args, output):
    seed_all(seed)
    train_cache, x, y = train_cache
    val_cache, vx, vy = val_cache
    image_ids = train_cache["image_ids"]
    images = load_training_images(image_ids)
    model = FastViTFlowerSpecialized(
        copy.deepcopy(tail),
        torch.load(
            COMPARISON / f"fastvit_t8_frozen_seed{seed}.pth",
            map_location="cpu",
            weights_only=True,
        )["state_dict"],
        "pscf_fsag",
    ).to(args.device)
    teacher = infer(model, x).detach()
    initial = metric(infer(model, vx), vy, 3)
    best_score, best_epoch = initial["macro_f1"], 0
    best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    bn_before = {
        key: value.detach().cpu().clone()
        for key, value in model.tail.state_dict().items()
        if "running_" in key or "num_batches_tracked" in key
    }
    groups = [
        {"params": [p for p in model.tail.parameters() if p.requires_grad], "lr": 2e-6},
        {"params": model.head.parameters(), "lr": 5e-5},
        {"params": model.pscf.parameters(), "lr": 5e-4},
        {"params": model.fsag.parameters(), "lr": 5e-4},
    ]
    optimizer = torch.optim.AdamW(groups, lr=5e-5, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    order_generator = torch.Generator().manual_seed(10000 + seed)
    history = []
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(y), generator=order_generator).tolist()
        losses = []
        for start_index in range(0, len(order), 128):
            indices = order[start_index:start_index + 128]
            optimizer.zero_grad(set_to_none=True)
            raw = make_crop_batch(
                indices, images, image_ids, strategy, epoch, seed, args.device
            )
            with torch.no_grad():
                features = prefix(raw)
            logits = model(features)
            supervised = F.cross_entropy(
                logits, y[indices], label_smoothing=0.05
            )
            consistency = 4 * F.kl_div(
                F.log_softmax(logits / 2, -1),
                F.softmax(teacher[indices] / 2, -1),
                reduction="batchmean",
            )
            loss = supervised + 0.25 * consistency
            loss.backward()
            nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()
            losses.append(loss.detach() * len(indices))
        scheduler.step()
        validation = metric(infer(model, vx), vy, 3)
        history.append({
            "epoch": epoch,
            "train_loss": float(torch.stack(losses).sum() / len(y)),
            "val_accuracy": validation["accuracy"],
            "val_macro_f1": validation["macro_f1"],
        })
        if validation["macro_f1"] > best_score:
            best_score, best_epoch = validation["macro_f1"], epoch
            best = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        if epoch in (1, 10, 50, 100, args.epochs):
            print(
                f"{strategy} seed={seed} epoch={epoch} "
                f"val_f1={validation['macro_f1']:.6f} best={best_score:.6f}",
                flush=True,
            )
    for key, value in model.tail.state_dict().items():
        if key in bn_before and not torch.equal(value.cpu(), bn_before[key]):
            raise AssertionError("BN statistics changed")
    model.load_state_dict(best)
    best_validation = metric(infer(model, vx), vy, 3)
    filename = f"pscf_fsag_{strategy}_seed{seed}.pth"
    path = output / filename
    torch.save({
        "variant": "pscf_fsag_crop",
        "base_variant": "pscf_fsag",
        "crop_strategy": strategy,
        "crop_config": STRATEGIES[strategy],
        "training_transform": "Resize(256) -> training crop -> ToTensor -> ImageNet Normalize",
        "evaluation_transform": "Resize(256) -> CenterCrop(224) -> ToTensor -> ImageNet Normalize",
        "teacher_input": "fixed clean CenterCrop prefix features",
        "seed": seed,
        "best_epoch": best_epoch,
        "state_dict": best,
        "initial_validation": initial,
        "validation": best_validation,
        "classes": CLASSES,
        "epochs_trained": args.epochs,
        "data_split_seed": 20261103,
        "test_seen_during_training": False,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "bn_statistics_unchanged": True,
    }, path)
    result = {
        "strategy": strategy,
        "seed": seed,
        "best_epoch": best_epoch,
        "initial_validation": initial,
        "validation": best_validation,
        "last_epoch_validation": history[-1],
        "history": history,
        "checkpoint": filename,
        "checkpoint_sha256": sha(path),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "bn_statistics_unchanged": True,
        "seconds": time.perf_counter() - start,
    }
    del model, images
    if args.device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def load_model(tail, checkpoint_path, device):
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if saved["classes"] != CLASSES or saved["base_variant"] != "pscf_fsag":
        raise ValueError("Unexpected crop checkpoint metadata")
    model = FastViTFlowerSpecialized(
        copy.deepcopy(tail),
        {"weight": saved["state_dict"]["head.weight"], "bias": saved["state_dict"]["head.bias"]},
        "pscf_fsag",
    ).to(device)
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.eval(), saved


def verify_files(output, lock, key):
    for filename, digest in lock[key].items():
        if sha(output / filename) != digest:
            raise ValueError(f"Selection lock input changed: {filename}")


def select(args, output, device):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    train_cache = load_cache("train", device)
    val_cache = load_cache("val", device)
    backbone = load_backbone()
    prefix = nn.Sequential(backbone.stem, *list(backbone.stages[:3])).to(device).eval()
    prefix.requires_grad_(False)
    tail = nn.Sequential(backbone.stages[3], backbone.final_conv).to(device).eval()
    runs = []
    for strategy in STRATEGIES:
        runs.append(train_one(
            strategy, 11, prefix, tail, train_cache, val_cache, args, output
        ))
        write_json(output / "selection_runs.json", runs)
    ordered = sorted(
        runs,
        key=lambda row: (
            -row["validation"]["macro_f1"],
            -row["validation"]["accuracy"],
            row["strategy"],
        ),
    )
    baseline = torch.load(
        ABLATION / "pscf_fsag_seed11.pth", map_location="cpu", weights_only=True
    )
    selection = {
        "selection_metric": "best validation Macro-F1, ties broken by validation Accuracy",
        "selection_seed": 11,
        "test_seen_during_selection": False,
        "selected_strategy": ordered[0]["strategy"],
        "selected_checkpoint": ordered[0]["checkpoint"],
        "baseline_validation": baseline["validation"],
        "candidate_validation": [
            {
                "strategy": row["strategy"],
                "best_epoch": row["best_epoch"],
                "validation": row["validation"],
            }
            for row in runs
        ],
        "selection_runs_sha256": sha(output / "selection_runs.json"),
        "checkpoint_sha256": {
            row["checkpoint"]: row["checkpoint_sha256"] for row in runs
        },
        "strategies": STRATEGIES,
    }
    write_json(output / "selection.json", selection)
    print(json.dumps(selection, ensure_ascii=False, indent=2), flush=True)


def evaluate(args, output, device, final: bool):
    selection = read_json(output / "selection.json")
    verify_files(output, selection, "checkpoint_sha256")
    if sha(output / "selection_runs.json") != selection["selection_runs_sha256"]:
        raise ValueError("Selection runs changed")
    if final:
        confirmation = read_json(output / "confirmation.json")
        verify_files(output, confirmation, "checkpoint_sha256")
        runs = read_json(output / "confirmation_runs.json")
    else:
        runs = [
            row for row in read_json(output / "selection_runs.json")
            if row["strategy"] == selection["selected_strategy"]
        ]
    test_cache, x, y = load_cache("test", device)
    tail = pristine_tail(device)
    evaluated = []
    predictions = []
    for run in runs:
        model, saved = load_model(tail, output / run["checkpoint"], device)
        logits = infer(model, x)
        guessed = logits.argmax(1).cpu().tolist()
        result = metric(logits, y, 3)
        evaluated.append({
            "strategy": run["strategy"],
            "seed": run["seed"],
            "best_epoch": run["best_epoch"],
            "checkpoint": run["checkpoint"],
            "checkpoint_sha256": sha(output / run["checkpoint"]),
            "test": result,
        })
        for image_id, actual, guess in zip(
            test_cache["image_ids"], y.cpu().tolist(), guessed
        ):
            predictions.append({
                "seed": run["seed"],
                "image_id": image_id,
                "true_label": CLASSES[actual],
                "predicted_label": CLASSES[guess],
                "correct": int(actual == guess),
            })
        del model, saved
    archived = read_json(ABLATION / "evaluation.json")
    baseline_runs = [
        {"seed": row["seed"], "test": row["test"]}
        for row in archived["runs"]
        if row["variant"] == "pscf_fsag" and row["seed"] in {row2["seed"] for row2 in evaluated}
    ]
    payload = {
        "strategy": selection["selected_strategy"],
        "scope": "final_three_seed" if final else "pilot_seed11_after_validation_selection",
        "test_used_for_checkpoint_selection": False,
        "test_cache_sha256": sha(COMPARISON / "fastvit_t8_test_prefix.pt"),
        "runs": evaluated,
        "baseline_runs": baseline_runs,
        "accuracy_mean": float(np.mean([row["test"]["accuracy"] for row in evaluated])),
        "accuracy_std_ddof0": float(np.std([row["test"]["accuracy"] for row in evaluated])),
        "macro_recall_mean": float(np.mean([row["test"]["macro_recall"] for row in evaluated])),
        "macro_recall_std_ddof0": float(np.std([row["test"]["macro_recall"] for row in evaluated])),
        "macro_f1_mean": float(np.mean([row["test"]["macro_f1"] for row in evaluated])),
        "macro_f1_std_ddof0": float(np.std([row["test"]["macro_f1"] for row in evaluated])),
        "validation_accuracy_mean": float(np.mean([row["validation"]["accuracy"] for row in runs])),
        "validation_macro_recall_mean": float(np.mean([row["validation"]["macro_recall"] for row in runs])),
        "validation_macro_f1_mean": float(np.mean([row["validation"]["macro_f1"] for row in runs])),
        "baseline_accuracy_mean": float(np.mean([row["test"]["accuracy"] for row in baseline_runs])),
        "baseline_macro_recall_mean": float(np.mean([row["test"]["macro_recall"] for row in baseline_runs])),
        "baseline_macro_f1_mean": float(np.mean([row["test"]["macro_f1"] for row in baseline_runs])),
    }
    payload["delta_accuracy_pp"] = 100 * (
        payload["accuracy_mean"] - payload["baseline_accuracy_mean"]
    )
    payload["delta_macro_recall_pp"] = 100 * (
        payload["macro_recall_mean"] - payload["baseline_macro_recall_mean"]
    )
    payload["delta_macro_f1_pp"] = 100 * (
        payload["macro_f1_mean"] - payload["baseline_macro_f1_mean"]
    )
    name = "final_test" if final else "pilot_test"
    write_json(output / f"{name}.json", payload)
    with (output / f"{name}_predictions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


def confirm(args, output, device):
    selection = read_json(output / "selection.json")
    verify_files(output, selection, "checkpoint_sha256")
    if (output / "confirmation.json").exists():
        raise FileExistsError(output / "confirmation.json")
    selected_runs = read_json(output / "selection_runs.json")
    chosen = [
        row for row in selected_runs
        if row["strategy"] == selection["selected_strategy"]
    ]
    train_cache = load_cache("train", device)
    val_cache = load_cache("val", device)
    backbone = load_backbone()
    prefix = nn.Sequential(backbone.stem, *list(backbone.stages[:3])).to(device).eval()
    prefix.requires_grad_(False)
    tail = nn.Sequential(backbone.stages[3], backbone.final_conv).to(device).eval()
    runs = chosen
    for seed in (22, 33):
        runs.append(train_one(
            selection["selected_strategy"], seed, prefix, tail,
            train_cache, val_cache, args, output,
        ))
        write_json(output / "confirmation_runs.json", runs)
    confirmation = {
        "strategy": selection["selected_strategy"],
        "seeds": [11, 22, 33],
        "selection_sha256": sha(output / "selection.json"),
        "test_seen_during_confirmation_training": False,
        "checkpoint_sha256": {
            row["checkpoint"]: row["checkpoint_sha256"] for row in runs
        },
    }
    write_json(output / "confirmation.json", confirmation)
    print(json.dumps(confirmation, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        required=True,
        choices=("select", "pilot-test", "confirm", "final-test"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.epochs != 150:
        raise ValueError("The controlled comparison preserves 150 epochs")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    args.device = torch.device(args.device)
    output = args.output.resolve()
    if args.phase == "select":
        select(args, output, args.device)
    elif args.phase == "pilot-test":
        evaluate(args, output, args.device, final=False)
    elif args.phase == "confirm":
        confirm(args, output, args.device)
    else:
        evaluate(args, output, args.device, final=True)


if __name__ == "__main__":
    main()
