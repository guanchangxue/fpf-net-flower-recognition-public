from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import timm
from timm.models.fastvit import checkpoint_filter_fn

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "new_flowers_70_15_15"
PREV = ROOT / "models" / "comparison"
WEIGHTS = ROOT / "weights" / "fastvit_t8.pth.tar"
VARIANTS = ("warm_head", "warm_tail", "warm_tail_detail")


def sha(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_backbone():
    model = timm.create_model("fastvit_t8", pretrained=False, num_classes=1000)
    checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint_filter_fn(checkpoint["state_dict"], model), strict=True)
    model.reset_classifier(0)
    return model.eval()


def detail_statistics(features):
    if features.ndim != 4 or features.shape[1] != 192:
        raise ValueError("Expected FastViT stage-2 Bx192x14x14 features")
    mean = features.mean((-2, -1))
    std = features.var((-2, -1), unbiased=False).add(1e-6).sqrt()
    return torch.cat([mean, std], dim=1)


class DetailResidual(nn.Module):
    def __init__(self, train_features, classes):
        super().__init__()
        stats = detail_statistics(train_features)
        self.register_buffer("mean", stats.mean(0))
        self.register_buffer("std", stats.std(0, unbiased=False).clamp_min(1e-3))
        self.projection = nn.Linear(384, classes)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, features):
        stats = ((detail_statistics(features) - self.mean) / self.std).clamp(-5, 5)
        return 0.2 * self.projection(stats)


class WarmFastViT(nn.Module):
    def __init__(self, tail, warm_head, train_features, variant, classes):
        super().__init__()
        self.tail = tail
        self.tail.requires_grad_(variant != "warm_head")
        for module in self.tail.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.requires_grad_(False)
        self.head = nn.Linear(768, classes)
        self.head.load_state_dict(warm_head)
        self.detail = (
            DetailResidual(train_features, classes)
            if variant == "warm_tail_detail"
            else None
        )

    def train(self, mode=True):
        super().train(mode)
        for module in self.tail.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self

    def forward(self, prefix_features):
        feature = self.tail(prefix_features)
        output = self.head(feature.mean((-2, -1)))
        if self.detail is not None:
            output = output + self.detail(prefix_features)
        return output


def metric(logits, labels, classes):
    matrix = np.zeros((classes, classes), dtype=np.int64)
    pred = logits.argmax(1).cpu().tolist()
    true = labels.cpu().tolist()
    for a, b in zip(true, pred):
        matrix[a, b] += 1
    f1s = []
    for i in range(classes):
        tp = matrix[i, i]
        f1s.append(2 * tp / max(1, matrix[i].sum() + matrix[:, i].sum()))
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
    return torch.cat([model(chunk) for chunk in features.split(128)])


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_one(variant, seed, tail, state, train, val, args, output):
    seed_all(seed)
    x, y = train
    vx, vy = val
    model = WarmFastViT(tail, state, x, variant, 3).to(x.device)
    teacher = infer(model, x).detach()
    initial = metric(infer(model, vx), vy, 3)
    best_score, best_epoch = initial["macro_f1"], 0
    best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bn_before = {
        k: v.detach().cpu().clone()
        for k, v in model.tail.state_dict().items()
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
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    generator = torch.Generator().manual_seed(10000 + seed)
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(y), generator=generator).to(x.device)
        losses = []
        for ids in order.split(128):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[ids])
            supervised = F.cross_entropy(logits, y[ids], label_smoothing=0.05)
            consistency = 4 * F.kl_div(
                F.log_softmax(logits / 2, -1),
                F.softmax(teacher[ids] / 2, -1),
                reduction="batchmean",
            )
            loss = supervised + 0.25 * consistency
            loss.backward()
            nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()
            losses.append(loss.detach() * len(ids))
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
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch in (1, 50, 100, args.epochs):
            print(
                f"{variant} seed={seed} epoch={epoch} "
                f"val_f1={validation['macro_f1']:.4f}",
                flush=True,
            )
    for key, value in model.tail.state_dict().items():
        if key in bn_before and not torch.equal(value.cpu(), bn_before[key]):
            raise AssertionError("FastViT BN statistics changed")
    checkpoint = output / f"{variant}_seed{seed}.pth"
    torch.save({
        "variant": variant, "seed": seed, "best_epoch": best_epoch,
        "state_dict": best, "initial_validation": initial,
    }, checkpoint)
    return {
        "variant": variant, "seed": seed, "best_epoch": best_epoch,
        "initial_validation": initial,
        "validation": metric(infer(model, vx), vy, 3),
        "history": history,
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": sha(checkpoint),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "bn_statistics_unchanged": True,
        "seconds": time.perf_counter() - started,
    }


def aggregate(runs, field):
    result = []
    for variant in VARIANTS:
        rows = [r for r in runs if r["variant"] == variant]
        result.append({
            "variant": variant,
            "seeds": [r["seed"] for r in rows],
            "accuracy_mean": float(np.mean([r[field]["accuracy"] for r in rows])),
            "accuracy_std_ddof0": float(np.std([r[field]["accuracy"] for r in rows])),
            "macro_f1_mean": float(np.mean([r[field]["macro_f1"] for r in rows])),
            "macro_f1_std_ddof0": float(np.std([r[field]["macro_f1"] for r in rows])),
            "macro_recall_mean": float(np.mean([r[field]["macro_recall"] for r in rows])),
            "macro_recall_std_ddof0": float(np.std([r[field]["macro_recall"] for r in rows])),
            "trainable_parameters": rows[0]["trainable_parameters"],
        })
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    args = parser.parse_args()
    if args.result_root.exists() and any(args.result_root.iterdir()):
        raise FileExistsError(args.result_root)
    args.result_root.mkdir(parents=True)
    with (args.data_root / "annotations.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))
    train_cache = torch.load(
        PREV / "fastvit_t8_train_prefix.pt", weights_only=True
    )
    val_cache = torch.load(
        PREV / "fastvit_t8_val_prefix.pt", weights_only=True
    )
    train_features = train_cache["features"]
    train_labels = train_cache["labels"]
    val_features = val_cache["features"]
    val_labels = val_cache["labels"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = load_backbone()
    tail = nn.Sequential(backbone.stages[3], backbone.final_conv).to(device).eval()
    results = []
    for variant in VARIANTS:
        for seed in args.seeds:
            state = torch.load(
                PREV / f"fastvit_t8_frozen_seed{seed}.pth",
                map_location="cpu",
                weights_only=True,
            )["state_dict"]
            results.append(run_one(
                variant, seed, tail, state,
                (train_features.to(device), train_labels.to(device)),
                (val_features.to(device), val_labels.to(device)),
                args, args.result_root,
            ))
            (args.result_root / "run_results.json").write_text(
                json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    payload = {
        "dataset": {
            "root": str(args.data_root),
            "images": len(rows),
            "split_counts": {
                s: sum(r["split"] == s for r in rows)
                for s in ("train", "val", "test")
            },
        },
        "training": {
            "backbone": "FastViT-T8",
            "epochs": args.epochs,
            "seeds": args.seeds,
            "mode": "warm-start final-stage fine-tuning with frozen BN",
            "detail": "stage-2 192x14x14 mean/std residual",
            "device": str(
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else "cpu"
            ),
        },
        "models": aggregate(results, "validation"),
    }
    (args.result_root / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
