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

from fastvit_flower_specialized import FastViTFlowerSpecialized
from train_fastvit900_staged import load_backbone, metric

ROOT = Path(__file__).resolve().parents[1]
PREV = ROOT / "models" / "comparison"
DATA = ROOT / "data" / "new_flowers_70_15_15"
VARIANTS = ("baseline", "pscf", "fsag", "pscf_fsag")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def infer(model, features):
    model.eval()
    return torch.cat([model(batch) for batch in features.split(128)])


def run_one(variant, seed, tail, warm_state, train, val, args, output):
    seed_all(seed)
    x, y = train
    vx, vy = val
    model = FastViTFlowerSpecialized(tail, warm_state, variant).to(x.device)
    teacher = infer(model, x).detach()
    initial = metric(infer(model, vx), vy, 3)
    best_score, best_epoch = initial["macro_f1"], 0
    best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bn_before = {
        k: v.detach().cpu().clone()
        for k, v in model.tail.state_dict().items()
        if "running_" in k or "num_batches_tracked" in k
    }
    groups = [
        {"params": [p for p in model.tail.parameters() if p.requires_grad], "lr": 2e-6},
        {"params": model.head.parameters(), "lr": 5e-5},
    ]
    if model.pscf is not None:
        groups.append({"params": model.pscf.parameters(), "lr": 5e-4})
    if model.fsag is not None:
        groups.append({"params": model.fsag.parameters(), "lr": 5e-4})
    optimizer = torch.optim.AdamW(groups, lr=5e-5, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    generator = torch.Generator().manual_seed(10000 + seed)
    history, start = [], time.perf_counter()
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
            raise AssertionError("BN statistics changed")
    path = output / f"{variant}_seed{seed}.pth"
    torch.save({
        "variant": variant, "seed": seed, "best_epoch": best_epoch,
        "state_dict": best, "initial_validation": initial,
    }, path)
    return {
        "variant": variant, "seed": seed, "best_epoch": best_epoch,
        "initial_validation": initial,
        "validation": metric(infer(model, vx), vy, 3),
        "history": history,
        "checkpoint": path.name,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "bn_statistics_unchanged": True,
        "checkpoint_sha256": __import__("hashlib").sha256(path.read_bytes()).hexdigest(),
        "seconds": time.perf_counter() - start,
    }


def aggregate(rows, key):
    result = []
    for variant in VARIANTS:
        selected = [r for r in rows if r["variant"] == variant]
        result.append({
            "variant": variant,
            "seeds": [r["seed"] for r in selected],
            "accuracy_mean": float(np.mean([r[key]["accuracy"] for r in selected])),
            "accuracy_std_ddof0": float(np.std([r[key]["accuracy"] for r in selected])),
            "macro_f1_mean": float(np.mean([r[key]["macro_f1"] for r in selected])),
            "macro_f1_std_ddof0": float(np.std([r[key]["macro_f1"] for r in selected])),
            "macro_recall_mean": float(np.mean([r[key]["macro_recall"] for r in selected])),
            "macro_recall_std_ddof0": float(np.std([r[key]["macro_recall"] for r in selected])),
            "trainable_parameters": selected[0]["trainable_parameters"],
        })
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    args = parser.parse_args()
    if args.result_root.exists() and any(args.result_root.iterdir()):
        raise FileExistsError(args.result_root)
    args.result_root.mkdir(parents=True)
    train_cache = torch.load(
        PREV / "fastvit_t8_train_prefix.pt", weights_only=True
    )
    val_cache = torch.load(
        PREV / "fastvit_t8_val_prefix.pt", weights_only=True
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = load_backbone()
    tail = nn.Sequential(backbone.stages[3], backbone.final_conv).to(device).eval()
    rows = []
    for variant in VARIANTS:
        for seed in args.seeds:
            state = torch.load(
                PREV / f"fastvit_t8_frozen_seed{seed}.pth",
                map_location="cpu",
                weights_only=True,
            )["state_dict"]
            rows.append(run_one(
                variant, seed, tail, state,
                (train_cache["features"].to(device), train_cache["labels"].to(device)),
                (val_cache["features"].to(device), val_cache["labels"].to(device)),
                args, args.result_root,
            ))
            (args.result_root / "run_results.json").write_text(
                json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    payload = {
        "dataset": str(DATA),
        "training": {
            "backbone": "FastViT-T8",
            "variants": VARIANTS,
            "epochs": args.epochs,
            "seeds": args.seeds,
            "same_config": True,
            "mode": "warm-start final-stage fine-tuning with frozen BN",
        },
        "models": aggregate(rows, "validation"),
    }
    (args.result_root / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
