"""在固定测试集上评估 FPF-Net 的亮度与 Gamma 光照鲁棒性，不训练或重新选模。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import PIL
import torch
import torchvision
from PIL import Image, features as pillow_features
from torchvision import transforms

from train_fastvit900_staged import load_backbone
from fastvit_flower_specialized import FastViTFlowerSpecialized

SEEDS = (11, 22, 33)
CONDITIONS = (
    {"id": "clean", "family": "clean", "parameter": 1.0, "label": "原始图像"},
    {"id": "brightness_0.60", "family": "brightness", "parameter": 0.60, "label": "亮度 ×0.60"},
    {"id": "brightness_0.80", "family": "brightness", "parameter": 0.80, "label": "亮度 ×0.80"},
    {"id": "brightness_1.20", "family": "brightness", "parameter": 1.20, "label": "亮度 ×1.20"},
    {"id": "brightness_1.40", "family": "brightness", "parameter": 1.40, "label": "亮度 ×1.40"},
    {"id": "gamma_0.60", "family": "gamma", "parameter": 0.60, "label": "Gamma 0.60（提亮）"},
    {"id": "gamma_0.80", "family": "gamma", "parameter": 0.80, "label": "Gamma 0.80（提亮）"},
    {"id": "gamma_1.25", "family": "gamma", "parameter": 1.25, "label": "Gamma 1.25（压暗）"},
    {"id": "gamma_1.60", "family": "gamma", "parameter": 1.60, "label": "Gamma 1.60（压暗）"},
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metrics_from_confusion(matrix: np.ndarray) -> dict:
    matrix = matrix.astype(np.int64)
    tp = np.diag(matrix).astype(np.float64)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    return {
        "accuracy": float(tp.sum() / matrix.sum()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class_recall": recall.tolist(),
        "per_class_precision": precision.tolist(),
        "per_class_f1": f1.tolist(),
        "confusion_matrix": matrix.tolist(),
        "correct_count": int(tp.sum()),
        "test_count": int(matrix.sum()),
    }


def photometric_transform(images: torch.Tensor, condition: dict) -> torch.Tensor:
    if condition["family"] == "brightness":
        return (images * condition["parameter"]).clamp(0.0, 1.0)
    if condition["family"] == "gamma":
        # 定义为 I_out = I_in ** gamma；小于1提亮，大于1压暗。
        return images.clamp(0.0, 1.0).pow(condition["parameter"])
    return images


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    root = args.root.resolve()
    output_dir = args.output_dir.resolve()
    if not output_dir.is_dir():
        raise FileNotFoundError(output_dir)
    data_dir = root / "data" / "new_flowers_70_15_15"
    annotations = json.loads((data_dir / "annotations.json").read_text(encoding="utf-8"))
    test_items = sorted((item for item in annotations if item["split"] == "test"), key=lambda item: item["image_id"])
    if len(test_items) != 134:
        raise ValueError(f"Expected 134 fixed test images, got {len(test_items)}")

    torch.set_num_threads(4)
    Image.MAX_IMAGE_PIXELS = 200_000_000
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = load_backbone().eval()
    prefix = torch.nn.Sequential(backbone.stem, *list(backbone.stages[:3])).to(device).eval()
    tail = torch.nn.Sequential(backbone.stages[3], backbone.final_conv).eval()

    first_saved = torch.load(root / "models/ablation/pscf_fsag_seed11.pth", map_location="cpu", weights_only=True)
    class_names = first_saved["classes"]
    if first_saved["variant"] != "pscf_fsag" or class_names != [
        "magnolia_denudata", "jacaranda_mimosifolia", "wisteria_sinensis"
    ]:
        raise ValueError("Unexpected FPF-Net variant or class order")
    labels = torch.tensor([class_names.index(item["label"]) for item in test_items], dtype=torch.long)

    geometry = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    base_images = []
    for item in test_items:
        with Image.open(data_dir / item["relative_path"]) as image:
            base_images.append(geometry(image.convert("RGB")))
    base_images = torch.stack(base_images)
    mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)

    archived_predictions = {}
    with (root / "results/test_predictions_ablation.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["variant"] == "pscf_fsag":
                archived_predictions[(int(row["seed"]), row["image_id"])] = row["predicted_label"]
    if len(archived_predictions) != 402:
        raise ValueError(f"Expected 402 archived FPF-Net predictions, got {len(archived_predictions)}")
    archived_metrics = json.loads((root / "results/results_full_model_class_metrics.json").read_text(encoding="utf-8"))
    archived_by_seed = {int(item["seed"]): item["test"] for item in archived_metrics["seed_runs"]}

    per_seed_results = []
    prediction_rows = []
    checkpoint_records = []
    with torch.no_grad():
        for seed in SEEDS:
            checkpoint = root / f"models/ablation/pscf_fsag_seed{seed}.pth"
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if saved["variant"] != "pscf_fsag" or saved["classes"] != class_names:
                raise ValueError(f"Unexpected checkpoint content: {checkpoint}")
            head = {"weight": saved["state_dict"]["head.weight"], "bias": saved["state_dict"]["head.bias"]}
            model = FastViTFlowerSpecialized(tail, head, saved["variant"]).to(device).eval()
            model.load_state_dict(saved["state_dict"], strict=True)
            checkpoint_records.append({"seed": seed, "path": f"models/ablation/{checkpoint.name}", "sha256": sha256(checkpoint)})

            for condition in CONDITIONS:
                all_probabilities = []
                for start in range(0, len(test_items), args.batch_size):
                    raw_batch = base_images[start:start + args.batch_size].to(device)
                    changed = photometric_transform(raw_batch, condition)
                    normalized = (changed - mean) / std
                    all_probabilities.append(model(prefix(normalized)).softmax(dim=-1).cpu())
                probabilities = torch.cat(all_probabilities)
                predicted = probabilities.argmax(dim=-1)
                matrix = np.zeros((3, 3), dtype=np.int64)
                for truth, prediction in zip(labels.tolist(), predicted.tolist()):
                    matrix[truth, prediction] += 1
                result = {"seed": seed, **condition, **metrics_from_confusion(matrix)}
                per_seed_results.append(result)

                for index, item in enumerate(test_items):
                    scores = probabilities[index]
                    prediction_index = int(predicted[index])
                    prediction_name = class_names[prediction_index]
                    prediction_rows.append({
                        "condition": condition["id"], "seed": seed, "image_id": item["image_id"],
                        "true_label": item["label"], "predicted_label": prediction_name,
                        "correct": int(prediction_name == item["label"]),
                        "top1_softmax": f"{float(scores[prediction_index]):.9f}",
                        **{f"score_{name}": f"{float(scores[class_index]):.9f}" for class_index, name in enumerate(class_names)},
                    })

                if condition["id"] == "clean":
                    mismatches = [item["image_id"] for item, prediction in zip(test_items, predicted.tolist())
                                  if archived_predictions[(seed, item["image_id"])] != class_names[prediction]]
                    reference = archived_by_seed[seed]
                    metric_match = all(abs(result[key] - reference[key]) < 1e-12
                                       for key in ("accuracy", "macro_recall", "macro_f1"))
                    if mismatches or not metric_match or result["confusion_matrix"] != reference["confusion_matrix"]:
                        raise RuntimeError(f"Clean inference does not match archive for seed {seed}: {mismatches[:5]}")
                    print(f"seed={seed} clean archive match: 134/134 predictions", flush=True)
                print(f"seed={seed} condition={condition['id']} accuracy={result['accuracy'] * 100:.2f}%", flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    summary = []
    clean_accuracy = float(np.mean([item["accuracy"] for item in per_seed_results if item["id"] == "clean"]))
    for condition in CONDITIONS:
        subset = [item for item in per_seed_results if item["id"] == condition["id"]]
        entry = {key: value for key, value in condition.items()}
        for metric in ("accuracy", "macro_recall", "macro_f1"):
            values = np.array([item[metric] for item in subset], dtype=np.float64)
            entry[f"{metric}_mean"] = float(values.mean())
            entry[f"{metric}_std_ddof0"] = float(values.std(ddof=0))
        entry["accuracy_drop_vs_clean"] = float(clean_accuracy - entry["accuracy_mean"])
        entry["per_class_recall_mean"] = np.mean([item["per_class_recall"] for item in subset], axis=0).tolist()
        entry["pooled_confusion_matrix"] = np.sum([item["confusion_matrix"] for item in subset], axis=0).tolist()
        summary.append(entry)

    payload = {
        "experiment": "FPF-Net illumination robustness diagnostic on the fixed 134-file test set",
        "model": "FastViT-T8 + PSCF + FSAG",
        "seeds": list(SEEDS),
        "test_images_per_seed": 134,
        "conditions": list(CONDITIONS),
        "protocol": {
            "order": "RGB -> Resize 256 -> CenterCrop 224 -> ToTensor -> illumination transform -> ImageNet normalization",
            "brightness": "I_out = clip(I_in * factor, 0, 1)",
            "gamma": "I_out = I_in ** gamma; gamma < 1 brightens, gamma > 1 darkens",
            "clean_control": "factor=1 / gamma=1; all 402 predictions and per-seed metrics exactly match the archived results",
            "selection": "No retraining, no checkpoint selection, no tuning on transformed test images",
            "scope": "Deterministic photometric diagnostic derived from the same fixed test photos; not an independent real-illumination dataset",
            "softmax_note": "Softmax scores are uncalibrated and are not calibrated confidence probabilities",
        },
        "clean_archive_validation": {"prediction_match_count": 402, "prediction_mismatch_count": 0, "metrics_match": True},
        "class_names": class_names,
        "class_common_names": ["玉兰", "蓝花楹", "紫藤"],
        "annotations_sha256": sha256(data_dir / "annotations.json"),
        "checkpoints": checkpoint_records,
        "runtime": {
            "python": __import__("sys").executable, "torch": torch.__version__, "torchvision": torchvision.__version__,
            "pillow": PIL.__version__, "pillow_path": str(Path(PIL.__file__).resolve()),
            "jpeg_decoder_version": pillow_features.version("jpg"),
            "libjpeg_turbo_version": pillow_features.version("libjpeg_turbo"),
            "device": str(device), "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "precision": "float32", "batch_size": args.batch_size,
        },
        "summary": summary,
        "per_seed_results": per_seed_results,
    }
    (output_dir / "illumination_robustness_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    with (output_dir / "illumination_robustness_summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["condition", "family", "parameter", "label", "accuracy_mean_pct", "accuracy_std_pp",
                  "macro_recall_mean_pct", "macro_recall_std_pp", "macro_f1_mean_pct", "macro_f1_std_pp",
                  "accuracy_drop_pp_vs_clean", "recall_magnolia_pct", "recall_jacaranda_pct", "recall_wisteria_pct"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in summary:
            writer.writerow({
                "condition": item["id"], "family": item["family"], "parameter": item["parameter"], "label": item["label"],
                "accuracy_mean_pct": f"{item['accuracy_mean'] * 100:.4f}",
                "accuracy_std_pp": f"{item['accuracy_std_ddof0'] * 100:.4f}",
                "macro_recall_mean_pct": f"{item['macro_recall_mean'] * 100:.4f}",
                "macro_recall_std_pp": f"{item['macro_recall_std_ddof0'] * 100:.4f}",
                "macro_f1_mean_pct": f"{item['macro_f1_mean'] * 100:.4f}",
                "macro_f1_std_pp": f"{item['macro_f1_std_ddof0'] * 100:.4f}",
                "accuracy_drop_pp_vs_clean": f"{item['accuracy_drop_vs_clean'] * 100:.4f}",
                "recall_magnolia_pct": f"{item['per_class_recall_mean'][0] * 100:.4f}",
                "recall_jacaranda_pct": f"{item['per_class_recall_mean'][1] * 100:.4f}",
                "recall_wisteria_pct": f"{item['per_class_recall_mean'][2] * 100:.4f}",
            })

    with (output_dir / "illumination_robustness_predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["condition", "seed", "image_id", "true_label", "predicted_label", "correct", "top1_softmax",
                  *[f"score_{name}" for name in class_names]]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(prediction_rows)

    print(json.dumps({"output_dir": str(output_dir), "conditions": len(CONDITIONS), "seeds": len(SEEDS),
                      "prediction_rows": len(prediction_rows),
                      "accuracy_by_condition": {item["id"]: round(item["accuracy_mean"] * 100, 4) for item in summary}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
