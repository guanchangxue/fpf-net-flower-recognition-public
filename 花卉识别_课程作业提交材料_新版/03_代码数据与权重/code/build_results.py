"""Build verified tables, figures, and a Chinese report from completed runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SEEDS = [11, 22, 33]
VARIANTS = ["baseline", "pscf", "fsag", "pscf_fsag"]
DISPLAYS = {
    "resnet18": "ResNet18",
    "deit_tiny_patch16_224": "DeiT-Tiny",
    "fastvit_t8": "FastViT-T8",
    "baseline": "FastViT-T8 baseline",
    "pscf": "FastViT-T8 + PSCF",
    "fsag": "FastViT-T8 + FSAG",
    "pscf_fsag": "FastViT-T8 + PSCF + FSAG",
}
METRICS = ["accuracy", "macro_f1", "macro_recall"]


def read_json(path):
    if not path.is_file():
        raise FileNotFoundError(f"Required completed experiment output is missing: {path}")
    return json.loads(path.read_text("utf-8"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), "utf-8")


def write_csv(path, rows, fields=None):
    if not rows:
        raise ValueError(f"Refusing to write an empty result table: {path}")
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics_from_matrix(matrix):
    matrix = np.asarray(matrix, dtype=np.int64)
    if matrix.shape != (3, 3) or matrix.min() < 0 or not matrix.sum():
        raise ValueError("Expected a nonempty 3x3 confusion matrix")
    diagonal = np.diag(matrix).astype(float)
    support = matrix.sum(1)
    predicted = matrix.sum(0)
    precision = np.divide(diagonal, predicted, out=np.zeros(3), where=predicted != 0)
    recall = np.divide(diagonal, support, out=np.zeros(3), where=support != 0)
    denominator = predicted + support
    f1 = np.divide(2 * diagonal, denominator, out=np.zeros(3), where=denominator != 0)
    return {
        "accuracy": float(diagonal.sum() / matrix.sum()),
        "macro_f1": float(f1.mean()),
        "macro_recall": float(recall.mean()),
        "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(),
        "per_class_f1": f1.tolist(),
        "support": support.tolist(),
        "confusion_matrix": matrix.tolist(),
    }


def verify_evaluation(payload, classes, expected_keys, specialized):
    if payload["classes"] != classes:
        raise ValueError("Evaluation class order differs from current dataset")
    keys = [(r.get("name", "fastvit_t8"), r["variant"], r["seed"]) for r in payload["runs"]]
    if set(keys) != expected_keys or len(keys) != len(expected_keys):
        raise ValueError("Evaluation is incomplete or contains duplicate runs")
    labels = payload["test_labels"]
    ids = payload["test_image_ids"]
    if len(labels) != len(ids) or len(ids) != len(set(ids)):
        raise ValueError("Test sample identifiers are invalid")
    verified = []
    for run in payload["runs"]:
        if len(run["predictions"]) != len(labels):
            raise ValueError("Prediction count differs from test sample count")
        matrix = np.zeros((3, 3), dtype=np.int64)
        for actual, predicted in zip(labels, run["predictions"]):
            if actual not in (0, 1, 2) or predicted not in (0, 1, 2):
                raise ValueError("Invalid class index in predictions")
            matrix[actual, predicted] += 1
        if matrix.tolist() != run["test"]["confusion_matrix"]:
            raise ValueError("Predictions do not reproduce the saved confusion matrix")
        metrics = metrics_from_matrix(matrix)
        for key in ("accuracy", "macro_f1", "macro_recall"):
            if abs(metrics[key] - run["test"][key]) > 1e-12:
                raise ValueError("Saved evaluation metrics do not match predictions")
        verified.append({**run, "source": "ablation" if specialized else "comparison",
                         "name": run.get("name", "fastvit_t8"), "verified_test": metrics})
    return verified


def aggregate_runs(display, rows, validation_lookup):
    if sorted(r["seed"] for r in rows) != SEEDS:
        raise ValueError(f"Expected all three seeds for {display}")
    result = {"model": display, "seeds": ",".join(map(str, SEEDS)),
              "trainable_parameters": rows[0]["trainable_parameters"]}
    for partition in ("validation", "test"):
        for key in METRICS:
            values = []
            for run in rows:
                if partition == "test":
                    metric = run["verified_test"]
                else:
                    lookup_key = (run["source"], run["name"], run["variant"], run["seed"])
                    metric = metrics_from_matrix(validation_lookup[lookup_key]["validation"]["confusion_matrix"])
                values.append(metric[key])
            result[f"{partition}_{key}_mean"] = float(np.mean(values))
            result[f"{partition}_{key}_std_ddof0"] = float(np.std(values, ddof=0))
    return result


def format_metric(row, partition, metric):
    return (f"{100 * row[f'{partition}_{metric}_mean']:.2f}% "
            f"\u00b1 {100 * row[f'{partition}_{metric}_std_ddof0']:.2f}%")


def result_table(rows, ablation=False):
    headers = ["模型", "验证 Accuracy", "验证 Macro-F1", "验证 Macro-Recall", "测试 Accuracy",
               "测试 Macro-F1", "测试 Macro-Recall"]
    if ablation:
        headers += ["测试 Accuracy 差值", "测试 Macro-F1 差值"]
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join(["---"] + ["---:"] * (len(headers) - 1)) + " |"]
    for row in rows:
        values = [row["model"], format_metric(row, "validation", "accuracy"),
                  format_metric(row, "validation", "macro_f1"), format_metric(row, "validation", "macro_recall"),
                  format_metric(row, "test", "accuracy"), format_metric(row, "test", "macro_f1"),
                  format_metric(row, "test", "macro_recall")]
        if ablation:
            values += [f"{row['delta_test_accuracy_pp']:+.2f} pp",
                       f"{row['delta_test_macro_f1_pp']:+.2f} pp"]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def plot_bars(rows, destination, title, ablation=False):
    colors = ["#2463a2", "#279181", "#e29835"]
    fig, ax = plt.subplots(figsize=(11.8 if ablation else 9.6, 5.5), layout="constrained")
    positions = np.arange(len(rows))
    width = .24
    for index, (metric, label, color) in enumerate(zip(
        METRICS, ["Accuracy", "Macro-F1", "Macro-Recall"], colors,
    )):
        means = 100 * np.array([r[f"test_{metric}_mean"] for r in rows])
        stds = 100 * np.array([r[f"test_{metric}_std_ddof0"] for r in rows])
        bars = ax.bar(positions + (index - 1) * width, means, width, yerr=stds,
                      label=label, color=color, capsize=4, linewidth=.8,
                      error_kw={"ecolor": "#263445", "elinewidth": 1})
        for bar, value, std in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width() / 2, value + std + .45,
                    f"{value:.2f}", ha="center", va="bottom", fontsize=8)
    labels = [r["model"] for r in rows]
    if ablation:
        labels = ["Baseline", "+ PSCF", "+ FSAG", "+ PSCF + FSAG"]
    ax.set_xticks(positions, labels)
    ax.set_ylabel("Test score (%)")
    ax.set_ylim(0, max(104, max(100 * r["test_accuracy_mean"] for r in rows) + 8))
    ax.set_title(title, pad=16, weight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dfe5ec", linewidth=.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=True)
    fig.text(.5, -.015, "Mean and population SD across seeds 11, 22, 33; same 134 test files per seed",
             ha="center", fontsize=9, color="#455267")
    fig.savefig(destination, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_confusion(matrix, destination, test_count):
    matrix = np.asarray(matrix)
    normalized = 100 * matrix / matrix.sum(1, keepdims=True)
    labels = ["Magnolia", "Jacaranda", "Wisteria"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5), layout="constrained")
    for ax, values, title, percent in zip(
        axes, [matrix, normalized], ["Summed prediction counts", "Row-normalized (%)"], [False, True],
    ):
        ax.imshow(values, cmap="Blues", vmin=0, vmax=matrix.max() if not percent else 100)
        ax.set_xticks(range(3), labels, rotation=15)
        ax.set_yticks(range(3), labels)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(title)
        threshold = values.max() / 2
        for row in range(3):
            for column in range(3):
                value = values[row, column]
                ax.text(column, row, f"{value:.1f}%" if percent else str(int(value)),
                        ha="center", va="center", fontsize=12,
                        color="white" if value > threshold else "#182b43")
    fig.suptitle("FastViT-T8 + PSCF + FSAG", fontsize=14, weight="bold")
    fig.text(.5, -.035,
             f"{test_count} test files x 3 seeds = {test_count * 3} prediction events; repeated files, not additional samples",
             ha="center", fontsize=9, color="#455267")
    fig.savefig(destination, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_histories(selected_groups, validation_lookup, destination):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5), layout="constrained")
    colors = ["#2463a2", "#279181", "#e29835", "#96589b"]
    for ax, (title, groups) in zip(axes, selected_groups):
        for color, (display, runs) in zip(colors, groups):
            histories = []
            epochs = None
            for run in runs:
                key = (run["source"], run["name"], run["variant"], run["seed"])
                history = validation_lookup[key]["history"]
                current_epochs = [h["epoch"] for h in history]
                if epochs is not None and epochs != current_epochs:
                    raise ValueError("History epoch counts differ between seeds")
                epochs = current_epochs
                histories.append([h["val_macro_f1"] for h in history])
            values = np.asarray(histories) * 100
            mean, std = values.mean(0), values.std(0)
            ax.plot(epochs, mean, color=color, label=display, linewidth=1.6)
            ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=.12)
        ax.set_title(title, weight="bold")
        ax.set_xlabel("Fine-tuning epoch")
        ax.set_ylabel("Validation Macro-F1 (%)")
        ax.grid(color="#dfe5ec", linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, loc="lower right")
    fig.savefig(destination, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_ablation_training(groups, validation_lookup, destination):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5), layout="constrained")
    colors = ["#2463a2", "#279181", "#e29835", "#96589b"]
    for color, (display, runs) in zip(colors, groups):
        histories = [validation_lookup[(r["source"], r["name"], r["variant"], r["seed"])]["history"]
                     for r in runs]
        epochs = [r["epoch"] for r in histories[0]]
        for ax, key, scale in zip(axes, ["train_loss", "val_macro_f1"], [1, 100]):
            values = scale * np.asarray([[h[key] for h in history] for history in histories])
            mean, std = values.mean(0), values.std(0)
            ax.plot(epochs, mean, color=color, label=display, linewidth=1.6)
            ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=.12)
    for ax, title, ylabel in zip(axes, ["Ablation training loss", "Ablation validation Macro-F1"],
                                 ["Training loss", "Validation Macro-F1 (%)"]):
        ax.set_title(title, weight="bold")
        ax.set_xlabel("Fine-tuning epoch")
        ax.set_ylabel(ylabel)
        ax.grid(color="#dfe5ec", linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, loc="best")
    fig.savefig(destination, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    data = root / "data" / "new_flowers_70_15_15"
    output = root / "results"
    output.mkdir(exist_ok=True)
    classes_metadata = read_json(data / "classes.json")
    classes = [r["label"] for r in classes_metadata]
    common_names = [r["common_name"] for r in classes_metadata]
    spec = read_json(data / "split_spec.json")
    comparison_eval = read_json(root / "models" / "comparison" / "evaluation.json")
    ablation_eval = read_json(root / "models" / "ablation" / "evaluation.json")
    comparison_runs = read_json(root / "models" / "comparison" / "validation_runs.json")
    ablation_runs = read_json(root / "models" / "ablation" / "run_results.json")
    comparison_expected = {(name, variant, seed) for name in
                           ("resnet18", "deit_tiny_patch16_224", "fastvit_t8")
                           for variant in ("frozen", "warm") for seed in SEEDS}
    ablation_expected = {("fastvit_t8", variant, seed) for variant in VARIANTS for seed in SEEDS}
    tested_comparison = verify_evaluation(comparison_eval, classes, comparison_expected, False)
    tested_ablation = verify_evaluation(ablation_eval, classes, ablation_expected, True)
    if (comparison_eval["test_image_ids"] != ablation_eval["test_image_ids"] or
            comparison_eval["test_labels"] != ablation_eval["test_labels"]):
        raise ValueError("Comparison and ablation use different test samples")
    test_count = len(comparison_eval["test_labels"])
    if test_count != spec["overall_counts"]["test"]:
        raise ValueError("Evaluations differ from the dataset split specification")
    validation_lookup = {}
    for source, runs in (("comparison", comparison_runs), ("ablation", ablation_runs)):
        for run in runs:
            key = (source, run.get("name", "fastvit_t8"), run["variant"], run["seed"])
            if key in validation_lookup:
                raise ValueError("Duplicate training run")
            validation_lookup[key] = run
            if len(run["history"]) != 150 or [h["epoch"] for h in run["history"]] != list(range(1, 151)):
                raise ValueError("A run did not preserve the complete 150-epoch budget")
            metrics_from_matrix(run["validation"]["confusion_matrix"])
    if len(validation_lookup) != 30:
        raise ValueError("Expected 18 comparison and 12 ablation training runs")
    main_groups = []
    for name in ("resnet18", "deit_tiny_patch16_224"):
        selected = [r for r in tested_comparison if r["name"] == name and r["variant"] == "warm"]
        main_groups.append((DISPLAYS[name], selected))
    main_groups.append((DISPLAYS["fastvit_t8"], [r for r in tested_ablation if r["variant"] == "baseline"]))
    ablation_groups = [(DISPLAYS[variant], [r for r in tested_ablation if r["variant"] == variant])
                       for variant in VARIANTS]
    comparison_table = [aggregate_runs(display, runs, validation_lookup) for display, runs in main_groups]
    ablation_table = [aggregate_runs(display, runs, validation_lookup) for display, runs in ablation_groups]
    baseline = ablation_table[0]
    for row in ablation_table:
        for key in METRICS:
            row[f"delta_test_{key}_pp"] = 100 * (row[f"test_{key}_mean"] - baseline[f"test_{key}_mean"])
    write_csv(output / "comparison.csv", comparison_table)
    write_csv(output / "ablation.csv", ablation_table)
    all_tested = tested_comparison + tested_ablation
    seed_metrics = []
    for run in all_tested:
        seed_metrics.append({
            "source": run["source"], "name": run["name"], "variant": run["variant"], "seed": run["seed"],
            **{key: run["verified_test"][key] for key in METRICS},
            "test_files": test_count,
        })
    write_csv(output / "test_metrics_by_seed.csv", seed_metrics)
    full_runs = [r for r in tested_ablation if r["variant"] == "pscf_fsag"]
    per_class_seed = []
    for run in full_runs:
        metric = run["verified_test"]
        for index, name in enumerate(common_names):
            per_class_seed.append({
                "seed": run["seed"], "label": classes[index], "common_name": name,
                "precision": metric["per_class_precision"][index],
                "recall": metric["per_class_recall"][index],
                "f1": metric["per_class_f1"][index],
                "test_file_support_per_seed": metric["support"][index],
            })
    per_class = []
    for index, name in enumerate(common_names):
        chosen = [r for r in per_class_seed if r["label"] == classes[index]]
        row = {"label": classes[index], "common_name": name,
               "test_file_support_per_seed": chosen[0]["test_file_support_per_seed"],
               "prediction_events_over_3_seeds": 3 * chosen[0]["test_file_support_per_seed"]}
        for key in ("precision", "recall", "f1"):
            values = [r[key] for r in chosen]
            row[key + "_mean"] = float(np.mean(values))
            row[key + "_std_ddof0"] = float(np.std(values))
        per_class.append(row)
    matrix_sum = np.sum([r["verified_test"]["confusion_matrix"] for r in full_runs], axis=0)
    write_csv(output / "full_model_per_class_by_seed.csv", per_class_seed)
    write_csv(output / "full_model_per_class.csv", per_class)
    write_csv(output / "full_model_confusion_sum.csv", [
        {"true_label": label, **{classes[j]: int(matrix_sum[i, j]) for j in range(3)}}
        for i, label in enumerate(classes)
    ])
    histories, checkpoints = [], []
    for key, run in validation_lookup.items():
        source, name, variant, seed = key
        checkpoint = root / "models" / source / run["checkpoint"]
        if sha(checkpoint) != run["checkpoint_sha256"]:
            raise ValueError("A selected checkpoint differs from its training record")
        checkpoints.append({
            "source": source, "name": name, "variant": variant, "seed": seed,
            "best_epoch": run["best_epoch"], "epochs_trained": len(run["history"]),
            "checkpoint": str(checkpoint.relative_to(root)).replace("\\", "/"),
            "checkpoint_sha256": run["checkpoint_sha256"],
            "trainable_parameters": run["trainable_parameters"],
            "selected_validation_accuracy": run["validation"]["accuracy"],
            "selected_validation_macro_f1": run["validation"]["macro_f1"],
        })
        for item in run["history"]:
            histories.append({"source": source, "name": name, "variant": variant, "seed": seed, **item})
    write_csv(output / "selected_checkpoints.csv", checkpoints)
    write_csv(output / "training_histories.csv", histories)
    for source, payload, runs in (("comparison", comparison_eval, tested_comparison),
                                  ("ablation", ablation_eval, tested_ablation)):
        predictions = []
        for run in runs:
            for image_id, actual, predicted in zip(payload["test_image_ids"], payload["test_labels"], run["predictions"]):
                predictions.append({
                    "source": source, "name": run["name"], "variant": run["variant"], "seed": run["seed"],
                    "image_id": image_id, "true_label": classes[actual],
                    "predicted_label": classes[predicted], "correct": int(actual == predicted),
                })
        write_csv(output / f"test_predictions_{source}.csv", predictions)
    plot_bars(comparison_table, output / "comparison.png", "Warm-start model comparison")
    plot_bars(ablation_table, output / "ablation.png", "FastViT-T8 ablation", True)
    plot_confusion(matrix_sum, output / "full_model_confusion.png", test_count)
    plot_histories([("Matched comparison", main_groups), ("FastViT ablation", ablation_groups)],
                   validation_lookup, output / "validation_curves.png")
    plot_ablation_training(ablation_groups, validation_lookup, output / "training_curves.png")
    with (data / "annotations.csv").open(encoding="utf-8-sig", newline="") as stream:
        annotations = list(csv.DictReader(stream))
    group_counts = Counter(r["group_id"] for r in annotations)
    repeated_groups = sum(count > 1 for count in group_counts.values())
    repeated_images = sum(count for count in group_counts.values() if count > 1)
    test_groups = len({r["group_id"] for r in annotations if r["split"] == "test"})
    consolidated = {
        "classes": classes_metadata, "split_spec": spec, "seeds": SEEDS,
        "summary_statistic": "arithmetic mean and population standard deviation, ddof=0",
        "matched_comparison": comparison_table, "ablation": ablation_table,
        "full_model_per_class": per_class, "full_model_per_class_by_seed": per_class_seed,
        "full_model_confusion_sum": matrix_sum.tolist(),
        "test_file_count": test_count, "test_source_groups": test_groups,
        "full_model_prediction_events": 3 * test_count,
        "test_metrics_by_seed": seed_metrics,
        "selected_checkpoints": checkpoints,
        "evaluation_sha256": {
            source: sha(root / "models" / source / "evaluation.json") for source in ("comparison", "ablation")
        },
    }
    write_json(output / "consolidated_results.json", consolidated)
    split_lines = ["| 类别 | 总数 | 训练 | 验证 | 测试 |", "|---|---:|---:|---:|---:|"]
    for item in classes_metadata:
        counts = spec["counts_per_class"][item["label"]]
        split_lines.append(f"| {item['common_name']} | {item['count']} | {counts['train']} | {counts['val']} | {counts['test']} |")
    split_lines.append(f"| 合计 | {len(annotations)} | {spec['overall_counts']['train']} | {spec['overall_counts']['val']} | {test_count} |")
    class_lines = ["| 类别 | 每种子测试文件数 | Precision | Recall | F1 |",
                   "|---|---:|---:|---:|---:|"]
    for row in per_class:
        formatted = [f"{100 * row[key + '_mean']:.2f}% \u00b1 {100 * row[key + '_std_ddof0']:.2f}%"
                     for key in ("precision", "recall", "f1")]
        class_lines.append("| " + " | ".join([row["common_name"], str(row["test_file_support_per_seed"]), *formatted]) + " |")
    selected_lines = ["| 实验 | 种子 11 最佳轮次 | 种子 22 最佳轮次 | 种子 33 最佳轮次 | 可训练参数 |",
                      "|---|---:|---:|---:|---:|"]
    for display, runs in main_groups[:2] + ablation_groups:
        selected = sorted(runs, key=lambda r: r["seed"])
        epochs = [validation_lookup[(r["source"], r["name"], r["variant"], r["seed"])]["best_epoch"] for r in selected]
        selected_lines.append("| " + " | ".join([display, *map(str, epochs), f"{selected[0]['trainable_parameters']:,}"]) + " |")
    full = ablation_table[-1]
    report = f"""# 玉兰、蓝花楹与紫藤：对比实验和消融实验

本次实验使用 ResNet18、DeiT-Tiny、FastViT-T8 及 PSCF、FSAG 模块，在校内拍摄的 {len(annotations)} 张图片上重新划分、提取特征、训练和评估。训练配置沿用原设置。完整模型 FastViT-T8 + PSCF + FSAG 的测试 Accuracy 为 {format_metric(full, 'test', 'accuracy')}，Macro-F1 为 {format_metric(full, 'test', 'macro_f1')}，宏平均召回率为 {format_metric(full, 'test', 'macro_recall')}；相对消融 baseline 的差值分别为 {full['delta_test_accuracy_pp']:+.2f}、{full['delta_test_macro_f1_pp']:+.2f} 个百分点。

## 数据与划分

{chr(10).join(split_lines)}

- 按类别采用原 70%/15%/15% 比例和划分种子 **20261103**；每类训练和验证数量四舍五入，测试集取余数。
- 保留全部原图片字节、像素和 EXIF。所有照片均为校内拍摄，标签按玉兰、蓝花楹、紫藤三个类别文件夹整理。
- 共 {len(group_counts)} 个来源组；{repeated_groups} 个已确认的重复、重编码、裁剪或同场景组涉及 {repeated_images} 张文件，同组始终进入同一划分。候选由感知哈希筛选并经图片核对。
- 测试集为 **{test_count} 张文件、{test_groups} 个已识别来源组**。缺少拍摄来源元数据，分组仅覆盖已确认的关系。
- 数据明细：[annotations.csv](../data/new_flowers_70_15_15/annotations.csv)、[split_spec.json](../data/new_flowers_70_15_15/split_spec.json)。

## 训练设置

| 设置 | 沿用值 |
|---|---|
| 随机种子 | 11、22、33 |
| 阶段 A | 冻结预训练描述子，仅训练随机线性分类头 150 轮 |
| 阶段 B / 消融 | 载入该种子的阶段 A 最佳分类头，再训练 150 轮 |
| 输入预处理 | Resize(256)、CenterCrop(224)、ImageNet mean/std；沿用原加载器 EXIF 行为 |
| Batch size | 128；末批保留 |
| 优化器 / 权重衰减 | AdamW / 0.0001 |
| 学习率 | 阶段 A 0.0005；阶段 B 分类头 0.00005、尾部 0.000002；PSCF / FSAG 0.0005 |
| 学习率调度 | CosineAnnealingLR，T_max=150 |
| 损失 | 标签平滑交叉熵 0.05；阶段 B 加入固定阶段 A 教师 KL 一致性，T=2、权重 0.25，并乘 T² |
| 梯度裁剪 | 范数 1.0 |
| 随机数据增强 / AMP | 均关闭 |
| 检查点选择 | 仅验证集 Macro-F1；严格变好才更新，保留最早最佳；阶段 B 包含第 0 轮 |
| 可训练尾部 | ResNet18 的 layer4；DeiT 最后两个 block 和最终归一化；FastViT stage[3] 与 final_conv |

沿用原实际执行的 BN 设置：比较脚本的 BN 运行统计和仿射参数均冻结；FastViT 消融脚本冻结运行统计，仿射参数参与训练。这一区别与原保存权重及可训练参数数目一致。每个变体和种子从同一份初始尾部的独立副本开始，防止前一次实验权重传递。

共完成 **30 次、每次 150 轮**训练：3 个骨干 × 2 个阶段 × 3 个种子，以及 4 个消融变体 × 3 个种子。FastViT 的阶段 A 为消融提供同种子分类头。新数据的所有特征缓存和阶段 A 分类头均重新生成。

所有表格均为三个种子的算术均值 ± **总体标准差（ddof=0）**。Macro-Recall 为各类别召回率的等权均值；pp 表示百分点差值。

## 对比实验

主表与原最终结果表口径一致：ResNet18、DeiT-Tiny 使用比较脚本的 warm 阶段，FastViT-T8 使用消融实验的 baseline。比较脚本另有 FastViT warm 结果，完整保留于逐种子 CSV 和原 JSON。

{result_table(comparison_table)}

![对比实验测试指标](comparison.png)

## 消融实验

四个变体共享数据划分、阶段 A 分类头、训练预算及超参数。差值均相对该表 baseline 计算。

{result_table(ablation_table, True)}

![消融实验测试指标](ablation.png)

## 完整模型逐类结果

模型为 **FastViT-T8 + PSCF + FSAG**。下表逐类 Precision、Recall、F1 先按每个种子分别计算，再取三种子均值和总体标准差。

{chr(10).join(class_lines)}

![完整模型混淆矩阵](full_model_confusion.png)

混淆矩阵行是真实类别，列是预测类别；类别顺序为玉兰、蓝花楹、紫藤。计数图对三个种子的预测矩阵求和，行支持数为 {', '.join(map(str, matrix_sum.sum(1).tolist()))}，合计 **{3 * test_count} 次预测事件 = {test_count} 张相同测试文件 × 3 个种子**，并未增加测试文件数量。归一化图按行计算百分比。

## 检查点与训练过程

{chr(10).join(selected_lines)}

第 0 轮表示阶段 A 初始化已经取得阶段 B 的最佳验证分数；各次训练仍完整执行 150 轮。上表对应主表和四组消融；全部 30 次训练的选择轮次、参数量和 SHA256 见 [selected_checkpoints.csv](selected_checkpoints.csv)。

![验证集训练曲线](validation_curves.png)

曲线为每轮验证 Macro-F1 的三种子均值，阴影为总体标准差；仅使用验证集形成训练曲线和选择检查点。所有变体完成选择并写入锁定文件后，再执行测试评估。

![消融训练损失与验证曲线](training_curves.png)

消融曲线按每个训练轮次对三个种子求均值，阴影为总体标准差；训练损失包含监督项和一致性项。

## 复现与结果文件

- [comparison.csv](comparison.csv)、[ablation.csv](ablation.csv)：主表精确数值；CSV 比率字段范围为 0–1，差值字段单位为 pp。
- [test_metrics_by_seed.csv](test_metrics_by_seed.csv)：全部 30 个已训练状态对应的逐种子测试指标。
- [full_model_per_class.csv](full_model_per_class.csv)、[full_model_per_class_by_seed.csv](full_model_per_class_by_seed.csv)、[full_model_confusion_sum.csv](full_model_confusion_sum.csv)：完整模型逐类统计和原始矩阵。
- [training_histories.csv](training_histories.csv)：全部 4500 条训练轮次记录。
- [test_predictions_comparison.csv](test_predictions_comparison.csv)、[test_predictions_ablation.csv](test_predictions_ablation.csv)：逐文件预测，便于追溯误分类。
- [consolidated_results.json](consolidated_results.json)：汇总数据、检查点校验信息及输入评估文件 SHA256。
- 原训练代码、原权重和本次适配代码分别保留在包内；从包目录设置 code 与 runtime 为 PYTHONPATH，运行 `python code/run_experiments.py`，完成后运行 `python code/build_results.py --root .` 重新生成本报告。

本次适配支持 892 张及每类不同数量的数据校验，按原预处理加载较大图片时将 Pillow 解压像素阈值设为 200M，按原固定版方案为各次消融独立复制尾部，并从选中的最佳检查点回算验证指标。优化器、学习率、训练轮数、种子和损失等设置保持原值。

## 解释范围

结果描述本次固定划分上的模型表现；种子标准差反映固定数据划分下初始化与训练随机性的差异，不涵盖重新划分数据的变化，不是总体置信区间，也不能直接解释为显著性。三种子反复预测同一批测试文件，{3 * test_count} 次预测事件不能当作 {3 * test_count} 个独立测试样本。已知重复与同场景文件采用组内划分，但未知来源关系和文件夹标签噪声仍可能影响外推表现。
"""
    (output / "实验报告.md").write_text(report, "utf-8")
    print(json.dumps({"report": str(output / "实验报告.md"),
                      "comparison": comparison_table, "ablation": ablation_table}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
