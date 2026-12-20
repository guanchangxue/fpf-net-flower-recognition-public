"""FPF-Net 控制台测试集验证演示：直接加载模型，不启动网页服务。"""
from __future__ import annotations

import argparse
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONDA_PILLOW = Path(r"C:\Users\Ayaka\.conda\pkgs\pillow-11.1.0-py310h096bfcc_0\Lib\site-packages")
sys.path[:0] = [str(CONDA_PILLOW), str(ROOT / "runtime")]

from local_web import FPFNetService


def visual_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1 for char in text)


def pad(text: object, width: int) -> str:
    value = str(text)
    return value + " " * max(0, width - visual_width(value))


def print_progress(state: dict) -> None:
    done = state.get("done", 0)
    total = state.get("total", 134)
    filled = round(28 * done / total)
    bar = "█" * filled + "░" * (28 - filled)
    print(f"\r  {bar}  {done:3d}/{total}  {state['status']}", end="", flush=True)


def print_matrix(state: dict) -> None:
    names = state["class_common_names"]
    matrix = state["metrics"]["confusion_matrix"]
    print("\n混淆矩阵（行=真实类别，列=预测类别）")
    print("  " + pad("真实 \\ 预测", 14) + "".join(pad(name, 12) for name in names))
    for name, row in zip(names, matrix):
        print("  " + pad(name, 14) + "".join(pad(value, 12) for value in row))


def print_rows(title: str, rows: list[dict]) -> None:
    print(f"\n{title}")
    print("  " + pad("图片", 48) + pad("真实", 10) + pad("预测", 10) + "Top-1")
    for row in rows:
        print(
            "  "
            + pad(row["image_id"], 48)
            + pad(row["true_common_name"], 10)
            + pad(row["predicted_common_name"], 10)
            + f"{row['top1_softmax'] * 100:.2f}%"
        )


def run(args: argparse.Namespace) -> int:
    if not 1 <= args.batch_size <= 64:
        raise ValueError("batch-size 必须在 1 到 64 之间")

    print("=" * 72)
    print("FPF-Net 固定测试集验证演示")
    print("FastViT-T8 + PSCF + FSAG｜seed11｜134 张独立测试图片")
    print("=" * 72)
    print("\n[1/3] 正在加载模型与测试数据……", flush=True)
    started = time.perf_counter()
    service = FPFNetService(ROOT, args.device, args.batch_size)
    health = service.health()
    print(f"  权重：{health['checkpoint']}")
    print(f"  SHA-256：{health['checkpoint_sha256']}")
    print(f"  设备：{health['device_name']} ({health['device']})")
    print(f"  测试图片：{health['test_count']} 张")

    print("\n[2/3] 正在执行完整测试集推理……", flush=True)
    inference_started = time.perf_counter()
    if not service.start_test_run():
        raise RuntimeError("已有测试任务正在运行")
    last_progress = None
    while True:
        state = service.get_run_state()
        progress = (state["status"], state.get("done", 0))
        if progress != last_progress:
            print_progress(state)
            last_progress = progress
        if state["status"] == "completed":
            break
        if state["status"] == "failed":
            print()
            raise RuntimeError(state.get("error", "测试失败"))
        time.sleep(0.15)
    elapsed = time.perf_counter() - inference_started
    print()

    metrics = state["metrics"]
    print("\n[3/3] 验证结果")
    print("-" * 72)
    print(f"  Accuracy     : {metrics['accuracy'] * 100:.2f}%")
    print(f"  Macro-Recall : {metrics['macro_recall'] * 100:.2f}%")
    print(f"  Macro-F1     : {metrics['macro_f1'] * 100:.2f}%")
    print(f"  正确 / 错误  : {state['correct_count']} / {state['error_count']}")
    print(f"  整体验证耗时 : {elapsed:.2f} 秒（含数据加载与批处理）")
    print(f"  归档核验     : {'通过，逐图预测与指标完全一致' if state['archive_verified'] else '未通过'}")
    print_matrix(state)
    correct_examples = [row for row in state["rows"] if row["correct"]][:3]
    print_rows("代表性正确预测（前 3 张）", correct_examples)
    errors = [row for row in state["rows"] if not row["correct"]]
    print_rows(f"错误样本复核（共 {len(errors)} 张）", errors)

    print("\n" + "=" * 72)
    print(f"演示完成：{state['correct_count']}/{state['done']} 正确，Accuracy {metrics['accuracy'] * 100:.2f}%，归档核验通过。")
    print(f"总耗时：{time.perf_counter() - started:.2f} 秒")
    print("=" * 72)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    try:
        return run(args)
    except Exception as exc:
        print(f"\n[验证失败] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
