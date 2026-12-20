"""Run all archived budgets, then evaluate the locked checkpoints."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "new_flowers_70_15_15"
COMPARISON = ROOT / "models" / "comparison"
ABLATION = ROOT / "models" / "ablation"


def main():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "code") + os.pathsep + str(ROOT / "runtime")
    env["PYTHONUTF8"] = "1"
    started = time.time()
    steps = []
    if not (COMPARISON / "selection_lock.json").exists():
        args = ["train_flower900_benchmark.py", "screen", "--data", str(DATA),
                "--output", str(COMPARISON), "--models", "resnet18",
                "deit_tiny_patch16_224", "fastvit_t8", "--epochs", "150",
                "--seeds", "11", "22", "33"]
        if (COMPARISON / "protocol.json").exists():
            args.append("--resume")
        steps.append(("comparison_train", args))
    args = ["run_ablation.py", "--data", str(DATA), "--comparison", str(COMPARISON),
            "--output", str(ABLATION), "--phase", "train", "--resume"]
    steps.append(("ablation_train", args))
    if not (COMPARISON / "evaluation.json").exists():
        steps.append(("comparison_test", ["train_flower900_benchmark.py", "evaluate",
                                         "--output", str(COMPARISON)]))
    steps.append(("ablation_test", ["run_ablation.py", "--data", str(DATA),
                  "--comparison", str(COMPARISON), "--output", str(ABLATION),
                  "--phase", "evaluate", "--resume"]))
    completed = []
    for name, args in steps:
        print(f"START {name}", flush=True)
        log_path = ROOT / "results" / (name + ".log")
        with log_path.open("a", encoding="utf-8") as log:
            log.write("\nCOMMAND " + repr([sys.executable, *args]) + "\n")
            log.flush()
            process = subprocess.run([sys.executable, "-u", str(ROOT / "code" / args[0]), *args[1:]],
                                     env=env, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        if process.returncode:
            raise RuntimeError(f"{name} failed with {process.returncode}; see {log_path}")
        completed.append(name)
        print(f"FINISHED {name}", flush=True)
    (ROOT / "results" / "execution_complete.json").write_text(json.dumps({
        "status": "complete", "completed_steps": completed, "seconds": time.time() - started,
        "python": sys.executable,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
