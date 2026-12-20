"""Portable entry point for the selected ResNet-34 submission extension."""
import argparse
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("command", choices=("verify", "screen", "evaluate", "predict"))
parser.add_argument("--runtime", type=Path, default=(ROOT / "../../runtime").resolve())
args, remaining = parser.parse_known_args()
sys.path[:0] = [str(ROOT / "code"), str(args.runtime)]
if args.command == "verify":
    script = ROOT / "code/verify_extension.py"
    sys.argv = [str(script), "--runtime", str(args.runtime), *remaining]
elif args.command == "predict":
    script = ROOT / "code/predict_resnet34.py"
    sys.argv = [str(script), *remaining]
else:
    script = ROOT / "code/train_flower900_benchmark.py"
    sys.argv = [str(script), args.command, *remaining]
runpy.run_path(str(script), run_name="__main__")
