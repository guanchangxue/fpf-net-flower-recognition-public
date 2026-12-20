"""Verify the archive SHA-256 manifest without importing training libraries."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = root / "SHA256SUMS.txt"
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    failed, count = [], 0
    for line in manifest.read_text("utf-8-sig").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split("  ", 1)
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Manifest path escapes package")
        count += 1
        if not path.is_file() or digest(path) != expected:
            failed.append(relative)
    print(f"SHA-256: {count} files checked, {len(failed)} failures")
    for name in failed:
        print("FAIL " + name)
    raise SystemExit(bool(failed))

if __name__ == "__main__":
    main()
