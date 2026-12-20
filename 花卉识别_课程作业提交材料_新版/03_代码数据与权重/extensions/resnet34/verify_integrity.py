"""Validate packaged files against SHA256SUMS.txt."""
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parent
failures = []
records = (ROOT / "SHA256SUMS.txt").read_text("utf-8").splitlines()
for record in records:
    expected, name = record.split("  ", 1)
    path = ROOT / name
    if not path.is_file():
        failures.append(name + ": missing")
        continue
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        failures.append(name + ": SHA-256 mismatch")
print(f"Integrity: {len(records)} files, {len(failures)} failures")
for failure in failures:
    print(failure)
raise SystemExit(bool(failures))
