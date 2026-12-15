"""Verify the distributed source files, inputs, results and documentation."""
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parent
lines = (root / "SHA256SUMS").read_text().splitlines()
for line in lines:
    expected, name = line.split("  ", maxsplit=1)
    path = root / name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"Missing or changed: {name}")
print(f"Verified {len(lines)} project files.")
