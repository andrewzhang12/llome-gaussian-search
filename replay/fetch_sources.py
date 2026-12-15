"""Fetch the two pinned public Design-Bench files for a raw-data replay."""
import hashlib
import urllib.request
from pathlib import Path

from replay import DIGESTS

REV = "79006c5105c6d0da75b2d9b599f31a5e74136778"
BASE = f"https://huggingface.co/datasets/beckhamc/design_bench_data/resolve/{REV}/tf_bind_8-SIX6_REF_R1"


def main():
    output = Path(__file__).resolve().parent / "data"
    output.mkdir(exist_ok=True)
    for axis, checksum in DIGESTS.items():
        name = f"tf_bind_8-{axis}-0.npy"
        with urllib.request.urlopen(f"{BASE}/{name}", timeout=60) as response:
            body = response.read()
        if hashlib.sha256(body).hexdigest() != checksum:
            raise ValueError(f"Unexpected checksum for {name}")
        (output / name).write_bytes(body)
        print(f"Verified {name} ({len(body):,} bytes)")


if __name__ == "__main__":
    main()
