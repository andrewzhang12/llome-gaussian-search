"""Time both editors on identical short CPU training and sampling jobs."""
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from editor import Editor
from medium import MediumEditor


def main():
    torch.set_num_threads(3)
    rng = np.random.default_rng(21)
    x = np.zeros((256,32), dtype=int)
    for row in x:
        row[rng.choice(32,4,replace=False)] = rng.integers(1,32,4)
    y = rng.random(len(x))
    samples = {"small": [], "medium": []}
    constructors = [("small", Editor), ("medium", MediumEditor)]
    for trial in range(4):
        # Warm up both models once, then alternate their order to limit timing drift.
        for size,constructor in (constructors if trial%2 == 0 else reversed(constructors)):
            editor = constructor(41)
            start = time.monotonic()
            editor.fit(x,y,steps=12)
            middle = time.monotonic()
            for batch in range(3):
                _, likelihood = editor.propose(x,batch,.9)
                assert np.isfinite(likelihood).all()
            end = time.monotonic()
            if trial:
                samples[size].append(dict(fit_12_s=middle-start, sample_768_s=end-middle))
    measured = {size:{key:statistics.median(record[key] for record in values)
                      for key in values[0]} for size,values in samples.items()}
    record = dict(device="cpu", threads=3, repeats=3, medians=measured, trials=samples)
    (HERE / "cpu-timing.json").write_text(json.dumps(record, indent=2)+"\n")
    print(json.dumps(measured, indent=2))


if __name__ == "__main__":
    main()
