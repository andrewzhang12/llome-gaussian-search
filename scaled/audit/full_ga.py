"""Run the released genetic search at 30K particle proposals on the effective f2 instance."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from scaled.warmstart import RELEASED_TASK_SEED, warm_start
from synthetic import EhrlichTask

def main():
    torch.set_num_threads(1)
    seed = RELEASED_TASK_SEED
    task = EhrlichTask(seed=seed, length=32, alphabet_size=32, motif_count=4, motif_length=4, quantization=4)
    x, y = warm_start(task, seed, 30000)
    rows = []
    for stop in range(1000, len(x)+1, 1000):
        batch = y[stop-1000:stop]
        rows.append(dict(proposals=stop, best=float(y[:stop].max()),
                         distinct=len(set(map(bytes,x[:stop].astype(np.uint8)))),
                         batch_feasibility=float(np.isfinite(batch).mean())))
    with (HERE/"ga_30000.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps([rows[i] for i in (9,19,29)]))
if __name__ == "__main__":
    main()
