"""Replay the first widening-study round to verify model and saved candidates."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from editor import Editor
from medium import MediumEditor
from run import do_round
from feasibility.driver import fit_proxy, policy
from synthetic import EhrlichTask
from warmstart import RELEASED_TASK_SEED, warm_start


def main():
    torch.set_num_threads(3)
    task = EhrlichTask(seed=RELEASED_TASK_SEED, length=32, alphabet_size=32,
                       motif_count=4, motif_length=4, quantization=4)
    x, y = warm_start(task, RELEASED_TASK_SEED)
    checks = []
    for size, method, constructor in [("small", "baseline", Editor),
                                      ("medium", "fixed", MediumEditor)]:
        editor = constructor(501)
        fit = editor.fit(x, y, steps=96)
        query, _ = do_round(editor, method, x, y, 1, 501, fit_proxy, policy)
        with np.load(HERE / size / f"501-{method}" / "round-1.npz") as saved:
            np.testing.assert_array_equal(query, saved["x"])
            np.testing.assert_array_equal(task.score(query), saved["y"])
        checks.append(dict(size=size, policy=method, seed=501, round=1,
                           candidates_exact=len(query), scores_exact=len(query),
                           pairs=fit["pairs"], mean_loss=fit["mean_loss"]))
    (HERE / "replay.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
