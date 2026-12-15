"""Regenerate the projected features and measured labels used by the archive replay."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scaled" / "catalog-check"))
from confirm import load_new_panels
import replay


def main():
    features, measured, groups = replay.load_panel()
    frozen = {"groups": np.array(groups), "original_x": features, "original_y": measured}
    for idx, (x, y) in enumerate(load_new_panels()):
        frozen[f"panel_{idx}_x"] = x
        frozen[f"panel_{idx}_y"] = y
    np.savez_compressed(HERE / "archived_panels.npz", **frozen)


if __name__ == "__main__":
    main()
