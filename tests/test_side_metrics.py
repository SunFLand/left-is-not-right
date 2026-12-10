"""Side-error metrics on a toy pair: a fully swapped prediction has rho = 1, per-side Dice 0, detection Dice 1, upper bound 1."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from side_metrics import add_metrics, side_counts


def test_metrics():
    gt = np.zeros((4, 4, 8), int); gt[..., :2] = 1; gt[..., 6:] = 2
    swapped = np.zeros_like(gt); swapped[..., :2] = 2; swapped[..., 6:] = 1
    half = gt.copy(); half[:2, :, :2] = 2                       # half of side 1 called 2
    m = add_metrics(pd.DataFrame([side_counts(gt, gt, 1, 2), side_counts(swapped, gt, 1, 2), side_counts(half, gt, 1, 2)]))
    assert np.allclose(m.side_error_rate, [0, 1, 0.25]) and np.allclose(m.detection_dice, [1, 1, 1])
    assert np.allclose(m.per_side_dice, [1, 0, (2 * 16 / 48 + 2 * 32 / 80) / 2]) and np.allclose(m.dice_upper_bound, [1, 1, 1])
    assert np.allclose(m.swap_gap, m.dice_upper_bound - m.per_side_dice)


if __name__ == "__main__":
    test_metrics(); print("ok")
