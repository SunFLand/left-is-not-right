"""Side-error metrics for a left/right pair (ell, r).

From the 2 x 2 side-confusion counts of a predicted and a ground-truth label map
    gA, gB = |Y_ell|, |Y_r|          pA, pB = |Yhat_ell|, |Yhat_r|
    AA, BB = voxels on the correct side          AB, BA = voxels on the wrong side (n_{r ell}, n_{ell r})
the functions below give
    per_side_dice    mean of the two per-class Dice scores
    detection_dice   Dice of the union of both sides (side-blind)
    side_error_rate  rho = (AB + BA) / (AA + BB + AB + BA): wrong-side share of the detected pair voxels
    dice_upper_bound per-side Dice after moving only the swapped voxels to their true side (detection unchanged)
    swap_gap         dice_upper_bound - per_side_dice: the Dice lost to side swaps alone

Command line:  python side_metrics.py --pred pred.nii.gz --gt gt.nii.gz --pairs 3,2 13,12
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def side_counts(pred: np.ndarray, gt: np.ndarray, a: int, b: int, ga: int | None = None, gb: int | None = None) -> dict:
    """counts for the pair (a, b) of the prediction against the pair (ga, gb) of the ground truth"""
    ga, gb = (a if ga is None else ga), (b if gb is None else gb)
    pa, pb, A, B = pred == a, pred == b, gt == ga, gt == gb
    return dict(gA=int(A.sum()), gB=int(B.sum()), pA=int(pa.sum()), pB=int(pb.sum()), AA=int((pa & A).sum()),
                BB=int((pb & B).sum()), AB=int((pa & B).sum()), BA=int((pb & A).sum()))


def add_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """adds the metric columns to a table of counts (one row per scan and pair)"""
    def ratio(n, d):
        return np.where(d > 0, n / np.where(d > 0, d, 1), np.nan)
    df = df.copy()
    dA, dB = ratio(2 * df.AA, df.pA + df.gA), ratio(2 * df.BB, df.pB + df.gB)
    df["per_side_dice"] = np.nanmean(np.vstack([dA, dB]), axis=0) if len(df) else []
    det = df.AA + df.BB + df.AB + df.BA
    df["detection_dice"] = ratio(2 * det, df.pA + df.pB + df.gA + df.gB)
    df["side_error_rate"] = np.where(det > 0, (df.AB + df.BA) / np.where(det > 0, det, 1), 0.0)
    uA = ratio(2 * (df.AA + df.BA), df.gA + df.pA + df.BA - df.AB)
    uB = ratio(2 * (df.BB + df.AB), df.gB + df.pB + df.AB - df.BA)
    df["dice_upper_bound"] = np.nanmean(np.vstack([uA, uB]), axis=0) if len(df) else []
    df["swap_gap"] = df.dice_upper_bound - df.per_side_dice
    return df


if __name__ == "__main__":
    import argparse
    import nibabel as nib
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True); ap.add_argument("--gt", required=True)
    ap.add_argument("--pairs", nargs="+", required=True, help="pairs as id_left,id_right")
    a = ap.parse_args()
    pr, gt = np.asarray(nib.load(a.pred).dataobj), np.asarray(nib.load(a.gt).dataobj)
    assert pr.shape == gt.shape, (pr.shape, gt.shape)
    rows = [dict(pair=s, **side_counts(pr, gt, *map(int, s.split(",")))) for s in a.pairs]
    print(add_metrics(pd.DataFrame(rows)).round(4).to_string(index=False))
