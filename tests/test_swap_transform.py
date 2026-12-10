"""The label-swapping mirror: mirrored along left-right, every paired id is exchanged; along another axis, ids stay."""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nnunet_trainers"))
from nnUNetTrainer_FlipSettings import MirrorTransformSwapLR, lr_pairs_from_dataset_json


def test_swap():
    torch.manual_seed(0)
    seg = torch.randint(0, 6, (1, 5, 6, 7))
    t = MirrorTransformSwapLR(allowed_axes=(0, 1, 2), swap_pairs=((1, 2), (4, 5)))
    out = t._apply_to_segmentation(seg.clone(), axes=[2])
    exp = torch.flip(seg, [3]); lut = torch.tensor([0, 2, 1, 3, 5, 4]); exp = lut[exp]
    assert torch.equal(out, exp)
    out = t._apply_to_segmentation(seg.clone(), axes=[0, 1])
    assert torch.equal(out, torch.flip(seg, [1, 2]))
    twice = t._apply_to_segmentation(t._apply_to_segmentation(seg.clone(), axes=[2]), axes=[2])
    assert torch.equal(twice, seg)


def test_pairs():
    dj = {"labels": {"background": 0, "kidney_left": 3, "kidney_right": 2, "liver": 1, "Left Sinus": 5, "Right Sinus": 6}}
    assert set(lr_pairs_from_dataset_json(dj)) == {(3, 2), (5, 6)}
    assert lr_pairs_from_dataset_json({"labels": {}, "lr_pairs": [[7, 8]]}) == ((7, 8),)


if __name__ == "__main__":
    test_swap(); test_pairs(); print("ok")
