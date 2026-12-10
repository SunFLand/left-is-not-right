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
    dj = {"labels": {"background": 0, "parotid_l": 5, "parotid_r": 6, "eye_al": 21, "eye_ar": 22, "canal_left_fdi103": "43",
                     "canal_right_fdi104": "44", "tooth_upper_left_fdi21": 19, "tooth_upper_right_fdi11": 11, "bowel": 9}}
    assert set(lr_pairs_from_dataset_json(dj)) == {(5, 6), (21, 22), (43, 44), (19, 11)}
    dj = {"labels": {"background": 0, "LEFT_KIDNEY": 1, "RIGHT_KIDNEY": 2, "LeftLung": 3, "RightLung": 4, "cleft_lip_left": 5,
                     "cleft_lip_right": 6, "Leftover": 7}}
    assert set(lr_pairs_from_dataset_json(dj)) == {(1, 2), (3, 4), (5, 6)}


if __name__ == "__main__":
    test_swap(); test_pairs(); print("ok")
