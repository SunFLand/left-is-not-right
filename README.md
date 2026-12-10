# Left Is Not Right

Code for the paper *Left Is Not Right: Training Flips Decide the Side Cue, and Test-Time Flips Must Match It*.

A segmentation model that separates left from right structures learns one of two side cues, set by how flips are used in
training. Test-time flips must match the cue.

| training flip setting | learner | matching left-right flip TTA |
|---|---|---|
| **Keep**: mirror the scan, keep the class names (nnU-Net default) | *context learner*: reads the neighbouring anatomy | standard |
| **NoFlip**: no left-right mirror | *position learner*: reads side and orientation | label-swapping |
| **Swap**: mirror the scan and exchange the paired class names | *position learner* | label-swapping |

The **Mirror Probe** tells the two learners apart from a trained checkpoint, without labels, and selects the TTA.

## Contents

| file | purpose |
|---|---|
| `mirror_probe.py` | Mirror Probe for models trained in the nnU-Net v2 pipeline (CNN and UNETR++) |
| `side_metrics.py` | side-error rate, per-side Dice, detection Dice, side-corrected Dice upper bound |
| `nnunet_trainers/nnUNetTrainer_FlipSettings.py` | trainers for Keep, NoFlip and Swap, for nnU-Net and UNETR++ |
| `benchmarks/lr_pairs.json` | the 43 left/right pairs of the four benchmarks |
| `third_party/unetr_pp_any_patch_size.patch` | patch for the official UNETR++ code |
| `tests/` | unit tests |

Requirements: Python 3.10+, PyTorch 2.6+, `nnunetv2` 2.6, `nibabel`, `numpy`, `pandas`.

## Mirror Probe

```bash
python mirror_probe.py \
    --model /path/to/Dataset027_BTCV/nnUNetTrainer__nnUNetPlans__3d_fullres --fold 0 \
    --images /path/to/images \
    --out results/btcv_keep
```

Output: the mirror score of every left/right pair with a 95% bootstrap interval (`*_mirror_scores.csv`), the model's median
score, and the matching TTA. A score near 0 is a context learner, near 1 a position learner; 1/2 separates standard from
label-swapping TTA. The probe also reveals flips hidden in an augmentation pipeline.

Options
- `--labels /path/to/labels` scores no flip TTA, standard TTA and label-swapping TTA against ground truth.
- `--pairs benchmarks/lr_pairs.json:HaN-Seg` (or any JSON list of `[id_left, id_right]`) sets the pairs; by default they are
  matched by name.
- `--orient RAS` (or another code) sets the training orientation for models whose reader does not reorient scans.

## Training

Copy `nnunet_trainers/nnUNetTrainer_FlipSettings.py` into `nnunetv2/training/nnUNetTrainer/variants/`.

| setting | nnU-Net | UNETR++ |
|---|---|---|
| Keep | `nnUNetTrainer` | `nnUNetTrainerUNETRpp` |
| NoFlip | `nnUNetTrainer_NoFlip` | `nnUNetTrainerUNETRpp_NoFlip` |
| Swap | `nnUNetTrainer_Swap` | `nnUNetTrainerUNETRpp_Swap` |

For Swap, list the pairs in `dataset.json` as `"lr_pairs": [[id_left, id_right], ...]`; `benchmarks/lr_pairs.json` has
the lists used in the paper.

UNETR++ runs inside the same nnU-Net pipeline as the CNN. Set up its code once:

```bash
git clone https://github.com/Amshaker/unetr_plus_plus && cd unetr_plus_plus
git checkout dcba1c6 && git apply /path/to/left-is-not-right/third_party/unetr_pp_any_patch_size.patch
pip install monai timm
export PYTHONPATH=$PWD:$PYTHONPATH
```

## Metrics

```bash
python side_metrics.py --pred prediction.nii.gz --gt label.nii.gz --pairs 3,2 13,12
```

## Tests

```bash
python tests/test_swap_transform.py && python tests/test_side_metrics.py
```

## License

Apache License 2.0, see `LICENSE`.
