"""Trainers for the flip settings, in the nnU-Net v2 pipeline.

    Keep     mirror every axis, class ids unchanged       nnUNetTrainer (nnU-Net default)   nnUNetTrainerUNETRpp
    NoFlip   no left-right mirror                         nnUNetTrainer_NoFlip              nnUNetTrainerUNETRpp_NoFlip
    Swap     left-right mirror exchanges paired ids       nnUNetTrainer_Swap                nnUNetTrainerUNETRpp_Swap

Copy this file into nnunetv2/training/nnUNetTrainer/variants/ and train with -tr <trainer>.
Pairs for Swap: "lr_pairs": [[id_left, id_right], ...] in dataset.json (benchmarks/lr_pairs.json), or matched by name.
"""
from __future__ import annotations

import re

from batchgeneratorsv2.transforms.spatial.mirroring import MirrorTransform
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

LR_AXIS = 2  # left-right in the preprocessed (C, z, y, x) array


_LEFT = re.compile(r"(?<![A-Za-z])left(?![a-z])|Left(?![a-z])|(?<![A-Za-z])LEFT(?![A-Za-z])")
_RIGHT = {"left": "right", "Left": "Right", "LEFT": "RIGHT"}


def left_member(name: str):
    """(pair name, name of the right member) if `name` is a left member, else None"""
    n = re.sub(r"_fdi\d+$", "", name)
    m = _LEFT.search(n)
    if m:
        return (n[:m.start()].rstrip(" _") + "_" + n[m.end():].lstrip(" _")).strip("_"), n[:m.start()] + _RIGHT[m.group()] + n[m.end():]
    m = re.search(r"_([ap]?)l$", n)
    if m:
        return (n[:m.start()] + "_" + m.group(1)).rstrip("_"), n[:m.start()] + "_" + m.group(1) + "r"
    return None


def lr_pairs_from_dataset_json(dataset_json: dict):
    if "lr_pairs" in dataset_json:
        return tuple((int(a), int(b)) for a, b in dataset_json["lr_pairs"])
    ids = {re.sub(r"_fdi\d+$", "", k): int(v) for k, v in dataset_json["labels"].items() if not isinstance(v, (list, tuple))}
    found = [(left_member(k), v) for k, v in ids.items()]
    pairs = [(v, ids[m[1]]) for m, v in found if m and m[1] in ids]
    if not pairs:
        raise RuntimeError('no left/right pairs found: add "lr_pairs": [[id_left, id_right], ...] to dataset.json')
    return tuple(pairs)


class MirrorTransformSwapLR(MirrorTransform):
    """MirrorTransform that exchanges the paired class ids when the left-right axis is mirrored"""

    def __init__(self, allowed_axes, swap_pairs, lr_axis: int = LR_AXIS):
        super().__init__(allowed_axes=allowed_axes)
        self.swap_pairs, self.lr_axis = tuple(swap_pairs), lr_axis

    def _apply_to_segmentation(self, segmentation, **params):
        seg = super()._apply_to_segmentation(segmentation, **params)
        if self.lr_axis in params["axes"]:
            masks = [(seg == a, seg == b, a, b) for a, b in self.swap_pairs]
            for ma, mb, a, b in masks:
                seg[ma] = b
                seg[mb] = a
        return seg


class nnUNetTrainer_Swap(nnUNetTrainer):
    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes = \
            super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        assert list(self.plans_manager.transpose_forward) == [0, 1, 2], self.plans_manager.transpose_forward
        self.inference_allowed_mirroring_axes = tuple(a for a in mirror_axes if a != LR_AXIS)
        return rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes

    def get_training_transforms(self, *args, **kwargs):
        compose = super().get_training_transforms(*args, **kwargs)
        pairs = lr_pairs_from_dataset_json(self.dataset_json)
        new, n = [], 0
        for t in compose.transforms:
            if isinstance(t, MirrorTransform) and not isinstance(t, MirrorTransformSwapLR):
                new.append(MirrorTransformSwapLR(allowed_axes=t.allowed_axes, swap_pairs=pairs)); n += 1
            else:
                new.append(t)
        if n != 1:
            raise RuntimeError(f"expected exactly one MirrorTransform in the training pipeline, found {n}")
        self.print_to_log_file(f"[Swap] label ids exchanged under the left-right mirror for {len(pairs)} pairs: {pairs}")
        return ComposeTransforms(new)


class nnUNetTrainer_NoFlip(nnUNetTrainer):
    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes = \
            super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        assert list(self.plans_manager.transpose_forward) == [0, 1, 2], self.plans_manager.transpose_forward
        mirror_axes = tuple(a for a in mirror_axes if a != LR_AXIS)
        self.inference_allowed_mirroring_axes = mirror_axes
        self.print_to_log_file(f"[NoFlip] mirror axes: {mirror_axes}")
        return rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes


class nnUNetTrainerUNETRpp(nnUNetTrainer):
    """UNETR++ (Shaker et al., IEEE TMI 2024) in the nnU-Net v2 pipeline; needs the official code with
    third_party/unetr_pp_any_patch_size.patch on the Python path."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, device=None):
        import torch
        super().__init__(plans, configuration, fold, dataset_json, torch.device("cuda") if device is None else device)
        self.enable_deep_supervision = False

    def build_network_architecture(self, architecture_class_name, arch_init_kwargs, arch_init_kwargs_req_import,
                                   num_input_channels, num_output_channels, enable_deep_supervision=True):
        from unetr_pp.network_architecture.synapse.unetr_pp_synapse import UNETR_PP
        patch_size = tuple(self.configuration_manager.patch_size)
        emb = (2, 4, 4)
        if not all(patch_size[i] % emb[i] == 0 and (patch_size[i] // emb[i]) % 8 == 0 for i in range(3)):
            raise RuntimeError(f"patch size {patch_size}: must be divisible by (2, 4, 4) with a token grid divisible by 8")
        return UNETR_PP(in_channels=num_input_channels, out_channels=num_output_channels, img_size=patch_size, feature_size=16,
                        num_heads=4, depths=[3, 3, 3, 3], dims=[32, 64, 128, 256], do_ds=False)

    def set_deep_supervision_enabled(self, enabled: bool):
        self.enable_deep_supervision = False


class nnUNetTrainerUNETRpp_NoFlip(nnUNetTrainer_NoFlip, nnUNetTrainerUNETRpp):
    pass


class nnUNetTrainerUNETRpp_Swap(nnUNetTrainer_Swap, nnUNetTrainerUNETRpp):
    pass
