"""Mirror Probe: does a trained segmentation model read left and right from position or from context?

    d   = z_left - z_right          side-logit difference on the scan x
    d~  = the same on the mirrored scan, flipped back
    beta = sum(d * d~) / sum(d^2)   over the voxels labelled left or right, pooled over scans
    mirror score x_hat = (1 - beta) / 2     (0: context learner, 1: position learner)

Standard left-right flip TTA matches x_hat <= 1/2, label-swapping TTA matches x_hat > 1/2.

    python mirror_probe.py --model /path/to/trainer_folder --fold 0 --images /path/to/images --out results/my_model
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch

from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

LR_DIM = 3  # (C, z, y, x): x is left-right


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


def find_pairs(labels: dict, explicit=None):
    """[(name, id_left, id_right)], from a list of id pairs or matched by name"""
    ids = {re.sub(r"_fdi\d+$", "", k): int(v) for k, v in labels.items() if not isinstance(v, (list, tuple))}
    names = {v: k for k, v in ids.items()}
    if explicit is None:
        found = [(left_member(k), v) for k, v in ids.items()]
        return [(m[0], v, ids[m[1]]) for m, v in found if m and m[1] in ids]
    out = []
    for a, b in explicit:
        a, b = int(a), int(b)
        if left_member(names[a]) is None and left_member(names[b]) is not None:
            a, b = b, a
        m = left_member(names[a])
        out.append((m[0] if m else names[a], a, b))
    return out


def read_pairs(arg: str):
    """pairs from FILE.json or FILE.json:KEY (a list of pairs, or an entry with "lr_pairs")"""
    path, _, key = (arg, "", "") if Path(arg).exists() else arg.rpartition(":")
    d = json.loads(Path(path).read_text())
    d = d[key] if key else d
    assert not isinstance(d, dict) or "lr_pairs" in d, f"{arg}: add :KEY, one of {list(d)}"
    return d["lr_pairs"] if isinstance(d, dict) else d


def safe_load(path):
    """torch.load with weights_only=True"""
    try:
        import numpy._core.multiarray as mm
    except ImportError:
        import numpy.core.multiarray as mm
    allowed = [np.dtype, np.ndarray]
    for mod in ("numpy.core.multiarray", "numpy._core.multiarray"):
        allowed += [(mm.scalar, f"{mod}.scalar"), (mm._reconstruct, f"{mod}._reconstruct")]
    allowed += [type(np.dtype(t)) for t in ("float64", "float32", "float16", "int64", "int32", "int16", "uint8", "bool")]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", weights_only=True)


def load_model(model_dir: Path, fold: str, device: str):
    dataset_json = json.loads((model_dir / "dataset.json").read_text())
    plans = json.loads((model_dir / "plans.json").read_text())
    ck = safe_load(str(model_dir / f"fold_{fold}" / "checkpoint_final.pth"))
    pm = PlansManager(plans)
    cm = pm.get_configuration(ck["init_args"]["configuration"])
    assert list(pm.transpose_forward) == [0, 1, 2], pm.transpose_forward
    lm = pm.get_label_manager(dataset_json)
    assert not lm.has_regions
    n_in = determine_num_input_channels(pm, cm, dataset_json)
    if "UNETRpp" in ck["trainer_name"]:
        from unetr_pp.network_architecture.synapse.unetr_pp_synapse import UNETR_PP
        net = UNETR_PP(in_channels=n_in, out_channels=lm.num_segmentation_heads, img_size=tuple(cm.patch_size), feature_size=16,
                       num_heads=4, depths=[3, 3, 3, 3], dims=[32, 64, 128, 256], do_ds=False)
    else:
        assert cm.network_arch_class_name.startswith("dynamic_network_architectures.architectures."), cm.network_arch_class_name
        for k in cm.network_arch_init_kwargs_req_import:
            v = cm.network_arch_init_kwargs[k]
            assert v is None or str(v).startswith("torch.nn."), (k, v)
        net = nnUNetTrainer.build_network_architecture(cm.network_arch_class_name, cm.network_arch_init_kwargs,
                                                       cm.network_arch_init_kwargs_req_import, n_in,
                                                       lm.num_segmentation_heads, enable_deep_supervision=False)
    net.load_state_dict(ck["network_weights"])
    p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
                        perform_everything_on_device=device.startswith("cuda"), device=torch.device(device),
                        verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    p.manual_initialization(net, pm, cm, [ck["network_weights"]], dataset_json, ck["trainer_name"],
                            ck.get("inference_allowed_mirroring_axes"))
    info = dict(trainer=ck["trainer_name"], inference_mirror_axes=ck.get("inference_allowed_mirroring_axes"),
                configuration=ck["init_args"]["configuration"], patch_size=list(cm.patch_size),
                spacing=[round(float(s), 3) for s in cm.spacing], reader=plans.get("image_reader_writer"))
    return p, info


def load_oriented(path, code, dtype):
    """(z, y, x) array of a NIfTI file in the given orientation (e.g. RAS), and its spacing"""
    im = nib.load(path)
    assert len(im.shape) == 3, im.shape
    tr = nib.orientations.ornt_transform(nib.orientations.io_orientation(im.affine), nib.orientations.axcodes2ornt(tuple(code)))
    arr = nib.orientations.apply_orientation(np.asanyarray(im.dataobj), tr)
    zooms, new = im.header.get_zooms()[:3], [0.0, 0.0, 0.0]
    for i, (j, _) in enumerate(tr):
        new[int(j)] = float(zooms[i])
    return np.ascontiguousarray(arr.transpose(2, 1, 0)).astype(dtype), new[::-1]


def list_cases(images: Path, labels, file_ending: str):
    """{case: ([channel files], label file or None)}"""
    cases = {}
    for f in sorted(images.glob(f"*_[0-9][0-9][0-9][0-9]{file_ending}")):
        cases.setdefault(f.name[:-len(file_ending) - 5], []).append(str(f))
    out = {}
    for c, fs in cases.items():
        lab = None if labels is None else labels / f"{c}{file_ending}"
        assert lab is None or lab.exists(), f"no label file for {c}"
        out[c] = (fs, None if lab is None else str(lab))
    return out


def argmax(a, b=None, perm=None, chunk=16):
    """argmax over channels of a (+ b, channels of b permuted by perm)"""
    out = torch.empty(a.shape[1:], dtype=torch.int16)
    for z0 in range(0, a.shape[1], chunk):
        t = a[:, z0:z0 + chunk].float()
        if b is not None:
            u = b[:, z0:z0 + chunk]
            t = t + (u if perm is None else u[perm]).float()
        out[z0:z0 + chunk] = t.argmax(0).to(torch.int16)
    return out


def side_counts(pred, gt, a, b, ga, gb):
    pa, pb, A, B = pred == a, pred == b, gt == ga, gt == gb
    return dict(gA=int(A.sum()), gB=int(B.sum()), pA=int(pa.sum()), pB=int(pb.sum()), AA=int((pa & A).sum()),
                BB=int((pb & B).sum()), AB=int((pa & B).sum()), BA=int((pb & A).sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="trained model folder with dataset.json, plans.json and fold_<fold>/checkpoint_final.pth")
    ap.add_argument("--fold", default="0", help="fold folder to load: 0-4, or all for fold_all")
    ap.add_argument("--images", required=True, help="folder with nnU-Net image files (case_0000.nii.gz, ...)")
    ap.add_argument("--labels", default=None, help="folder with ground-truth label maps (case.nii.gz): also scores both flip TTAs")
    ap.add_argument("--pairs", default=None, help="FILE.json or FILE.json:KEY with [id_left, id_right] pairs of the model's label map "
                    "(default: matched by name), e.g. benchmarks/lr_pairs.json:HaN-Seg")
    ap.add_argument("--gt-pairs", default=None, help="JSON {pair name: [id_left, id_right]} of the label files (default: the model's ids)")
    ap.add_argument("--orient", default="auto", help="auto (the model's reader), or the training orientation, e.g. RAS or LPS")
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--min-scans", type=int, default=5, help="scans in which a pair must be found to be scored (at most the number of scans)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    model_dir = Path(a.model)
    p, info = load_model(model_dir, a.fold, a.device)
    if a.orient == "auto":
        assert info["reader"] == "NibabelIOWithReorient", f"reader {info['reader']}: pass --orient, e.g. RAS or LPS"
    else:
        a.orient = a.orient.upper()
        assert re.fullmatch("[RL][AP][SI]", a.orient), f"--orient {a.orient}: use a code such as RAS or LPS"
    labels = p.dataset_json["labels"]
    pairs = find_pairs(labels, None if a.pairs is None else read_pairs(a.pairs))
    assert pairs, "no left/right pairs found: pass --pairs"
    perm = torch.arange(p.label_manager.num_segmentation_heads)
    for _, l, r in pairs:
        perm[l], perm[r] = r, l
    gt_pairs = {n: (l, r) for n, l, r in pairs} if a.gt_pairs is None else {k: tuple(v) for k, v in json.loads(Path(a.gt_pairs).read_text()).items()}
    cases = list_cases(Path(a.images), None if a.labels is None else Path(a.labels), p.dataset_json["file_ending"])
    assert cases, f"no image files *_0000{p.dataset_json['file_ending']} in {a.images}"
    print(f"model: {json.dumps(info)}\npairs: {len(pairs)} | scans: {len(cases)}", flush=True)
    pre = p.configuration_manager.preprocessor_class(verbose=False)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)

    prow, crow = [], []
    for i, (case, (imgs, seg)) in enumerate(cases.items()):
        if a.orient == "auto":
            data, gt, _ = pre.run_case(imgs, seg, p.plans_manager, p.configuration_manager, p.dataset_json)
        else:
            arrs = [load_oriented(f, a.orient, np.float32) for f in imgs]
            sg = None if seg is None else load_oriented(seg, a.orient, np.int16)[0][None]
            data, gt, _ = pre.run_case_npy(np.stack([x[0] for x in arrs]), sg, {"spacing": arrs[0][1]}, p.plans_manager,
                                           p.configuration_manager, p.dataset_json)
        data = np.asarray(data, dtype=np.float32)
        gt = None if seg is None else torch.from_numpy(np.asarray(gt)[0].astype(np.int16))
        lx = p.predict_logits_from_preprocessed_data(torch.from_numpy(data)).cpu()
        lf = torch.flip(p.predict_logits_from_preprocessed_data(torch.from_numpy(data[..., ::-1].copy())).cpu(), dims=[LR_DIM])
        none, standard, swapping = argmax(lx), argmax(lx, lf), argmax(lx, lf, perm=perm)
        for name, l, r in pairs:
            if gt is not None and name in gt_pairs:
                gl, gr = gt_pairs[name]
                if int(((gt == gl) | (gt == gr)).sum()) > 0:
                    for tta, pred in (("none", none), ("standard", standard), ("label-swapping", swapping)):
                        crow.append(dict(case=case, pair=name, tta=tta, **side_counts(pred, gt, l, r, gl, gr)))
            m = (none == l) | (none == r)
            n = int(m.sum())
            if n == 0:
                continue
            d = lx[l][m].double() - lx[r][m].double()
            dt = lf[l][m].double() - lf[r][m].double()
            prow.append(dict(case=case, pair=name, n=n, Sdd=float((d * d).sum()), Sddt=float((d * dt).sum())))
        del lx, lf
        print(f"{i + 1}/{len(cases)} {case}", flush=True)

    P = pd.DataFrame(prow, columns=["case", "pair", "n", "Sdd", "Sddt"]); P.to_csv(f"{out}_probe_per_scan.csv", index=False)
    rng = np.random.default_rng(0); rows = []
    for pair, g in P.groupby("pair"):
        if len(g) < min(a.min_scans, len(cases)):
            continue
        sdd, sddt = g.Sdd.to_numpy(), g.Sddt.to_numpy()
        idx = rng.integers(0, len(g), (2000, len(g)))
        bs = (1 - sddt[idx].sum(1) / sdd[idx].sum(1)) / 2
        rows.append(dict(pair=pair, scans=len(g), mirror_score=(1 - sddt.sum() / sdd.sum()) / 2, ci_low=np.quantile(bs, .025), ci_high=np.quantile(bs, .975)))
    S = pd.DataFrame(rows, columns=["pair", "scans", "mirror_score", "ci_low", "ci_high"]).sort_values("mirror_score")
    S.to_csv(f"{out}_mirror_scores.csv", index=False)
    if len(S):
        print("\n" + S.round(3).to_string(index=False))
        med = S.mirror_score.median()
        print(f"\nmedian mirror score over {len(S)} pairs: {med:.3f} -> {'position' if med > 0.5 else 'context'} learner; "
              f"matching left-right flip TTA: {'label-swapping' if med > 0.5 else 'standard'}")
    else:
        print("\nno left/right pair was found in enough scans")
    if crow:
        from side_metrics import add_metrics
        C = add_metrics(pd.DataFrame(crow)); C.to_csv(f"{out}_tta_per_scan.csv", index=False)
        t = C.groupby("tta")[["side_error_rate", "per_side_dice", "detection_dice"]].mean().loc[["none", "standard", "label-swapping"]]
        print("\nagainst ground truth, mean over (scan, pair) instances:\n" + t.round(3).to_string())


if __name__ == "__main__":
    main()
