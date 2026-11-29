#!/usr/bin/env python3
"""E5c: ISLES'24 follow-up MRI, frozen models only (PROTOCOL.md, amendment 2026-11-29).

  --prepare   copy the follow-up DWI (channel 0), ADC (channel 1) and the provided mask
              (thresholded at 0.5) into nnunet/work/isles24; also writes the CF-A and CF-B
              inputs with the E2 definitions (strokebench.counterfactual.edit)
  --predict   5-fold ensembles of every backbone on the unedited inputs; fold-0 models on
              none / cf_a / cf_b (nnU-Net default inference: step 0.5, Gaussian, mirroring)
  --score     Dice, lesion F1, volume error; backbone comparison against nnU-Net (+/-0.02,
              Holm); CF-A / CF-B retained fractions; analysis L on the ISLES'24 references;
              Spearman correlation of predicted and reference volume with admission NIHSS
              and 3-month mRS

DWI, ADC and mask are released on one grid (checked in --prepare), so nothing is resampled
before nnU-Net, which resamples to its 2 mm working spacing and back as for ISLES 2022.

    python -m strokebench.external --prepare
    python -m strokebench.external --predict --models nnunet resenc_m ...
    python -m strokebench.external --score
"""
import argparse
import csv
import json
from multiprocessing import Pool

import numpy as np
from scipy.stats import spearmanr

from strokebench import config, metrics, paths, stats
from strokebench import counterfactual as CF
from strokebench import label_adc

SOURCE = paths.ROOT / "isles24"
WORK = paths.NNUNET / "work" / "isles24"
CONDITIONS = ["none", "cf_a", "cf_b"]
CLINICAL = ["nihss_admission", "mrs_3month"]


def subjects() -> list:
    return [r for r in csv.DictReader(open(SOURCE / "followup_index.csv"))
            if all(r[f"md5_{k}"] != "missing" for k in ("dwi", "adc", "lesion-msk"))]


def _prepare_one(sub: str) -> dict:
    import SimpleITK as sitk
    d = SOURCE / "followup" / sub
    dimg, aimg = sitk.ReadImage(str(d / "dwi.nii.gz")), sitk.ReadImage(str(d / "adc.nii.gz"))
    mimg = sitk.ReadImage(str(d / "lesion-msk.nii.gz"))
    for other in (aimg, mimg):
        assert other.GetSize() == dimg.GetSize(), sub
        assert np.allclose(other.GetSpacing(), dimg.GetSpacing(), atol=1e-4), sub
        assert np.allclose(other.GetOrigin(), dimg.GetOrigin(), atol=1e-3), sub
        assert np.allclose(other.GetDirection(), dimg.GetDirection(), atol=1e-4), sub
    dwi, adc = sitk.GetArrayFromImage(dimg), sitk.GetArrayFromImage(aimg)
    ref = sitk.GetArrayFromImage(mimg) > 0.5
    lab = sitk.GetImageFromArray(ref.astype(np.uint8))
    lab.CopyInformation(dimg)
    sitk.WriteImage(lab, str(WORK / "labels" / f"{sub}.nii.gz"))
    for cond in CONDITIONS:
        dd, aa = CF.edit(dwi, adc, ref, "none" if cond == "none" or not ref.any() else cond)
        for arr, ch in ((dd, 0), (aa, 1)):
            out = sitk.GetImageFromArray(arr)
            out.CopyInformation(dimg)
            sitk.WriteImage(out, str(WORK / "inputs" / cond / f"{sub}_{ch:04d}.nii.gz"))
    return {"subject": sub, "ref_voxels": int(ref.sum()), "spacing": list(dimg.GetSpacing())}


def prepare() -> None:
    (WORK / "labels").mkdir(parents=True, exist_ok=True)
    for cond in CONDITIONS:
        (WORK / "inputs" / cond).mkdir(parents=True, exist_ok=True)
    subs = [r["subject"] for r in subjects()]
    with Pool(12) as pool:
        info = pool.map(_prepare_one, subs)
    json.dump(info, open(WORK / "prepared.json", "w"), indent=1)
    print(f"prepared {len(info)} subjects ({sum(i['ref_voxels'] == 0 for i in info)} with an empty reference) in {WORK}")


def _predict(model: str, folds: tuple, cond: str, out_dir) -> None:
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from strokebench.evaluate import result_folder
    subs = sorted(i["subject"] for i in json.load(open(WORK / "prepared.json")))
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [s for s in subs if not (out_dir / f"{s}.nii.gz").exists()]
    if not todo:
        return
    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True, perform_everything_on_device=True,
                                device=torch.device("cuda"), verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(str(result_folder(model, "dwi_adc", paths.NNUNET_RESULTS)),
                                                   use_folds=folds, checkpoint_name="checkpoint_final.pth")
    inputs = [[str(WORK / "inputs" / cond / f"{s}_{ch:04d}.nii.gz") for ch in (0, 1)] for s in todo]
    predictor.predict_from_files(inputs, [str(out_dir / s) for s in todo], save_probabilities=False, overwrite=False,
                                 num_processes_preprocessing=3, num_processes_segmentation_export=3)
    print(f"{model} folds {folds} {cond}: {len(todo)} subjects predicted", flush=True)


def predict(models: list) -> None:
    paths.set_nnunet_env()
    for model in models:
        _predict(model, (0, 1, 2, 3, 4), "none", WORK / "predictions" / model / "ensemble")
    for model in models:
        for cond in CONDITIONS:
            _predict(model, (0,), cond, WORK / "predictions" / model / f"fold0_{cond}")


def _score_one(sub: str) -> dict:
    import SimpleITK as sitk
    rd = lambda p: sitk.GetArrayFromImage(sitk.ReadImage(str(p)))
    img = sitk.ReadImage(str(WORK / "labels" / f"{sub}.nii.gz"))
    ref = sitk.GetArrayFromImage(img) > 0
    spacing = list(img.GetSpacing())[::-1]                       # array order (z, y, x)
    voxel_ml = float(np.prod(spacing)) / 1000.0
    dwi, adc = rd(WORK / "inputs" / "none" / f"{sub}_0000.nii.gz"), rd(WORK / "inputs" / "none" / f"{sub}_0001.nii.gz")
    out = {"subject": sub, "ref_ml": metrics.volume_ml(ref, voxel_ml), "models": {}}
    ens = {}
    for model in config.MODELS:
        root = WORK / "predictions" / model
        if not (root / "ensemble" / f"{sub}.nii.gz").exists():
            continue
        pred = rd(root / "ensemble" / f"{sub}.nii.gz") > 0
        ens[model] = pred
        m = {"dice": metrics.dice(ref, pred), "lesion_f1": metrics.lesion_f1(ref, pred),
             "abs_volume_diff_ml": metrics.absolute_volume_difference_ml(ref, pred, voxel_ml),
             "pred_ml": metrics.volume_ml(pred, voxel_ml)}
        cf = {c: root / f"fold0_{c}" / f"{sub}.nii.gz" for c in CONDITIONS}
        if all(p.exists() for p in cf.values()) and ref.any():
            p = {c: rd(f) > 0 for c, f in cf.items()}
            inside0 = int((p["none"] & ref).sum())
            for c in ("cf_a", "cf_b"):
                m[f"retained_{c}"] = float((p[c] & ref).sum() / inside0) if inside0 else float("nan")
        out["models"][model] = m
    if ref.any() and ens:
        s = label_adc.case_stats(dwi, adc, ref, ens)["by_setting"][label_adc.PRIMARY]
        out["label_adc"] = {k: v["normal_share"] for k, v in s.items()}
    return out


def _boot_mean(v: np.ndarray, seed: int = stats.SEED) -> list:
    rng = np.random.default_rng(seed)
    means = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(stats.N_BOOTSTRAP)]
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def _spearman_diff(a: np.ndarray, b: np.ndarray, y: np.ndarray, n_boot: int = 2000, seed: int = stats.SEED) -> dict:
    rng = np.random.default_rng(seed)
    ra, rb = spearmanr(a, y)[0], spearmanr(b, y)[0]
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        boots.append(spearmanr(a[i], y[i])[0] - spearmanr(b[i], y[i])[0])
    return {"rho_predicted": float(ra), "rho_reference": float(rb), "n": int(len(y)), "difference": float(ra - rb),
            "difference_ci95": [float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))]}


def score() -> None:
    subs = sorted(i["subject"] for i in json.load(open(WORK / "prepared.json")))
    with Pool(12) as pool:
        res = pool.map(_score_one, subs)
    clinical = {r["subject"]: r for r in subjects()}
    pos = [r for r in res if r["ref_ml"] > 0]
    models = [m for m in config.MODELS if all(m in r["models"] for r in res)]
    rows = []
    for r in res:
        for m, v in r["models"].items():
            rows.append({"subject": r["subject"], "model": m, "ref_ml": r["ref_ml"], **v,
                         **{c: clinical[r["subject"]][c] for c in CLINICAL}})
    out_csv = paths.REVISION / "results" / "per_case" / "isles24_followup.csv"
    with open(out_csv, "w", newline="") as f:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("subject", "model"), k))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    summary = {"n_subjects": len(res), "n_lesion_positive": len(pos), "models": {}}
    dice = {m: {r["subject"]: r["models"][m]["dice"] for r in pos} for m in models}
    for m in models:
        v = np.array(list(dice[m].values()))
        s = {"dice_mean": float(v.mean()), "dice_ci95": _boot_mean(v), "dice_median": float(np.median(v)),
             "lesion_f1_mean": float(np.mean([r["models"][m]["lesion_f1"] for r in pos])),
             "abs_volume_diff_ml_mean": float(np.mean([r["models"][m]["abs_volume_diff_ml"] for r in pos])),
             "missed_entirely": int(sum(r["models"][m]["pred_ml"] == 0 for r in pos)),
             "empty_reference_correctly_empty": int(sum(r["models"][m]["pred_ml"] == 0 for r in res if r["ref_ml"] == 0))}
        for c in ("cf_a", "cf_b"):
            vals = np.array([r["models"][m].get(f"retained_{c}", np.nan) for r in pos], dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals):
                rng = np.random.default_rng(stats.SEED)
                boots = [np.median(vals[rng.integers(0, len(vals), len(vals))]) for _ in range(2000)]
                s[f"retained_{c}"] = {"n": int(len(vals)), "median": float(np.median(vals)),
                                      "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
        summary["models"][m] = s
    if "nnunet" in models:
        others = {m: dice[m] for m in models if m != "nnunet"}
        summary["vs_nnunet"] = stats.compare_to_reference(dice["nnunet"], others, {s: 0 for s in dice["nnunet"]})
    la = [r["label_adc"] for r in pos if "label_adc" in r]
    if la:
        ref_share = np.array([x["reference"] for x in la], dtype=float)
        summary["label_adc"] = {"reference_normal_share_mean": float(np.nanmean(ref_share)), "models": {}}
        for m in models:
            pairs = [(x[m], x["reference"]) for x in la if m in x and np.isfinite(x[m]) and np.isfinite(x["reference"])]
            b = stats.paired_bootstrap(np.array([a - c for a, c in pairs]))
            summary["label_adc"]["models"][m] = {k: v for k, v in b.items() if not k.startswith("_")}
    clin = {}
    for c in CLINICAL:
        sel = [r for r in res if clinical[r["subject"]][c] not in ("", "None", "nan") and "nnunet" in r["models"]]
        if len(sel) > 10:
            y = np.array([float(clinical[r["subject"]][c]) for r in sel])
            a = np.array([r["models"]["nnunet"]["pred_ml"] for r in sel])
            b = np.array([r["ref_ml"] for r in sel])
            clin[c] = _spearman_diff(a, b, y)
    summary["clinical_nnunet_ensemble"] = clin
    path = paths.REVISION / "results" / "isles24_followup.json"
    json.dump(summary, open(path, "w"), indent=1)

    print(f"ISLES'24 follow-up: {len(res)} subjects, {len(pos)} lesion-positive")
    for m, s in summary["models"].items():
        extra = "".join(f"  {c.upper()} retained {s[f'retained_{c}']['median']:.2f}" for c in ("cf_a", "cf_b") if f"retained_{c}" in s)
        print(f"  {m:15s} Dice {s['dice_mean']:.3f} [{s['dice_ci95'][0]:.3f}, {s['dice_ci95'][1]:.3f}]  F1 {s['lesion_f1_mean']:.3f}"
              f"  AVD {s['abs_volume_diff_ml_mean']:.1f} mL  missed {s['missed_entirely']}{extra}")
    for m, v in summary.get("vs_nnunet", {}).items():
        print(f"  vs nnunet {m:15s} {v['mean_diff']:+.4f} [{v['ci95_low']:+.4f}, {v['ci95_high']:+.4f}]  equivalent={v['equivalent_within_margin']}  p_holm={v['wilcoxon_p_holm']:.3g}")
    if la:
        print(f"  reference normal-ADC share (ADC >= 620): {summary['label_adc']['reference_normal_share_mean']:.3f}")
    for c, v in clin.items():
        print(f"  {c}: rho predicted {v['rho_predicted']:.2f}, reference {v['rho_reference']:.2f}, difference {v['difference']:+.2f} "
              f"[{v['difference_ci95'][0]:+.2f}, {v['difference_ci95'][1]:+.2f}] (n={v['n']})")
    print(f"wrote {out_csv} and {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--models", nargs="+", default=list(config.MODELS), choices=list(config.MODELS))
    args = ap.parse_args()
    if args.prepare:
        prepare()
    if args.predict:
        predict(args.models)
    if args.score:
        score()


if __name__ == "__main__":
    main()
