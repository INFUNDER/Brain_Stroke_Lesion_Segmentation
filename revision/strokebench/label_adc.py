#!/usr/bin/env python3
"""Analysis L: do the reference labels themselves follow ADC? (PROTOCOL.md, amendment 2026-11-29)

For every lesion-positive subject, in native space, with ADC harmonised to 10^-6 mm^2/s:

  normal-ADC share   share of lesion voxels with ADC >= threshold, for the reference
                     and for each backbone's out-of-fold prediction
  primary            paired difference prediction - reference per backbone (threshold 620,
                     no erosion); within +/-0.05 means the networks include normal-ADC tissue
                     at the rate the annotators did
  secondary          voxel sensitivity among reference voxels with normal and with low ADC;
                     share of reference voxels with DWI above the brain mean + 2 SD
  sensitivity        thresholds 700 and 800; masks eroded by one voxel

Voxels with ADC <= 0 carry no diffusion value and are left out of every share.

    python -m strokebench.label_adc
"""
import csv
import json
from multiprocessing import Pool

import numpy as np
from scipy import ndimage

from strokebench import adc as adc_units
from strokebench import config, paths, stats

THRESHOLDS = (620.0, 700.0, 800.0)
EROSIONS = (0, 1)
PRIMARY = (620.0, 0)
MARGIN = 0.05
DWI_SD = 2.0


def _share(mask: np.ndarray, normal: np.ndarray) -> float:
    n = int(mask.sum())
    return float(normal[mask].mean()) if n else float("nan")


def case_stats(dwi: np.ndarray, adc_stored: np.ndarray, ref: np.ndarray, preds: dict) -> dict:
    """Shares for the reference and every prediction, per threshold and erosion.

    Returns {"dwi_bright_share": float, "by_setting": {(thr, ero): {"reference": {...}, model: {...}}}}.
    """
    adc = adc_units.harmonise(adc_stored)
    valid = adc_stored > 0
    d = dwi[valid].astype(np.float64)
    bright = dwi > d.mean() + DWI_SD * d.std()
    out = {"dwi_bright_share": _share(ref & valid, bright), "by_setting": {}}
    for ero in EROSIONS:
        r = ndimage.binary_erosion(ref, iterations=ero) if ero else ref
        p_ero = {m: (ndimage.binary_erosion(p, iterations=ero) if ero else p) for m, p in preds.items()}
        for thr in THRESHOLDS:
            normal = valid & (adc >= thr)
            low = valid & (adc < thr)
            setting = {"reference": {"normal_share": _share(r & valid, normal), "n_voxels": int((r & valid).sum())}}
            for m, p in p_ero.items():
                rn, rl = r & normal, r & low
                setting[m] = {"normal_share": _share(p & valid, normal), "n_voxels": int((p & valid).sum()),
                              "sens_normal": float(p[rn].mean()) if rn.any() else float("nan"),
                              "sens_low": float(p[rl].mean()) if rl.any() else float("nan")}
            out["by_setting"][(thr, ero)] = setting
    return out


def _load(case_fold):
    import SimpleITK as sitk
    from strokebench.evaluate import result_folder
    case, fold = case_fold
    paths.set_nnunet_env()
    root = paths.NNUNET_RAW / paths.DATASETS["dwi_adc"][1]
    rd = lambda p: sitk.GetArrayFromImage(sitk.ReadImage(str(p)))
    dwi, adc = rd(root / "imagesTr" / f"{case}_0000.nii.gz"), rd(root / "imagesTr" / f"{case}_0001.nii.gz")
    ref = rd(root / "labelsTr" / f"{case}.nii.gz") > 0
    preds = {m: rd(result_folder(m, "dwi_adc", paths.NNUNET_RESULTS) / f"fold_{fold}" / "validation" / f"{case}.nii.gz") > 0
             for m in config.MODELS}
    s = case_stats(dwi, adc, ref, preds)
    rows = []
    for (thr, ero), setting in s["by_setting"].items():
        for who, v in setting.items():
            rows.append({"case": case, "fold": fold, "threshold": thr, "eroded": ero, "mask": who,
                         "normal_share": v["normal_share"], "n_voxels": v["n_voxels"],
                         "sens_normal": v.get("sens_normal", ""), "sens_low": v.get("sens_low", ""),
                         "ref_dwi_bright_share": s["dwi_bright_share"]})
    return rows


def summarise(rows: list, models: list) -> dict:
    out = {}
    for thr in THRESHOLDS:
        for ero in EROSIONS:
            sel = [r for r in rows if r["threshold"] == thr and r["eroded"] == ero]
            ref = {r["case"]: r for r in sel if r["mask"] == "reference"}
            ref_vals = np.array([r["normal_share"] for r in ref.values()], dtype=float)
            key = f"thr{int(thr)}_ero{ero}"
            s = {"reference_normal_share": {"mean": float(np.nanmean(ref_vals)), "median": float(np.nanmedian(ref_vals)),
                                            "n": int(np.isfinite(ref_vals).sum())}, "models": {}}
            for m in models:
                pr = [r for r in sel if r["mask"] == m]
                pairs = [(r["normal_share"], ref[r["case"]]["normal_share"], r["fold"]) for r in pr
                         if np.isfinite(r["normal_share"]) and np.isfinite(ref[r["case"]]["normal_share"])]
                diff = np.array([a - b for a, b, _ in pairs])
                boot = stats.paired_bootstrap(diff, strata=[f for *_, f in pairs])
                within = boot["ci95_low"] >= -MARGIN and boot["ci95_high"] <= MARGIN
                s["models"][m] = {"pred_normal_share_mean": float(np.mean([a for a, _, _ in pairs])),
                                  "diff_pred_minus_ref": boot, "within_margin": bool(within),
                                  "sens_normal_mean": float(np.nanmean([float(r["sens_normal"]) for r in pr if r["sens_normal"] != ""])),
                                  "sens_low_mean": float(np.nanmean([float(r["sens_low"]) for r in pr if r["sens_low"] != ""]))}
            out[key] = s
    return out


def main() -> None:
    splits = json.load(open(paths.SPLITS_JSON))
    fold_of = {c: f for f in range(5) for c in splits[f]["val"]}
    cases = [r["case"] for r in csv.DictReader(open(paths.CASES_CSV)) if int(r["lesion_voxels"]) > 0]
    with Pool(16) as pool:
        rows = [r for rs in pool.map(_load, [(c, fold_of[c]) for c in cases]) for r in rs]
    out_csv = paths.REVISION / "results" / "per_case" / "label_adc_dwi_adc.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    models = list(config.MODELS)
    summary = summarise(rows, models)
    bright = np.array([r["ref_dwi_bright_share"] for r in rows if r["mask"] == "reference" and r["threshold"] == 620.0 and r["eroded"] == 0])
    result = {"n_subjects": len(cases), "margin": MARGIN, "primary": f"thr{int(PRIMARY[0])}_ero{PRIMARY[1]}",
              "reference_dwi_bright_share": {"mean": float(np.nanmean(bright)), "median": float(np.nanmedian(bright))},
              "settings": summary}
    path = paths.REVISION / "results" / "label_adc_dwi_adc.json"
    json.dump(result, open(path, "w"), indent=1)
    print(f"{len(cases)} lesion-positive subjects; reference voxels with bright DWI: mean {result['reference_dwi_bright_share']['mean']:.2f}")
    for key, s in summary.items():
        rs = s["reference_normal_share"]
        print(f"[{key}] reference normal-ADC share: mean {rs['mean']:.3f}, median {rs['median']:.3f}")
        for m, v in s["models"].items():
            d = v["diff_pred_minus_ref"]
            print(f"   {m:15s} pred {v['pred_normal_share_mean']:.3f}  diff {d['mean_diff']:+.3f} [{d['ci95_low']:+.3f}, {d['ci95_high']:+.3f}]"
                  f"  within +/-{MARGIN}: {v['within_margin']}  sens normal {v['sens_normal_mean']:.2f} / low {v['sens_low_mean']:.2f}")
    print(f"wrote {out_csv} and {path}")


if __name__ == "__main__":
    main()
