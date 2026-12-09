#!/usr/bin/env python3
"""E7: nnU-Net trained on physics-defined labels (PROTOCOL.md, amendment 2026-12-10, third entry).

Labels of Dataset525 = corrected reference & (ADC > 0) & (harmonised ADC < 620 x 10^-6 mm^2/s), in native
DWI space, images identical to Dataset522. The model `nnunet_adclabel` is nnU-Net trained on them with the
plans, preprocessing and folds of Dataset522.

  --build           write Dataset525 (raw labels; images linked to 522) and copy 522's plans, fingerprint
                    and splits into its preprocessed folder; then run
                    nnUNetv2_preprocess -d 525 -plans_name nnUNetPlans -c 3d_fullres
  --predict         E2 conditions on ISLES 2022 (out-of-fold models) and, on ISLES'24, the 5-fold
                    ensemble plus fold-0 none / cf_a / cf_b (inputs from strokebench.counterfactual and
                    strokebench.external --prepare)
  --score           primary H3 (CF-A retained fraction) and the secondary outcomes; compares with the
                    corrected-label nnU-Net on the same subjects
"""
import argparse
import csv
import json
import os
import shutil
from multiprocessing import Pool

import numpy as np

from strokebench import adc as adc_units
from strokebench import config, metrics, paths, stats

MODEL, REF_MODEL = "nnunet_adclabel", "nnunet"
DATASET, BASE = "dwi_adc_adclabel", "dwi_adc"
THRESHOLD = 620.0
CF_WORK = paths.NNUNET / "work" / "counterfactual"
I24_WORK = paths.NNUNET / "work" / "isles24"


def restrict(ref: np.ndarray, adc_stored: np.ndarray) -> np.ndarray:
    """Reference voxels with restricted diffusion: inside the brain and harmonised ADC below the threshold."""
    return ref & (adc_stored > 0) & (adc_units.harmonise(adc_stored) < THRESHOLD)


def normal_share(mask: np.ndarray, adc_stored: np.ndarray) -> float:
    """Share of mask voxels inside the brain with ADC >= threshold (NaN for an empty mask)."""
    m = mask & (adc_stored > 0)
    return float((adc_units.harmonise(adc_stored)[m] >= THRESHOLD).mean()) if m.any() else float("nan")


# ------------------------------------------------------------------------------------------------ build
def _build_one(case: str) -> dict:
    import nibabel as nib
    base = paths.NNUNET_RAW / paths.DATASETS[BASE][1]
    out = paths.NNUNET_RAW / paths.DATASETS[DATASET][1] / "labelsTr" / f"{case}.nii.gz"
    lab_img = nib.load(base / "labelsTr" / f"{case}.nii.gz")
    adc = np.asanyarray(nib.load(base / "imagesTr" / f"{case}_0001.nii.gz").dataobj).astype(np.float64)
    ref = np.asanyarray(lab_img.dataobj) > 0
    new = restrict(ref, adc).astype(np.uint8)
    img = nib.Nifti1Image(new, lab_img.affine, lab_img.header)
    img.set_data_dtype(np.uint8)
    nib.save(img, out)
    return {"case": case, "ref_voxels": int(ref.sum()), "restricted_voxels": int(new.sum())}


def build() -> None:
    base_raw = paths.NNUNET_RAW / paths.DATASETS[BASE][1]
    ds_id, ds_name = paths.DATASETS[DATASET]
    raw = paths.NNUNET_RAW / ds_name
    (raw / "labelsTr").mkdir(parents=True, exist_ok=True)
    if not (raw / "imagesTr").exists():
        os.symlink(base_raw / "imagesTr", raw / "imagesTr")
    meta = json.load(open(base_raw / "dataset.json"))
    meta["name"] = ds_name
    meta["description"] = ("ISLES 2022 training release; labels = corrected reference restricted to harmonised "
                           "ADC < 620 x 10^-6 mm^2/s (E7)")
    json.dump(meta, open(raw / "dataset.json", "w"), indent=1)
    cases = [paths.case_id(i) for i in range(1, paths.N_CASES + 1)]
    with Pool(16) as pool:
        info = pool.map(_build_one, cases)
    json.dump(info, open(raw / "label_restriction.json", "w"), indent=1)

    base_pre = paths.NNUNET_PREPROCESSED / paths.DATASETS[BASE][1]
    pre = paths.NNUNET_PREPROCESSED / ds_name
    pre.mkdir(parents=True, exist_ok=True)
    for f in ("dataset_fingerprint.json", "splits_final.json"):
        shutil.copy(base_pre / f, pre / f)
    shutil.copy(raw / "dataset.json", pre / "dataset.json")
    plans = json.load(open(base_pre / f"{config.PLANS}.json"))
    plans["dataset_name"] = ds_name
    json.dump(plans, open(pre / f"{config.PLANS}.json", "w"), indent=4)
    pos = [r for r in info if r["ref_voxels"] > 0]
    print(f"{ds_name}: {len(info)} labels written; {sum(r['restricted_voxels'] == 0 for r in pos)} of {len(pos)} "
          f"lesions empty after restriction; plans, fingerprint and splits copied from {base_pre.name}")


# ------------------------------------------------------------------------------------------------ predict
def predict() -> None:
    from strokebench import counterfactual as CF
    from strokebench import external as EXT
    paths.set_nnunet_env()
    CF.predict([MODEL], CF.CONDITIONS)
    EXT._predict(MODEL, (0, 1, 2, 3, 4), "none", I24_WORK / "predictions" / MODEL / "ensemble")
    for cond in EXT.CONDITIONS:
        EXT._predict(MODEL, (0,), cond, I24_WORK / "predictions" / MODEL / f"fold0_{cond}")


# ------------------------------------------------------------------------------------------------ score
def _isles22_case(args) -> dict:
    import SimpleITK as sitk
    from strokebench.evaluate import result_folder
    case, fold = args
    rd = lambda p: sitk.GetArrayFromImage(sitk.ReadImage(str(p)))
    raw = paths.NNUNET_RAW / paths.DATASETS[BASE][1]
    ref = rd(raw / "labelsTr" / f"{case}.nii.gz") > 0
    restricted = rd(paths.NNUNET_RAW / paths.DATASETS[DATASET][1] / "labelsTr" / f"{case}.nii.gz") > 0
    adc = rd(raw / "imagesTr" / f"{case}_0001.nii.gz").astype(np.float64)
    row = {"case": case, "fold": fold, "restricted_empty": int(not restricted.any())}
    for m in (MODEL, REF_MODEL):
        cv = rd(result_folder(m, BASE, paths.NNUNET_RESULTS) / f"fold_{fold}" / "validation" / f"{case}.nii.gz") > 0
        row[f"{m}_dice_restricted"] = metrics.dice(restricted, cv)
        row[f"{m}_dice_corrected"] = metrics.dice(ref, cv)
        row[f"{m}_normal_adc_share"] = normal_share(cv, adc)
        cf = {c: CF_WORK / "predictions" / m / c / f"{case}.nii.gz" for c in ("none", "cf_a", "cf_b", "cf_c", "cf_d")}
        if all(p.exists() for p in cf.values()):
            p = {c: rd(f) > 0 for c, f in cf.items()}
            row[f"{m}_control_matches_cv"] = metrics.dice(cv, p["none"])
            inside0 = int((p["none"] & ref).sum())
            for c in ("cf_a", "cf_b"):
                row[f"{m}_retained_{c}"] = float((p[c] & ref).sum() / inside0) if inside0 else float("nan")
            for c in ("cf_c", "cf_d"):
                row[f"{m}_dice_{c}_restricted"] = metrics.dice(restricted, p[c])
    return row


def _isles24_case(sub: str) -> dict:
    import SimpleITK as sitk
    rd = lambda p: sitk.GetArrayFromImage(sitk.ReadImage(str(p)))
    img = sitk.ReadImage(str(I24_WORK / "labels" / f"{sub}.nii.gz"))
    ref = sitk.GetArrayFromImage(img) > 0
    voxel_ml = float(np.prod(img.GetSpacing())) / 1000.0
    adc = rd(I24_WORK / "inputs" / "none" / f"{sub}_0001.nii.gz").astype(np.float64)
    restricted = restrict(ref, adc)
    row = {"subject": sub, "ref_ml": metrics.volume_ml(ref, voxel_ml), "restricted_ml": metrics.volume_ml(restricted, voxel_ml)}
    for m in (MODEL, REF_MODEL):
        root = I24_WORK / "predictions" / m
        pred = rd(root / "ensemble" / f"{sub}.nii.gz") > 0
        row[f"{m}_pred_ml"] = metrics.volume_ml(pred, voxel_ml)
        row[f"{m}_dice"] = metrics.dice(ref, pred)
        row[f"{m}_dice_restricted"] = metrics.dice(restricted, pred)
        row[f"{m}_normal_adc_share"] = normal_share(pred, adc)
        p = {c: rd(root / f"fold0_{c}" / f"{sub}.nii.gz") > 0 for c in ("none", "cf_a", "cf_b")}
        inside0 = int((p["none"] & ref).sum())
        for c in ("cf_a", "cf_b"):
            row[f"{m}_retained_{c}"] = float((p[c] & ref).sum() / inside0) if inside0 and ref.any() else float("nan")
    return row


def median_ci(v) -> dict:
    v = np.asarray([x for x in v if np.isfinite(x)], dtype=float)
    rng = np.random.default_rng(stats.SEED)
    boots = [np.median(v[rng.integers(0, len(v), len(v))]) for _ in range(2000)]
    return {"n": int(len(v)), "median": float(np.median(v)), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "share_below_half": float(np.mean(v < 0.5))}


def paired(rows, key, strata_key=None) -> dict:
    """Mean paired difference MODEL - REF_MODEL of `key` over rows where both are finite."""
    sel = [r for r in rows if np.isfinite(r[f"{MODEL}_{key}"]) and np.isfinite(r[f"{REF_MODEL}_{key}"])]
    d = np.array([r[f"{MODEL}_{key}"] - r[f"{REF_MODEL}_{key}"] for r in sel])
    out = stats.paired_bootstrap(d, strata=[r[strata_key] for r in sel] if strata_key else None)
    out.update({"mean_model": float(np.mean([r[f"{MODEL}_{key}"] for r in sel])),
                "mean_reference_model": float(np.mean([r[f"{REF_MODEL}_{key}"] for r in sel]))})
    return out


def write_csv(rows, path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def score() -> None:
    from strokebench import external as EXT
    splits = json.load(open(paths.SPLITS_JSON))
    fold_of = {c: f for f in range(5) for c in splits[f]["val"]}
    cases = [r["case"] for r in csv.DictReader(open(paths.CASES_CSV)) if int(r["lesion_voxels"]) > 0]
    with Pool(16) as pool:
        r22 = pool.map(_isles22_case, [(c, fold_of[c]) for c in cases])
    write_csv(r22, paths.REVISION / "results" / "per_case" / "e7_isles22.csv")
    pos_r = [r for r in r22 if not r["restricted_empty"]]
    out = {"n_lesion_positive": len(r22), "n_restricted_nonempty": len(pos_r), "isles22": {}, "isles24": {}}
    a = out["isles22"]
    a["control_matches_cv_min"] = float(np.nanmin([r.get(f"{MODEL}_control_matches_cv", np.nan) for r in r22]))
    for c in ("cf_a", "cf_b"):
        a[f"retained_{c}"] = {m: median_ci([r.get(f"{m}_retained_{c}", np.nan) for r in r22]) for m in (MODEL, REF_MODEL)}
    a["h3_supported"] = bool(a["retained_cf_a"][MODEL]["median"] < 0.5)
    a["dice_restricted"] = paired(pos_r, "dice_restricted", "fold")
    a["dice_corrected"] = paired(r22, "dice_corrected", "fold")
    a["normal_adc_share"] = paired(r22, "normal_adc_share", "fold")
    for c in ("cf_c", "cf_d"):
        a[f"dice_{c}_restricted"] = paired(pos_r, f"dice_{c}_restricted", "fold")
    a["missed_entirely_restricted"] = {m: int(sum(r[f"{m}_dice_restricted"] == 0 for r in pos_r)) for m in (MODEL, REF_MODEL)}

    subs = sorted(i["subject"] for i in json.load(open(I24_WORK / "prepared.json")))
    with Pool(12) as pool:
        r24 = pool.map(_isles24_case, subs)
    write_csv(r24, paths.REVISION / "results" / "per_case" / "e7_isles24.csv")
    pos24 = [r for r in r24 if r["ref_ml"] > 0]
    b = out["isles24"]
    b["n_lesion_positive"] = len(pos24)
    b["dice"] = paired(pos24, "dice")
    b["dice_restricted"] = paired([r for r in pos24 if r["restricted_ml"] > 0], "dice_restricted")
    b["normal_adc_share"] = paired(pos24, "normal_adc_share")
    for c in ("cf_a", "cf_b"):
        b[f"retained_{c}"] = {m: median_ci([r[f"{m}_retained_{c}"] for r in pos24]) for m in (MODEL, REF_MODEL)}
    b["median_volume_ml"] = {"reference": float(np.median([r["ref_ml"] for r in pos24])),
                             "reference_restricted": float(np.median([r["restricted_ml"] for r in pos24])),
                             MODEL: float(np.median([r[f"{MODEL}_pred_ml"] for r in pos24])),
                             REF_MODEL: float(np.median([r[f"{REF_MODEL}_pred_ml"] for r in pos24]))}
    clinical = {r["subject"]: r for r in EXT.subjects()}
    b["clinical"] = {}
    for c in EXT.CLINICAL:
        sel = [r for r in r24 if clinical[r["subject"]][c] not in ("", "None", "nan")]
        y = np.array([float(clinical[r["subject"]][c]) for r in sel])
        vol = lambda k: np.array([r[k] for r in sel])
        b["clinical"][c] = {"vs_corrected_label_model": EXT._spearman_diff(vol(f"{MODEL}_pred_ml"), vol(f"{REF_MODEL}_pred_ml"), y),
                            "vs_reference_volume": EXT._spearman_diff(vol(f"{MODEL}_pred_ml"), vol("ref_ml"), y),
                            "restricted_reference_vs_reference": EXT._spearman_diff(vol("restricted_ml"), vol("ref_ml"), y)}
    dest = paths.REVISION / "results" / "e7_physics_labels.json"
    json.dump(out, open(dest, "w"), indent=1)

    f = lambda r: f"{r['mean_model']:.3f} vs {r['mean_reference_model']:.3f}  diff {r['mean_diff']:+.3f} [{r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}]"
    g = lambda r: f"{r['median']:.2f} [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}] (n={r['n']}, below half {100 * r['share_below_half']:.0f}%)"
    print(f"E7, ISLES 2022 ({len(r22)} lesion-positive; {len(pos_r)} with a non-empty restricted label). "
          f"Control min Dice {a['control_matches_cv_min']:.3f}")
    print(f"  PRIMARY  CF-A retained: {MODEL} {g(a['retained_cf_a'][MODEL])}  |  {REF_MODEL} {g(a['retained_cf_a'][REF_MODEL])}  ->  H3 supported: {a['h3_supported']}")
    print(f"  CF-B retained:          {MODEL} {g(a['retained_cf_b'][MODEL])}  |  {REF_MODEL} {g(a['retained_cf_b'][REF_MODEL])}")
    for k in ("dice_restricted", "dice_corrected", "normal_adc_share", "dice_cf_c_restricted", "dice_cf_d_restricted"):
        print(f"  {k:24s} {f(a[k])}")
    print(f"  missed (restricted labels): {a['missed_entirely_restricted']}")
    print(f"E7, ISLES'24 ({len(pos24)} lesion-positive)")
    for k in ("dice", "dice_restricted", "normal_adc_share"):
        print(f"  {k:24s} {f(b[k])}")
    for c in ("cf_a", "cf_b"):
        print(f"  {c} retained: {MODEL} {g(b[f'retained_{c}'][MODEL])}  |  {REF_MODEL} {g(b[f'retained_{c}'][REF_MODEL])}")
    print(f"  median volume (mL): {b['median_volume_ml']}")
    for c, v in b["clinical"].items():
        for k, r in v.items():
            print(f"  {c:16s} {k:36s} rho {r['rho_predicted']:+.2f} vs {r['rho_reference']:+.2f}  diff {r['difference']:+.2f} "
                  f"[{r['difference_ci95'][0]:+.2f}, {r['difference_ci95'][1]:+.2f}] (n={r['n']})")
    print(f"wrote {dest}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--score", action="store_true")
    args = ap.parse_args()
    if args.build:
        build()
    if args.predict:
        predict()
    if args.score:
        score()


if __name__ == "__main__":
    main()
