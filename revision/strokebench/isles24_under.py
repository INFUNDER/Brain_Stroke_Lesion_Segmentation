#!/usr/bin/env python3
"""Exploratory (PROTOCOL.md, 2026-11-29 third entry): on ISLES'24 follow-up, are the subjects that the
nnU-Net ensemble under-segments (predicted / reference volume < 0.5) those whose reference lesion has
normal ADC and no DWI hyperintensity?  Needs the E5c inputs: python -m strokebench.external --prepare.

    python -m strokebench.isles24_under
"""
import json, numpy as np, SimpleITK as sitk
from multiprocessing import Pool
from scipy.stats import spearmanr, mannwhitneyu
from strokebench import label_adc
from strokebench import paths
from strokebench.external import WORK
rd = lambda p: sitk.GetArrayFromImage(sitk.ReadImage(str(p)))
def one(sub):
    ref = rd(WORK/"labels"/f"{sub}.nii.gz") > 0
    if not ref.any(): return None
    dwi, adc = rd(WORK/"inputs"/"none"/f"{sub}_0000.nii.gz"), rd(WORK/"inputs"/"none"/f"{sub}_0001.nii.gz")
    pred = rd(WORK/"predictions"/"nnunet"/"ensemble"/f"{sub}.nii.gz") > 0
    cs = label_adc.case_stats(dwi, adc, ref, {"nnunet": pred})
    s = cs["by_setting"][label_adc.PRIMARY]["reference"]
    return sub, float(pred.sum()/ref.sum()), s["normal_share"], cs["dwi_bright_share"]
if __name__ == "__main__":
    subs = sorted(i["subject"] for i in json.load(open(WORK/"prepared.json")))
    with Pool(16) as p: r = [x for x in p.map(one, subs) if x]
    ratio = np.array([x[1] for x in r]); ns = np.array([x[2] for x in r]); db = np.array([x[3] for x in r], float)
    print("n", len(r), "rho(ratio, normal share) %.2f" % spearmanr(ratio, ns)[0], "rho(ratio, dwi bright) %.2f" % spearmanr(ratio, db, nan_policy="omit")[0])
    u = ratio < 0.5
    print("under-segmented (pred/ref<0.5): n=%d  normal share median %.2f vs %.2f; dwi-bright median %.2f vs %.2f" % (u.sum(), np.median(ns[u]), np.median(ns[~u]), np.nanmedian(db[u]), np.nanmedian(db[~u])))
    print("MWU p normal share %.2g, dwi-bright %.2g" % (mannwhitneyu(ns[u], ns[~u])[1], mannwhitneyu(db[u][~np.isnan(db[u])], db[~u][~np.isnan(db[~u])])[1]))
    json.dump({"n": len(r), "columns": ["subject", "pred_over_ref_nnunet", "ref_normal_adc_share", "ref_dwi_bright_share"], "rows": r}, open(paths.REVISION / "results" / "isles24_undersegmentation.json", "w"), indent=1)
