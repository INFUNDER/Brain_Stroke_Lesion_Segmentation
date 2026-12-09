#!/usr/bin/env python3
"""E1 context ladder (PROTOCOL.md, amendment 2026-11-26, second entry).

Networks of increasing receptive field, trained in the same nnU-Net recipe with batch normalisation:
R0 voxel-wise (1 voxel, 2 mm) and U-Nets with 2, 3, 4 and 5 stages (30, 70, 142, 286 mm).

Primary: mean Dice of each rung on the lesion-positive subjects, paired against the 5-stage rung
(fold-stratified bootstrap); a rung is equivalent when its 90% interval lies inside +/-0.02. The
smallest equivalent rung is reported as the context the task needs. H1: a rung with a receptive field
of 70 mm or less is equivalent to the 5-stage rung.
Secondary: the same paired differences by lesion-volume stratum (bins of strokebench.analyze), and the
5-stage batch-norm rung against the instance-norm nnU-Net reference (effect of normalisation).

Deep supervision differs between rungs as nnU-Net's own rule implies (amendment 2026-11-29, third
entry): R0 and the 2-stage rung have one output and no deep supervision; the 3-stage rung has a single
non-zero auxiliary weight.

    python -m strokebench.evaluate --model ctx_r0      (and ctx_s2 ... ctx_s5)
    python -m strokebench.e1
"""
import csv
import json

import numpy as np

from strokebench import paths, stats
from strokebench.analyze import VOLUME_BINS

PER_CASE = paths.REVISION / "results" / "per_case"
RUNGS = {"ctx_r0": 2, "ctx_s2": 30, "ctx_s3": 70, "ctx_s4": 142, "ctx_s5": 286}   # receptive field, mm
FULL = "ctx_s5"
INSTANCE_NORM_REFERENCE = "nnunet"
H1_LIMIT_MM = 70


def read(model: str) -> dict:
    with open(PER_CASE / f"{model}_dwi_adc.csv") as f:
        return {r["case"]: r for r in csv.DictReader(f)}


def paired(ref: dict, other: dict, keep=lambda c: True) -> dict:
    """Paired Dice difference (other - ref) on the lesion-positive subjects present in both."""
    cases = sorted(c for c in other if c in ref and ref[c]["ref_empty"] == "0" and keep(c))
    if not cases:
        return {"n": 0}
    d = np.array([float(other[c]["dice"]) - float(ref[c]["dice"]) for c in cases])
    out = stats.paired_bootstrap(d, strata=[ref[c]["fold"] for c in cases])
    out.update({"dice_reference": float(np.mean([float(ref[c]["dice"]) for c in cases])),
                "dice_other": float(np.mean([float(other[c]["dice"]) for c in cases])),
                "equivalent": stats.equivalent(out),
                "folds": sorted({int(ref[c]["fold"]) for c in cases})})
    return out


def smallest_equivalent(primary: dict):
    """The rung with the smallest receptive field that is equivalent to the full rung, or None."""
    ok = [r for r in RUNGS if r != FULL and primary[r]["equivalent"]]
    return min(ok, key=RUNGS.get) if ok else None


def main() -> None:
    data = {m: read(m) for m in list(RUNGS) + [INSTANCE_NORM_REFERENCE]}
    full = data[FULL]
    for m in RUNGS:
        assert {int(r["fold"]) for r in data[m].values()} == set(range(5)), f"{m}: not all folds scored"
    out = {"receptive_field_mm": RUNGS, "primary": {}, "by_volume": {}, "normalisation": None}
    for m in RUNGS:
        if m != FULL:
            out["primary"][m] = paired(full, data[m])
    for low, high, label in VOLUME_BINS:
        keep = lambda c, lo=low, hi=high: lo <= float(full[c]["ref_ml"]) < hi
        out["by_volume"][label] = {m: paired(full, data[m], keep) for m in RUNGS if m != FULL}
    out["normalisation"] = paired(data[INSTANCE_NORM_REFERENCE], full)
    best = smallest_equivalent(out["primary"])
    out["smallest_equivalent_rung"] = best
    out["h1_supported"] = best is not None and RUNGS[best] <= H1_LIMIT_MM
    dest = paths.REVISION / "results" / "e1_context.json"
    json.dump(out, open(dest, "w"), indent=1)

    fmt = lambda r: (f"n={r['n']:3d}  {r['dice_other']:.3f} vs {r['dice_reference']:.3f}  diff {r['mean_diff']:+.3f} "
                     f"95% [{r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}]  90% [{r['ci90_low']:+.3f}, {r['ci90_high']:+.3f}]"
                     f"  {'equivalent' if r['equivalent'] else '-'}" if r.get("n") else "n=0")
    print(f"E1 primary: each rung vs {FULL} ({RUNGS[FULL]} mm), lesion-positive subjects")
    for m, r in out["primary"].items():
        print(f"  {m:7s} {RUNGS[m]:4d} mm  {fmt(r)}")
    print(f"  smallest equivalent rung: {best}  H1 (<= {H1_LIMIT_MM} mm) supported: {out['h1_supported']}")
    print("E1 secondary: by reference lesion volume")
    for label, rows in out["by_volume"].items():
        for m, r in rows.items():
            print(f"  {label:9s} {m:7s} {fmt(r)}")
    print(f"E1 secondary: {FULL} (batch norm) vs {INSTANCE_NORM_REFERENCE} (instance norm)")
    print(f"  {fmt(out['normalisation'])}")
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
