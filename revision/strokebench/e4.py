#!/usr/bin/env python3
"""E4a and E4b (PROTOCOL.md, amendment 2026-11-26, second entry).

E4a: nnU-Net trained on the corrupted labels (Dataset524: integer cast of the original masks, 47 blank
labels), scored against the corrected labels, against nnU-Net trained on the corrected labels.
Primary: paired Dice difference (corrupted - corrected) on the lesion-positive subjects, mean with
fold-stratified bootstrap 95% CI, overall and in the thick-slice groups (B, B1, B2). Also reported, as
description: the same in the 47 subjects whose own label is blank in the corrupted set (each is scored out of fold, so its own blank label was not in its model's training data) and in the other subjects.

E4b: nnU-Net trained on nested 25% and 50% subsets of each fold's training subjects; mean Dice on the
lesion-positive subjects and the paired difference against the full training set (100%), on the
subjects of the folds that are finished. Descriptive.

Inputs are the per-subject CSVs written by strokebench.evaluate:
    python -m strokebench.evaluate --model nnunet --dataset dwi_adc_corrupt --label-dataset dwi_adc
    python -m strokebench.evaluate --model nnunet --trainer StrokeTrainerFrac50   (and Frac25)
    python -m strokebench.e4
"""
import csv
import json

import numpy as np

from strokebench import paths, stats

PER_CASE = paths.REVISION / "results" / "per_case"
REFERENCE = PER_CASE / "nnunet_dwi_adc.csv"
CORRUPT = PER_CASE / "nnunet_dwi_adc_corrupt_vs_dwi_adc_labels.csv"
FRACTIONS = {"25": PER_CASE / "nnunet_StrokeTrainerFrac25_dwi_adc.csv", "50": PER_CASE / "nnunet_StrokeTrainerFrac50_dwi_adc.csv"}
REPAIR_SUMMARY = paths.ROOT / "ISLES2022_Corrected" / "label_repair_summary.json"
GROUPS = {"all": None, "A": {"A"}, "B": {"B1", "B2"}, "B1": {"B1"}, "B2": {"B2"}}


def read(path) -> dict:
    with open(path) as f:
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
                "missed_entirely_reference": int(sum(ref[c]["pred_empty"] == "1" for c in cases)),
                "missed_entirely_other": int(sum(other[c]["pred_empty"] == "1" for c in cases)),
                "folds": sorted({int(ref[c]["fold"]) for c in cases})})
    return out


def blanked_cases() -> set:
    """The 47 subjects whose mask was blank under the integer cast (state 'repaired')."""
    return {r["case"] for r in json.load(open(REPAIR_SUMMARY)) if r["state"] == "repaired"}


def main() -> None:
    ref = read(REFERENCE)
    out = {"e4a": {}, "e4b": {}}
    bad = read(CORRUPT)
    for g, members in GROUPS.items():
        out["e4a"][g] = paired(ref, bad, lambda c: members is None or ref[c]["protocol"] in members)
    blank = {c for c in blanked_cases() if c in ref}
    assert len(blank) == 47, len(blank)
    if blank:
        out["e4a"]["label_blank_in_corrupted_set"] = paired(ref, bad, lambda c: c in blank)
        out["e4a"]["label_intact_in_corrupted_set"] = paired(ref, bad, lambda c: c not in blank)
        out["e4a"]["n_label_blank_in_corrupted_set"] = len(blank)
    for frac, path in FRACTIONS.items():
        if path.exists():
            out["e4b"][frac] = paired(ref, read(path))
    dest = paths.REVISION / "results" / "e4_data.json"
    json.dump(out, open(dest, "w"), indent=1)
    fmt = lambda r: (f"n={r['n']:3d}  {r['dice_other']:.3f} vs {r['dice_reference']:.3f}  diff {r['mean_diff']:+.3f} "
                     f"[{r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}]  missed {r['missed_entirely_other']} vs {r['missed_entirely_reference']}"
                     if r.get("n") else "n=0")
    print("E4a corrupted-label nnU-Net vs corrected-label nnU-Net (both scored on corrected labels)")
    for k, r in out["e4a"].items():
        if isinstance(r, dict):
            print(f"  {k:26s} {fmt(r)}")
    print("E4b learning curve, vs 100% of the training subjects")
    for k, r in out["e4b"].items():
        print(f"  {k:>3s}%  folds {r.get('folds')}  {fmt(r)}")
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
