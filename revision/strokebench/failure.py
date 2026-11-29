#!/usr/bin/env python3
"""E6: label-free failure detection (PROTOCOL.md, amendment 2026-11-26, second entry).

On the out-of-fold predictions of the 247 lesion-positive subjects, two label-free scores:

  disagreement   1 - mean pairwise Dice between the seven backbones' predictions
  spread         s = log((V(p>=0.1) + 0.1 mL) / (V(p>=0.9) + 0.1 mL)) from the backbone's own
                 probability map (adaptive-interval amendment)

Primary: AUROC (subject-bootstrap 95% CI) for detecting subjects in which a backbone's Dice is
below 0.5, for every backbone. Exploratory comparator, not pre-registered: the predicted
volume alone (smaller predicted lesion = higher risk).

    python -m strokebench.failure
"""
import csv
import itertools
import json
from multiprocessing import Pool

import numpy as np

from strokebench import conformal as C
from strokebench import config, metrics, paths, stats

FAIL_DICE = 0.5
HIST_DIR = paths.REVISION / "results" / "volume_hist"


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    """Probability that a random positive scores higher than a random negative (ties count half)."""
    pos, neg = score[positive], score[~positive]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    allv = np.concatenate([pos, neg])[order]
    # average ranks for ties
    i = 0
    r = np.empty(len(allv))
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        r[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    ranks[order] = r
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def auroc_ci(score, positive, n_boot: int = 2000, seed: int = stats.SEED) -> dict:
    rng = np.random.default_rng(seed)
    n = len(score)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        a = auroc(score[idx], positive[idx])
        if np.isfinite(a):
            boots.append(a)
    return {"auroc": auroc(score, positive), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}


def _pairwise(case_fold):
    import SimpleITK as sitk
    from strokebench.evaluate import result_folder
    case, fold = case_fold
    paths.set_nnunet_env()
    preds = [sitk.GetArrayFromImage(sitk.ReadImage(str(result_folder(m, "dwi_adc", paths.NNUNET_RESULTS) / f"fold_{fold}" / "validation" / f"{case}.nii.gz"))) > 0
             for m in config.MODELS]
    return case, float(np.mean([metrics.dice(a, b) for a, b in itertools.combinations(preds, 2)]))


def main() -> None:
    splits = json.load(open(paths.SPLITS_JSON))
    fold_of = {c: f for f in range(5) for c in splits[f]["val"]}
    cases_tab = {r["case"]: r for r in csv.DictReader(open(paths.CASES_CSV))}
    cases = sorted(c for c, r in cases_tab.items() if int(r["lesion_voxels"]) > 0)
    with Pool(16) as pool:
        agree = dict(pool.map(_pairwise, [(c, fold_of[c]) for c in cases]))
    disagreement = np.array([1 - agree[c] for c in cases])
    rows, out = [], {"n_subjects": len(cases), "fail_dice": FAIL_DICE, "models": {}}
    for m in config.MODELS:
        dice = {r["case"]: float(r["dice"]) for r in csv.DictReader(open(paths.REVISION / "results" / "per_case" / f"{m}_dwi_adc.csv"))}
        hist = np.load(HIST_DIR / f"{m}.npz")
        vox = {c: float(cases_tab[c]["voxel_ml"]) for c in cases}
        s = np.array([C.spread(hist[f"{fold_of[c]}/{c}"], vox[c]) for c in cases])
        vhat = np.array([C.point_volume(hist[f"{fold_of[c]}/{c}"], vox[c]) for c in cases])
        fail = np.array([dice[c] < FAIL_DICE for c in cases])
        out["models"][m] = {"n_fail": int(fail.sum()),
                            "disagreement": auroc_ci(disagreement, fail),
                            "spread": auroc_ci(s, fail),
                            "exploratory_small_predicted_volume": auroc_ci(-np.log(vhat + 0.1), fail)}
        for c, d, sc, v, f in zip(cases, disagreement, s, vhat, fail):
            rows.append({"model": m, "case": c, "fold": fold_of[c], "dice": dice[c], "fail": int(f),
                         "disagreement": float(d), "spread": float(sc), "predicted_ml": float(v)})
    with open(paths.REVISION / "results" / "per_case" / "failure_dwi_adc.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    path = paths.REVISION / "results" / "failure_dwi_adc.json"
    json.dump(out, open(path, "w"), indent=1)
    print(f"{len(cases)} lesion-positive subjects; failure = Dice < {FAIL_DICE}")
    for m, v in out["models"].items():
        fmt = lambda k: f"{v[k]['auroc']:.2f} [{v[k]['ci95'][0]:.2f}, {v[k]['ci95'][1]:.2f}]"
        print(f"  {m:15s} failures {v['n_fail']:3d}  AUROC disagreement {fmt('disagreement')}  spread {fmt('spread')}"
              f"  (exploratory: small volume {fmt('exploratory_small_predicted_volume')})")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
