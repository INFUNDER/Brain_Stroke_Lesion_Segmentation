#!/usr/bin/env python3
"""E4b: nested training subsets for the learning curve (PROTOCOL.md, amendment 2026-11-26, second entry).

For each cross-validation fold, 25% and 50% of the fold's training subjects, drawn within each
protocol group (stratified) from one random order per group, so the 25% subset lies inside the
50% subset. Validation subjects are unchanged, so every run is scored on the same subjects.

    python -m strokebench.learning_curve      # writes revision/data/learning_curve_subsets.json
"""
import csv
import json

import numpy as np

from strokebench import paths

SEED = 20261126
FRACTIONS = {"25": 0.25, "50": 0.50}
SUBSETS_JSON = paths.DATA / "learning_curve_subsets.json"


def make_subsets(splits: list, protocol: dict, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for fold in range(5):
        train = sorted(splits[fold]["train"])
        groups = sorted({protocol[c] for c in train})
        order = {g: list(rng.permutation([c for c in train if protocol[c] == g])) for g in groups}
        out[str(fold)] = {k: sorted(c for g in groups for c in order[g][:int(round(f * len(order[g])))])
                          for k, f in FRACTIONS.items()}
    return out


def main() -> None:
    splits = json.load(open(paths.SPLITS_JSON))
    protocol = {r["case"]: r["protocol"] for r in csv.DictReader(open(paths.CASES_CSV))}
    subsets = make_subsets(splits, protocol)
    json.dump({"seed": SEED, "subsets": subsets}, open(SUBSETS_JSON, "w"), indent=1)
    for fold, s in subsets.items():
        print(f"fold {fold}: train {len(splits[int(fold)]['train'])}, 50% {len(s['50'])}, 25% {len(s['25'])}")
    print(f"wrote {SUBSETS_JSON}")


if __name__ == "__main__":
    main()
