#!/usr/bin/env python3
"""E3: effective receptive field (PROTOCOL.md, amendment 2026-11-26, second entry).

For the fold-0 model of each backbone: the gradient of the lesion logit (lesion minus background)
at the centre voxel of a patch with respect to the input, for 20 validation patches centred on
reference-lesion voxels (fixed seed, the same patches for every model). The absolute gradient is
summed over the two input channels, normalised to unit mass per patch and averaged over patches;
reported as the radii (mm) around the centre that contain 50% and 90% of the mass. A sensitivity
variant averages the raw (unnormalised) gradients. Descriptive; compared with E1.

Patches are taken from nnU-Net's preprocessed data (2 mm, z-scored), at the training patch size.

    python -m strokebench.erf --models nnunet resenc_m ...
"""
import argparse
import json

import numpy as np

from strokebench import config, paths

N_PATCHES = 20
SEED = 20261126
SPACING_MM = 2.0


def choose_patches(cases: list, load_seg, seed: int = SEED, n: int = N_PATCHES) -> list:
    """(case, centre voxel) for n distinct lesion-positive validation subjects, one random lesion voxel each."""
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(sorted(cases)))
    out = []
    for c in order:
        vox = np.argwhere(load_seg(c) > 0)
        if len(vox) == 0:
            continue
        out.append((c, tuple(int(v) for v in vox[rng.integers(0, len(vox))])))
        if len(out) == n:
            break
    return out


def crop(data: np.ndarray, centre, size) -> np.ndarray:
    """data: (C, z, y, x). Patch of `size` centred on `centre`, zero-padded outside the image."""
    out = np.zeros((data.shape[0], *size), dtype=np.float32)
    src, dst = [], []
    for c, s, n in zip(centre, size, data.shape[1:]):
        lo = c - s // 2
        a, b = max(lo, 0), min(lo + s, n)
        src.append(slice(a, b))
        dst.append(slice(a - lo, b - lo))
    out[(slice(None), *dst)] = data[(slice(None), *src)]
    return out


def radii(mass: np.ndarray, spacing: float = SPACING_MM, levels=(0.5, 0.9)) -> dict:
    """Radii (mm) of the balls around the patch centre holding each share of the mass."""
    centre = [s // 2 for s in mass.shape]
    grid = np.indices(mass.shape).reshape(3, -1).T
    r = np.sqrt(((grid - centre) ** 2).sum(1)) * spacing
    m = mass.reshape(-1)
    order = np.argsort(r, kind="stable")
    cum = np.cumsum(m[order]) / m.sum()
    return {f"r{int(100 * q)}_mm": float(r[order][np.searchsorted(cum, q)]) for q in levels}


def main() -> None:
    import blosc2
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from strokebench.evaluate import result_folder
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(config.MODELS), choices=list(config.ALL_MODELS))
    args = ap.parse_args()
    paths.set_nnunet_env()
    pp = paths.NNUNET_PREPROCESSED / paths.DATASETS["dwi_adc"][1]
    plans = json.load(open(pp / "nnUNetPlans.json"))
    size = tuple(plans["configurations"]["3d_fullres"]["patch_size"])
    folder = pp / "nnUNetPlans_3d_fullres"
    load = lambda c: blosc2.open(str(folder / f"{c}.b2nd"))[:]
    load_seg = lambda c: blosc2.open(str(folder / f"{c}_seg.b2nd"))[0]
    val = json.load(open(paths.SPLITS_JSON))[0]["val"]
    patches = choose_patches(val, load_seg)
    out_path = paths.REVISION / "results" / "erf_fold0.json"
    results = json.load(open(out_path)) if out_path.exists() else {}
    results["patches"] = [[c, list(v)] for c, v in patches]
    for model in args.models:
        predictor = nnUNetPredictor(device=torch.device("cuda"), use_mirroring=False, verbose=False, allow_tqdm=False)
        predictor.initialize_from_trained_model_folder(str(result_folder(model, "dwi_adc", paths.NNUNET_RESULTS)),
                                                       use_folds=(0,), checkpoint_name="checkpoint_final.pth")
        net = predictor.network
        net.load_state_dict(predictor.list_of_parameters[0])
        net = net.cuda().eval()
        norm_sum, raw_sum, logits = np.zeros(size), np.zeros(size), []
        for case, centre in patches:
            x = torch.from_numpy(crop(load(case), centre, size))[None].cuda().requires_grad_(True)
            y = net(x)
            y = y[0] if isinstance(y, (list, tuple)) else y
            c = [s // 2 for s in size]
            logit = y[0, 1, c[0], c[1], c[2]] - y[0, 0, c[0], c[1], c[2]]
            logit.backward()
            g = x.grad.abs().sum(1)[0].double().cpu().numpy()
            raw_sum += g
            norm_sum += g / g.sum()
            logits.append(float(logit.detach().cpu()))
        results[model] = {"normalised": radii(norm_sum), "raw": radii(raw_sum),
                          "mean_centre_logit": float(np.mean(logits)), "share_centre_predicted": float(np.mean(np.array(logits) > 0))}
        print(f"{model:15s} r50 {results[model]['normalised']['r50_mm']:.0f} mm  r90 {results[model]['normalised']['r90_mm']:.0f} mm"
              f"  (raw: {results[model]['raw']['r50_mm']:.0f} / {results[model]['raw']['r90_mm']:.0f})"
              f"  centre predicted lesion in {100 * results[model]['share_centre_predicted']:.0f}% of patches", flush=True)
        json.dump(results, open(out_path, "w"), indent=1)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
