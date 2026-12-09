import numpy as np

from strokebench import erf
from strokebench.learning_curve import make_subsets


def test_radii_of_point_and_uniform_shell():
    m = np.zeros((11, 11, 11))
    m[5, 5, 5] = 1.0
    assert erf.radii(m, spacing=2.0) == {"r50_mm": 0.0, "r90_mm": 0.0}
    m = np.zeros((11, 11, 11))
    m[5, 5, 5] = 1.0
    m[5, 5, 8] = 1.0                                  # 3 voxels away = 6 mm
    assert erf.radii(m, spacing=2.0)["r90_mm"] == 6.0


def test_crop_pads_outside_image():
    data = np.ones((2, 10, 10, 10), dtype=np.float32)
    p = erf.crop(data, (0, 5, 5), (6, 6, 6))
    assert p.shape == (2, 6, 6, 6)
    assert p[:, :3].sum() == 0 and p[:, 3:].min() == 1


def test_choose_patches_is_deterministic_and_on_lesion():
    segs = {f"c{i}": np.zeros((5, 5, 5)) for i in range(30)}
    for i, s in enumerate(segs.values()):
        if i % 3:
            s[i % 5, 2, 2] = 1
    a = erf.choose_patches(list(segs), lambda c: segs[c], n=5)
    b = erf.choose_patches(list(segs), lambda c: segs[c], n=5)
    assert a == b and len(a) == 5 and len({c for c, _ in a}) == 5
    assert all(segs[c][v] == 1 for c, v in a)


def test_learning_curve_subsets_nested_and_stratified():
    cases = [f"s{i:03d}" for i in range(100)]
    protocol = {c: "A" if i < 60 else "B" for i, c in enumerate(cases)}
    splits = [{"train": [c for j, c in enumerate(cases) if j % 5 != f], "val": [c for j, c in enumerate(cases) if j % 5 == f]} for f in range(5)]
    s = make_subsets(splits, protocol, seed=1)
    for f in range(5):
        q, h = set(s[str(f)]["25"]), set(s[str(f)]["50"])
        assert q < h <= set(splits[f]["train"])
        assert sum(protocol[c] == "A" for c in h) == 24 and sum(protocol[c] == "B" for c in h) == 16


def test_context_rungs_with_one_decoder_output_skip_deep_supervision():
    """nnU-Net sets the last deep-supervision weight to 0 and normalises, so a net with a single
    output would get weight 0/0. Rungs with fewer than 3 stages must use the NoDS trainer."""
    import json
    from strokebench import config, paths
    plans = json.load(open(paths.NNUNET_PREPROCESSED / paths.DATASETS["dwi_adc"][1] / "nnUNetPlans.json"))
    for model, (_, conf, trainer) in config.CONTEXT_MODELS.items():
        arch = plans["configurations"][conf]["architecture"]["arch_kwargs"]
        n_outputs = len(arch.get("strides", [])) - 1
        if n_outputs < 2:
            assert trainer.endswith("NoDS"), model


def test_e4_paired_uses_lesion_positive_subjects_in_both():
    from strokebench import e4
    ref = {f"c{i}": {"dice": "0.8", "ref_empty": "0", "pred_empty": "0", "fold": str(i % 2)} for i in range(6)}
    ref["c5"]["ref_empty"] = "1"
    other = {c: dict(r, dice="0.7") for c, r in ref.items() if c != "c4"}
    r = e4.paired(ref, other)
    assert r["n"] == 4 and abs(r["mean_diff"] + 0.1) < 1e-9 and r["folds"] == [0, 1]


def test_e1_smallest_equivalent_rung_is_by_receptive_field():
    from strokebench import e1
    primary = {"ctx_r0": {"equivalent": False}, "ctx_s2": {"equivalent": False},
               "ctx_s3": {"equivalent": True}, "ctx_s4": {"equivalent": True}}
    assert e1.smallest_equivalent(primary) == "ctx_s3"
    assert e1.smallest_equivalent({m: {"equivalent": False} for m in primary}) is None


def test_e7_restricted_label_keeps_low_adc_lesion_voxels_only():
    import numpy as np
    from strokebench import e7
    adc = np.full((4, 4, 4), 0.0008)                         # stored in mm^2/s: brain median 800 x 10^-6
    adc[0] = 0.0                                             # outside the brain
    adc[1, :2] = 0.0005                                      # restricted diffusion (500 x 10^-6)
    ref = np.zeros_like(adc, dtype=bool)
    ref[:2, :, :] = True
    lab = e7.restrict(ref, adc)
    assert lab.sum() == 8 and lab[1, :2].all() and not lab[0].any()
    assert abs(e7.normal_share(ref, adc) - 0.5) < 1e-9       # 8 restricted, 8 normal among 16 brain voxels
