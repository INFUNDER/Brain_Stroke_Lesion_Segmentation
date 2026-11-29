import numpy as np

from strokebench import label_adc


def _volume():
    dwi = np.full((10, 10, 10), 100.0)
    adc = np.full((10, 10, 10), 0.0009)          # stored in mm^2/s -> 900 x 1e-6
    adc[0] = 0                                   # outside the brain
    ref = np.zeros((10, 10, 10), bool)
    ref[3:7, 3:7, 3:7] = True                    # 64 voxels
    adc[3:7, 3:7, 3:5] = 0.0004                  # half the lesion has low ADC (400)
    dwi[ref] = 1000.0
    return dwi, adc, ref


def test_reference_share_and_prediction_share():
    dwi, adc, ref = _volume()
    pred_all = ref.copy()
    pred_low = ref.copy()
    pred_low[3:7, 3:7, 5:7] = False              # predicts only the low-ADC half
    s = label_adc.case_stats(dwi, adc, ref, {"all": pred_all, "low": pred_low})
    st = s["by_setting"][(620.0, 0)]
    assert st["reference"]["normal_share"] == 0.5
    assert st["all"]["normal_share"] == 0.5
    assert st["low"]["normal_share"] == 0.0
    assert st["low"]["sens_low"] == 1.0 and st["low"]["sens_normal"] == 0.0
    assert s["dwi_bright_share"] == 1.0


def test_empty_prediction_gives_nan_and_invalid_voxels_ignored():
    dwi, adc, ref = _volume()
    ref2 = ref.copy()
    ref2[0, 0, 0] = True                         # ADC 0: must not count
    s = label_adc.case_stats(dwi, adc, ref2, {"none": np.zeros_like(ref)})
    st = s["by_setting"][(620.0, 0)]
    assert st["reference"]["normal_share"] == 0.5
    assert np.isnan(st["none"]["normal_share"])


def test_erosion_shrinks_masks():
    dwi, adc, ref = _volume()
    s = label_adc.case_stats(dwi, adc, ref, {"all": ref.copy()})
    assert s["by_setting"][(620.0, 1)]["reference"]["n_voxels"] < s["by_setting"][(620.0, 0)]["reference"]["n_voxels"]
