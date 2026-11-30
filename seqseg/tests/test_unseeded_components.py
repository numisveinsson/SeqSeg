"""A component whose end targets collapse is not silently left unseeded."""
import numpy as np
import SimpleITK as sitk

from seqseg.modules.centerline import targets_away_from_seed
from seqseg.modules.initialization import find_unseeded_components


def _grid(size=(60, 40, 40), spacing=(0.221, 0.221, 0.221)):
    img = sitk.Image(*size, sitk.sitkUInt8)
    img.SetSpacing(spacing)
    return img


def test_snapped_target_next_to_start_is_dropped():
    img = _grid()
    seed = (10, 20, 20)
    near = np.array([11, 20, 20])       # 0.22 mm, under 3 voxels
    far = np.array([40, 20, 20])
    out = targets_away_from_seed(img, seed, [near, far], [near, far], 0.66)
    assert [tuple(p) for p in out] == [(40, 20, 20)]


def test_falls_back_to_farthest_raw_target():
    # Report: two targets dropped by the snap, the third snapped 0.3 mm
    # from the start.
    img = _grid()
    seed = (10, 20, 20)
    snapped = [np.array([11, 21, 20])]
    raw = [np.array([12, 20, 20]), np.array([55, 22, 20]),
           np.array([30, 5, 20])]
    out = targets_away_from_seed(img, seed, snapped, raw, 1.25)
    assert [tuple(p) for p in out] == [(55, 22, 20)]


def test_no_target_when_everything_is_at_the_start():
    img = _grid()
    seed = (10, 20, 20)
    raw = [np.array([11, 20, 20])]
    assert targets_away_from_seed(img, seed, [], raw, 0.66) == []


def _two_blobs():
    arr = np.zeros((40, 40, 60), dtype=np.uint8)   # (z, y, x)
    arr[15:25, 15:25, 5:25] = 1                     # 2000 voxels
    arr[15:25, 15:25, 35:50] = 1                    # 1500 voxels
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing((0.221, 0.221, 0.221))
    return img


def _phys(img, idx):
    return np.asarray(img.TransformIndexToPhysicalPoint(idx))


def test_component_without_seed_is_reported():
    img = _two_blobs()
    starts = [_phys(img, (15, 20, 20)), _phys(img, (42, 20, 20))]
    seeds = [_phys(img, (10, 20, 20)), _phys(img, (20, 20, 20))]
    assert find_unseeded_components(img, starts, seeds) == [(2, 1500)]


def test_all_seeded_reports_nothing():
    img = _two_blobs()
    starts = [_phys(img, (15, 20, 20)), _phys(img, (42, 20, 20))]
    # A seed rounding onto the background next to the blob still counts.
    seeds = [_phys(img, (10, 20, 20)), _phys(img, (34, 20, 20))]
    assert find_unseeded_components(img, starts, seeds) == []
