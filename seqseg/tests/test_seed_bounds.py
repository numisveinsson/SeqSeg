"""Seeds a fraction of a voxel off the grid are clamped, not rejected."""
import numpy as np
import pytest
import SimpleITK as sitk

from seqseg.modules import sitk_functions as sf
from seqseg.modules.initialization import clamp_seed_pairs_to_grid


def _image():
    # Geometry from the report: 600x600x361, spacing (0.352, 0.352, 0.4).
    img = sitk.Image(600, 600, 361, sitk.sitkUInt8)
    img.SetSpacing((0.352, 0.352, 0.4))
    img.SetOrigin((-100.0, -50.0, 20.0))
    return img


def _phys(img, cix):
    return np.asarray(img.TransformContinuousIndexToPhysicalPoint(cix))


def _index_ok(img, phys):
    idx = img.TransformPhysicalPointToIndex(tuple(phys))
    return all(0 <= idx[d] < img.GetSize()[d] for d in range(3))


def test_reported_seed_is_clamped_onto_grid():
    img = _image()
    p = _phys(img, (118.70, 397.82, -0.0299))
    out = sf.clamp_point_to_grid(img, p)
    cix = img.TransformPhysicalPointToContinuousIndex(out)
    assert cix[2] == pytest.approx(0.0, abs=1e-6)
    assert cix[0] == pytest.approx(118.70, abs=1e-6)
    assert _index_ok(img, out)


def test_upper_face_clamps_to_last_voxel_center():
    img = _image()
    p = _phys(img, (599.6, 10.0, 360.3))
    out = sf.clamp_point_to_grid(img, p)
    cix = img.TransformPhysicalPointToContinuousIndex(out)
    assert cix[0] == pytest.approx(599.0, abs=1e-6)
    assert cix[2] == pytest.approx(360.0, abs=1e-6)
    assert _index_ok(img, out)


def test_inside_point_unchanged_and_far_point_rejected():
    img = _image()
    p = _phys(img, (10.0, 20.0, 30.0))
    assert sf.clamp_point_to_grid(img, p) == tuple(float(v) for v in p)
    assert sf.clamp_point_to_grid(img, _phys(img, (10.0, 20.0, -3.0))) is None


def test_seed_pairs_clamped_and_far_pair_dropped():
    img = _image()
    old = [_phys(img, (118.70, 397.82, -0.0299)), _phys(img, (5, 5, -4.0))]
    ini = [_phys(img, (118.70, 397.82, 2.0)), _phys(img, (5, 5, 1.0))]
    o, o_r, i, i_r = clamp_seed_pairs_to_grid(img, old, [1.0, 2.0],
                                              ini, [1.5, 2.5])
    assert len(o) == len(i) == 1
    assert o_r == [1.0] and i_r == [1.5]
    assert _index_ok(img, o[0])
    np.testing.assert_allclose(i[0], ini[0])

    # The validator then passes without changing anything.
    branches = [{"old point": o[0], "point": i[0]}]
    sf.validate_potential_branches_image_bounds(img, branches)
    np.testing.assert_allclose(branches[0]["old point"], o[0])


def test_validator_still_rejects_far_seed():
    img = _image()
    branches = [{"old point": _phys(img, (5, 5, -4.0)),
                 "point": _phys(img, (5, 5, 1.0))}]
    with pytest.raises(ValueError):
        sf.validate_potential_branches_image_bounds(img, branches)
