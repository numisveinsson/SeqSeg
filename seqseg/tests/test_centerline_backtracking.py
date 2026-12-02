"""Automatic targets stay in the lumen, and backtracking does too."""

import contextlib
import io

import numpy as np
import SimpleITK as sitk

from seqseg.modules.centerline import (
    backtracking_gradient,
    calc_centerline_fmm,
    centerline_grid_size,
    cluster_map,
    masked_world_frame_gradient,
    resample_local_centerline,
    snap_end_points_to_lumen,
    world_frame_gradient,
)

_IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


def _image_from_xyz(seg_xyz, spacing=(1.0, 1.0, 1.0)):
    image = sitk.GetImageFromArray(np.transpose(seg_xyz, (2, 1, 0)))
    image.SetSpacing(tuple(spacing))
    return image


def _inscribed_distance(image):
    """Inscribed distance as calc_centerline_fmm builds it: + inside, - outside."""
    signed = sitk.SignedMaurerDistanceMap(
        image, squaredDistance=False, useImageSpacing=True)
    return -sitk.GetArrayFromImage(signed).transpose(2, 1, 0).astype(np.float64)


def _tube(length=40, radius=1.0, start=4, size=12):
    seg = np.zeros((length, size, size), dtype=np.uint8)
    yy, zz = np.ogrid[:size, :size]
    center = size // 2
    cross = np.hypot(yy - center, zz - center) <= radius
    for x in range(start, length - start):
        seg[x][cross] = 1
    return seg


def test_snap_end_point_stays_on_the_local_cross_section():
    radius = np.zeros((50, 20, 20), dtype=np.float64)
    for x in range(5, 25):
        yy, zz = np.ogrid[:20, :20]
        dist = np.hypot(yy - 10, zz - 10)
        tube = dist <= 3
        radius[x][tube] = 3.0 - dist[tube]
    radius[45, 10, 10] = 8.0

    snapped = snap_end_points_to_lumen(
        [np.array([5, 10, 13])], radius, (1.0, 1.0, 1.0))

    assert len(snapped) == 1
    point = snapped[0]
    assert point[0] == 5
    assert point[1] == 10
    assert point[2] == 10
    assert radius[tuple(point)] == 3.0

    speck = np.zeros((5, 5, 5), dtype=np.float64)
    speck[2, 2, 2] = 0.2
    assert snap_end_points_to_lumen(
        [np.array([2, 2, 2])], speck, (1.0, 1.0, 1.0)) == []


def test_masked_gradient_of_a_clipped_field_is_float32():
    shape = (12, 10, 8)
    xs = np.arange(shape[0], dtype=np.float64)[:, None, None]
    arrival = np.clip(np.broadcast_to(xs, shape).copy(), -1.0e6, 1.0e6)
    inside = np.zeros(shape, dtype=bool)
    inside[1:-1, 1:-1, 1:-1] = True
    inward = np.where(inside, 1.0, -1.0)
    spacing = (0.5, 0.5, 0.5)
    grad = masked_world_frame_gradient(
        arrival, inside, inward, spacing, _IDENTITY)
    assert grad.dtype == np.float32
    # df/d(index) = 1 and spacing is 0.5 mm, so the lumen gradient is 2 per mm.
    np.testing.assert_allclose(grad[0, 2:-2, 2:-2, 2:-2], 2.0, atol=1e-5)
    np.testing.assert_allclose(grad[1, 2:-2, 2:-2, 2:-2], 0.0, atol=1e-5)
    np.testing.assert_allclose(grad[2, 2:-2, 2:-2, 2:-2], 0.0, atol=1e-5)

    plain = world_frame_gradient(inward, spacing, _IDENTITY)
    outside = (0, 4, 4)
    assert not inside[outside]
    sample = plain[:, outside[0], outside[1], outside[2]]
    norm = np.linalg.norm(sample)
    expected = -2.0 * sample / (norm if norm >= 1e-12 else 1.0)
    np.testing.assert_allclose(
        grad[:, outside[0], outside[1], outside[2]], expected, atol=1e-5)


def test_masked_gradient_follows_a_thin_tube_at_the_wall():
    seg = _tube(radius=1.0)
    image = _image_from_xyz(seg)
    inside = seg > 0
    inward = _inscribed_distance(image)
    xs = np.arange(seg.shape[0], dtype=np.float64)[:, None, None]
    arrival = np.where(inside, np.broadcast_to(xs, seg.shape), 0.0)

    wall = (20, 6, 7)
    assert inside[wall] and not inside[20, 6, 8]

    # Differencing across the wall: the step at the wall points sideways
    # and is far larger than the step along the vessel.
    plain = world_frame_gradient(arrival, (1.0, 1.0, 1.0), _IDENTITY)
    assert abs(plain[2][wall]) > 5.0 * abs(plain[0][wall])

    # Masked: the wall voxel follows the tube, and an exterior voxel steps
    # back into the lumen with an along-vessel sized nudge.
    masked = masked_world_frame_gradient(
        arrival, inside, inward, (1.0, 1.0, 1.0), _IDENTITY)
    np.testing.assert_allclose(masked[:, 20, 6, 7], (1.0, 0.0, 0.0))
    outside = (20, 6, 8)
    descent = -masked[:, outside[0], outside[1], outside[2]]
    assert descent[2] < 0.0
    assert np.linalg.norm(descent) <= 1.0 + 1e-9


def test_backtracking_in_a_thin_tube_stays_inside_the_mask():
    seg = _tube(radius=1.0)
    image = _image_from_xyz(seg)
    inside = seg > 0
    inward = _inscribed_distance(image)
    xs = np.arange(seg.shape[0], dtype=np.float64)[:, None, None]
    arrival = np.where(inside, np.broadcast_to(xs, seg.shape), 0.0)
    gradient = masked_world_frame_gradient(
        arrival, inside, inward, (1.0, 1.0, 1.0), _IDENTITY)

    seed = np.array([6.0, 6.0, 6.0])
    for target in (np.array([32.0, 6.0, 6.0]), np.array([32.0, 6.0, 7.0])):
        points, success = backtracking_gradient(
            gradient, inward, image, seed, target, verbose=False)
        assert success
        assert len(points) < 5000
        for point in points:
            index = image.TransformPhysicalPointToIndex(point.tolist())
            assert inside[index[0], index[1], index[2]]

    # A sample one voxel outside the mask is pulled in, not rejected.
    pulled, pulled_ok = backtracking_gradient(
        gradient, inward, image, seed, np.array([32.0, 6.0, 8.0]))
    assert pulled_ok
    for point in pulled[1:]:
        index = image.TransformPhysicalPointToIndex(point.tolist())
        assert inside[index[0], index[1], index[2]]


def test_cycle_check_flags_a_walk_that_cycles_without_stalling():
    # The y gradient flips sign between two samples, so the walk bounces
    # there and never nears the seed. Each bounce moves 0.01 mm, so the
    # stall check misses it and the walk runs to the step cap.
    n = 40
    image = sitk.GetImageFromArray(np.ones((n, n, n), dtype=np.uint8))
    image.SetSpacing((0.5, 0.5, 0.5))
    ys = np.arange(n) * 0.5
    gradient = np.zeros((3, n, n, n), dtype=np.float32)
    gradient[1] = np.sign(ys - 10.005)[None, :, None]
    inward = np.full((n, n, n), 2.0)
    seed = np.array([10.0, 18.0, 10.0])
    target = np.array([10.0, 2.0, 10.0])

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        points, success = backtracking_gradient(
            gradient, inward, image, seed, target, verbose=False)
    log = out.getvalue()

    # Log-only: the walk still runs to the cap and fails as before.
    assert not success
    assert len(points) == 100001
    assert "BACKTRACK_CAP" in log
    line = next(l for l in log.splitlines() if "BACKTRACK_CYCLE" in l)
    assert "outcome cap" in line
    # It would have stopped long before the cap.
    would_stop = int(line.split("would stop at step ")[1].split()[0])
    assert would_stop < 5000


def test_cycle_check_is_quiet_on_a_normal_walk():
    seg = _tube(radius=1.0)
    image = _image_from_xyz(seg)
    inside = seg > 0
    inward = _inscribed_distance(image)
    xs = np.arange(seg.shape[0], dtype=np.float64)[:, None, None]
    arrival = np.where(inside, np.broadcast_to(xs, seg.shape), 0.0)
    gradient = masked_world_frame_gradient(
        arrival, inside, inward, (1.0, 1.0, 1.0), _IDENTITY)

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        _, success = backtracking_gradient(
            gradient, inward, image, np.array([6.0, 6.0, 6.0]),
            np.array([32.0, 6.0, 7.0]), verbose=False)
    assert success
    assert "BACKTRACK_CYCLE" not in out.getvalue()


def test_cluster_map_starts_the_wave_at_the_given_seed():
    seg = _tube(radius=1.5)
    yy, zz = np.ogrid[:12, :12]
    seg[30:35][:, (yy - 6) ** 2 + (zz - 6) ** 2 <= 9] = 1
    image = _image_from_xyz(seg)
    seed = np.array([8.0, 6.0, 6.0])

    wave_seed, _targets, wave = cluster_map(
        image, return_wave_distance_map=True, seed=seed)

    np.testing.assert_allclose(wave_seed, seed)
    wave_np = sitk.GetArrayFromImage(wave).transpose(2, 1, 0)
    assert wave_np[8, 6, 6] == 0.0


def test_cluster_map_snaps_the_distal_tip_to_the_lumen():
    seg = _tube(length=40, radius=2.0, size=16)
    yy, zz = np.ogrid[:16, :16]
    fat = (yy - 8) ** 2 + (zz - 8) ** 2 <= 16
    for x in range(32, 37):
        seg[x][fat] = 1
    image = _image_from_xyz(seg)

    _seed, targets, _wave = cluster_map(
        image, return_wave_distance_map=True, verbose=False)

    distal = min(targets, key=lambda point: point[0])
    index = image.TransformPhysicalPointToIndex(distal.tolist())
    assert index[0] < 12
    assert abs(index[1] - 8) <= 1
    assert abs(index[2] - 8) <= 1


def test_automatic_targets_reach_a_seed_away_from_the_widest_voxel():
    seg = _tube(radius=1.5)
    yy, zz = np.ogrid[:12, :12]
    seg[30:35][:, (yy - 6) ** 2 + (zz - 6) ** 2 <= 9] = 1
    image = _image_from_xyz(seg)
    seed = np.array([10.0, 6.0, 6.0])

    _centerline, success, successes = calc_centerline_fmm(
        image, seed=seed, targets=None,
        return_success_list=True)

    assert success
    assert all(successes)


def test_local_centerline_grid_stops_at_40_on_every_axis():
    image = _image_from_xyz(
        np.zeros((24, 24, 24), dtype=np.uint8), spacing=(0.4, 0.4, 0.4))
    out, resampled = resample_local_centerline(image)
    assert resampled is True
    assert out.GetSize() == (40, 40, 40)
    assert int(np.prod(out.GetSize())) < 100_000

    short_xy = _image_from_xyz(
        np.zeros((24, 24, 48), dtype=np.uint8), spacing=(0.4, 0.4, 0.4))
    lifted, resampled = resample_local_centerline(short_xy)
    assert resampled is True
    assert lifted.GetSize() == (40, 40, 80)
    assert min(lifted.GetSize()) >= 40

    already = _image_from_xyz(
        np.zeros((40, 48, 56), dtype=np.uint8), spacing=(0.4, 0.4, 0.4))
    kept, resampled = resample_local_centerline(already)
    assert resampled is False
    assert kept.GetSize() == (40, 48, 56)


def test_centerline_grid_refines_the_s008_crop_to_150_million():
    size, spacing, _target, resample = centerline_grid_size(
        (325, 294, 252), (0.39453125, 0.39453125, 0.4))
    assert resample is True
    assert size == (595, 538, 468)
    assert spacing[0] == spacing[1] == spacing[2]
    assert abs(spacing[0] - 0.215) < 0.01
    assert int(np.prod(size)) <= 150_000_000
    assert size[0] > 325 and size[2] > 252


def test_centerline_grid_refines_a_half_millimeter_crop_to_150_million():
    size, spacing, _target, resample = centerline_grid_size(
        (320, 289, 184), (0.5, 0.5, 0.5))
    assert resample is True
    assert size == (661, 597, 380)
    assert spacing[0] == spacing[1] == spacing[2]
    assert abs(spacing[0] - 0.242) < 0.01
    assert int(np.prod(size)) <= 150_000_000


def test_centerline_grid_refines_a_thick_slice_axis():
    size, spacing, _target, resample = centerline_grid_size(
        (256, 256, 40), (0.7, 0.7, 3.0))
    assert resample is True
    assert size == (607, 607, 407)
    assert int(np.prod(size)) <= 150_000_000
    assert spacing[0] == spacing[1] == spacing[2]
    assert spacing[2] < 0.7


def test_centerline_grid_caps_a_billion_voxels_at_150_million():
    size, spacing, _target, resample = centerline_grid_size(
        (1000, 1000, 1000), (0.5, 0.5, 0.5))
    assert resample is True
    assert size == (531, 531, 531)
    assert spacing[0] == spacing[1] == spacing[2]
    assert abs(spacing[0] - 0.941) < 0.01
    assert int(np.prod(size)) <= 150_000_000


def test_centerline_grid_keeps_a_native_grid_at_the_budget():
    size, spacing, target, resample = centerline_grid_size(
        (531, 531, 531), (0.5, 0.5, 0.5))
    assert resample is False
    assert target is None
    assert size == (531, 531, 531)
    assert spacing == (0.5, 0.5, 0.5)
    assert int(np.prod(size)) <= 150_000_000
