"""Tracing cuts its crops from the scan held in memory (tracing.py reads the file once). The crops must be the
same as those read through a file reader, which is what tracing did before, for compressed and plain .mha."""
import numpy as np
import pytest
import SimpleITK as sitk

from seqseg.modules.sitk_functions import extract_volume, import_image


@pytest.mark.parametrize("compress", [True, False])
def test_memory_crop_equals_file_crop(tmp_path, compress):
    rng = np.random.default_rng(0)
    img = sitk.GetImageFromArray(rng.integers(-1000, 2000, (37, 41, 43)).astype(np.int16))
    img.SetSpacing((0.3, 0.4, 0.5))
    img.SetOrigin((-12.0, 4.5, 30.25))
    img.SetDirection((0, 1, 0, 1, 0, 0, 0, 0, 1))
    fn = str(tmp_path / "scan.mha")
    sitk.WriteImage(img, fn, compress)

    reader, o1, s1, sp1 = import_image(fn)
    mem, o2, s2, sp2 = import_image(sitk.ReadImage(fn))
    assert np.array_equal(o1, o2) and np.array_equal(s1, s2) and np.array_equal(sp1, sp2)

    size = [int(s) for s in s1]
    crops = [([0, 0, 0], [5, 6, 7]), ([size[0] - 9, size[1] - 8, size[2] - 7], [9, 8, 7]), ([10, 3, 10], [25, 25, 20])]
    for idx, sz in crops:
        a, b = extract_volume(reader, idx, sz), extract_volume(mem, idx, sz)
        assert a.GetPixelID() == b.GetPixelID() and a.GetSize() == b.GetSize()
        assert a.GetOrigin() == b.GetOrigin() and a.GetSpacing() == b.GetSpacing()
        assert a.GetDirection() == b.GetDirection()
        assert np.array_equal(sitk.GetArrayFromImage(a), sitk.GetArrayFromImage(b))
    # a crop outside the scan fails the same way (tracing treats it as a failed step)
    for src in (reader, mem):
        with pytest.raises(RuntimeError):
            extract_volume(src, [10, 3, 20], [25, 25, 20])
