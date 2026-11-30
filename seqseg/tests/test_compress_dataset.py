"""Tests for the lossless dataset compression script."""

import os

import numpy as np
import pytest
import SimpleITK as sitk
import vtk
from vtk.util.numpy_support import numpy_to_vtk as n2v
from vtk.util.numpy_support import vtk_to_numpy as v2n

from seqseg.scripts.compress_dataset import (
    is_compressed,
    main,
    process_file,
    smallest_int_dtype,
)


def make_image(dtype=np.float32, seed=0):
    rng = np.random.default_rng(seed)
    arr = np.zeros((20, 24, 28), dtype=dtype)
    arr[5:15, 6:18, 7:21] = rng.integers(-1000, 1500, size=(10, 12, 14)).astype(dtype)
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing((0.7, 0.8, 1.25))
    img.SetOrigin((-12.5, 3.0, 40.0))
    img.SetDirection((1, 0, 0, 0, -1, 0, 0, 0, 1))
    return img


def make_label():
    arr = np.zeros((20, 24, 28), dtype=np.float32)
    arr[4:16, 4:16, 4:16] = 1
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing((0.5, 0.5, 0.5))
    return img


def make_centerline():
    n = 200
    t = np.linspace(0, 4 * np.pi, n)
    pts = np.stack([np.cos(t), np.sin(t), t], axis=1)
    poly = vtk.vtkPolyData()
    p = vtk.vtkPoints()
    p.SetData(n2v(pts.astype(np.float64), deep=True))
    poly.SetPoints(p)
    line = vtk.vtkPolyLine()
    line.GetPointIds().SetNumberOfIds(n)
    for i in range(n):
        line.GetPointIds().SetId(i, i)
    cells = vtk.vtkCellArray()
    cells.InsertNextCell(line)
    poly.SetLines(cells)
    r = n2v(np.linspace(0.5, 2.0, n), deep=True)
    r.SetName("MaximumInscribedSphereRadius")
    poly.GetPointData().AddArray(r)
    return poly


def write_vtp(poly, path, compressed=False):
    w = vtk.vtkXMLPolyDataWriter()
    w.SetFileName(str(path))
    w.SetInputData(poly)
    if compressed:
        w.SetDataModeToAppended()
        w.EncodeAppendedDataOff()
    else:
        w.SetDataModeToAscii()
        w.SetCompressorTypeToNone()
    w.Write()


def read_vtp(path):
    r = vtk.vtkXMLPolyDataReader()
    r.SetFileName(str(path))
    r.Update()
    return r.GetOutput()


def assert_same_image(a, b):
    np.testing.assert_array_equal(sitk.GetArrayFromImage(a), sitk.GetArrayFromImage(b))
    np.testing.assert_allclose(a.GetSpacing(), b.GetSpacing())
    np.testing.assert_allclose(a.GetOrigin(), b.GetOrigin())
    np.testing.assert_allclose(a.GetDirection(), b.GetDirection())


def test_smallest_int_dtype():
    assert smallest_int_dtype(np.array([0.0, 1.0, 2.0], np.float32)) == np.uint8
    assert smallest_int_dtype(np.array([-1000.0, 3000.0], np.float32)) == np.int16
    assert smallest_int_dtype(np.array([0.5, 1.0], np.float32)) is None
    assert smallest_int_dtype(np.array([np.nan, 1.0])) is None
    assert smallest_int_dtype(np.array([0, 7], np.int32)) == np.uint8
    assert smallest_int_dtype(np.array([0, 7], np.uint8)) is None


@pytest.mark.parametrize("ext", [".mha", ".nrrd"])
def test_image_compressed_in_place(tmp_path, ext):
    img = make_image()
    path = tmp_path / f"case{ext}"
    sitk.WriteImage(img, str(path), useCompression=False)
    assert not is_compressed(path, ext)

    r = process_file(str(path), downcast=False, nii_to_gz=False, level=-1)
    assert r.status == "compressed", r.note
    assert r.after < r.before
    assert is_compressed(path, ext)
    back = sitk.ReadImage(str(path))
    assert back.GetPixelID() == img.GetPixelID()
    assert_same_image(img, back)
    assert list(tmp_path.iterdir()) == [path]

    # Second pass leaves it alone.
    assert process_file(str(path), False, False, -1).status == "skipped"


def test_downcast_label_mha(tmp_path):
    img = make_label()
    path = tmp_path / "label.mha"
    sitk.WriteImage(img, str(path), useCompression=True)
    assert process_file(str(path), False, False, -1).status == "skipped"

    r = process_file(str(path), downcast=True, nii_to_gz=False, level=-1)
    assert r.status == "compressed", r.note
    assert r.note == "float32->uint8"
    back = sitk.ReadImage(str(path))
    assert back.GetPixelID() == sitk.sitkUInt8
    assert_same_image(img, back)

    # Already uint8 and compressed: nothing to do.
    assert process_file(str(path), True, False, -1).status == "skipped"


def test_nii_needs_flag_and_gzips_byte_exact(tmp_path):
    img = make_image(np.int16)
    path = tmp_path / "case.nii"
    sitk.WriteImage(img, str(path))
    raw = path.read_bytes()

    assert process_file(str(path), False, False, -1).status == "skipped"
    assert path.exists()

    r = process_file(str(path), downcast=False, nii_to_gz=True, level=-1)
    assert r.status == "compressed", r.note
    gz = tmp_path / "case.nii.gz"
    assert not path.exists() and gz.exists()
    import gzip

    assert gzip.decompress(gz.read_bytes()) == raw


def test_vtp_compressed_and_identical(tmp_path):
    poly = make_centerline()
    path = tmp_path / "case.vtp"
    write_vtp(poly, path, compressed=False)
    assert not is_compressed(path, ".vtp")

    r = process_file(str(path), False, False, -1)
    assert r.status == "compressed", r.note
    assert is_compressed(path, ".vtp")
    back = read_vtp(path)
    np.testing.assert_array_equal(v2n(poly.GetPoints().GetData()), v2n(back.GetPoints().GetData()))
    np.testing.assert_array_equal(
        v2n(poly.GetPointData().GetArray("MaximumInscribedSphereRadius")),
        v2n(back.GetPointData().GetArray("MaximumInscribedSphereRadius")),
    )
    assert back.GetNumberOfLines() == 1
    assert process_file(str(path), False, False, -1).status == "skipped"


def test_cli_dataset(tmp_path, capsys):
    (tmp_path / "images").mkdir()
    (tmp_path / "truths").mkdir()
    (tmp_path / "centerlines").mkdir()
    (tmp_path / "seeds.json").write_text("[]")
    img, lab = make_image(), make_label()
    sitk.WriteImage(img, str(tmp_path / "images" / "c1.mha"))
    sitk.WriteImage(lab, str(tmp_path / "truths" / "c1.mha"))
    write_vtp(make_centerline(), tmp_path / "centerlines" / "c1.vtp")
    stale = tmp_path / "images" / ".c0.compress-tmp.mha"
    stale.write_bytes(b"junk")

    before = {p: p.stat().st_size for p in tmp_path.rglob("*") if p.is_file() and p != stale}
    assert main(["--path", str(tmp_path), "--dry-run"]) == 0
    assert {p: p.stat().st_size for p in tmp_path.rglob("*") if p.is_file() and p != stale} == before
    assert stale.exists()

    assert main(["--path", str(tmp_path), "--num-cores", "2", "--downcast"]) == 0
    out = capsys.readouterr().out
    assert "3 compressed" in out
    assert not stale.exists()
    assert (tmp_path / "seeds.json").read_text() == "[]"
    assert_same_image(img, sitk.ReadImage(str(tmp_path / "images" / "c1.mha")))
    assert_same_image(lab, sitk.ReadImage(str(tmp_path / "truths" / "c1.mha")))
    for p, size in before.items():
        if p.suffix != ".json":
            assert p.stat().st_size < size


def test_hard_links_inside_path_stay_linked(tmp_path, capsys):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    lab = make_label()
    first = tmp_path / "a" / "c1.mha"
    second = tmp_path / "b" / "c1.mha"
    sitk.WriteImage(lab, str(first))
    os.link(first, second)

    assert main(["--path", str(tmp_path), "--num-cores", "1"]) == 0
    assert "1 compressed" in capsys.readouterr().out
    assert first.stat().st_ino == second.stat().st_ino
    assert first.stat().st_nlink == 2
    assert is_compressed(second, ".mha")
    assert_same_image(lab, sitk.ReadImage(str(second)))
    assert sorted(p.name for p in tmp_path.rglob("*")) == ["a", "b", "c1.mha", "c1.mha"]


def test_hard_link_outside_path_is_skipped(tmp_path, capsys):
    data = tmp_path / "data"
    data.mkdir()
    lab = make_label()
    inside = data / "c1.mha"
    outside = tmp_path / "copy_c1.mha"
    sitk.WriteImage(lab, str(inside))
    os.link(inside, outside)
    size = inside.stat().st_size

    assert main(["--path", str(data), "--num-cores", "1"]) == 0
    assert "outside --path" in capsys.readouterr().out
    assert inside.stat().st_size == size
    assert inside.stat().st_ino == outside.stat().st_ino

    # From the common parent, both names are compressed together.
    assert main(["--path", str(tmp_path), "--num-cores", "1"]) == 0
    assert inside.stat().st_ino == outside.stat().st_ino
    assert inside.stat().st_size < size


def test_symlinks_are_not_replaced(tmp_path):
    lab = make_label()
    real = tmp_path / "real.mha"
    sitk.WriteImage(lab, str(real))
    (tmp_path / "data").mkdir()
    link = tmp_path / "data" / "c1.mha"
    link.symlink_to(real)

    assert main(["--path", str(tmp_path / "data"), "--num-cores", "1"]) == 0
    assert link.is_symlink()
    assert not is_compressed(real, ".mha")


def _clones_supported(tmp_path):
    from seqseg.scripts.compress_dataset import clone_file

    src = tmp_path / ".probe"
    src.write_bytes(b"x")
    try:
        clone_file(src, tmp_path / ".probe2")
        return True
    except OSError:
        return False
    finally:
        for p in (src, tmp_path / ".probe2"):
            if p.exists():
                p.unlink()


def test_dedupe_merges_identical_files(tmp_path, capsys):
    if not _clones_supported(tmp_path):
        pytest.skip("filesystem has no copy-on-write clones")
    data = os.urandom(3 << 20)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    one, two = tmp_path / "a" / "img.mha", tmp_path / "b" / "img.mha"
    other = tmp_path / "b" / "different.mha"
    small1, small2 = tmp_path / "a" / "s.bin", tmp_path / "b" / "s.bin"
    one.write_bytes(data)
    two.write_bytes(data)
    other.write_bytes(data[:-1] + b"\0")
    small1.write_bytes(b"tiny")
    small2.write_bytes(b"tiny")
    os.chmod(two, 0o640)

    assert main(["--path", str(tmp_path), "--dedupe-only", "--dry-run"]) == 0
    assert "could free up to 3.0 MB" in capsys.readouterr().out

    assert main(["--path", str(tmp_path), "--dedupe-only"]) == 0
    out = capsys.readouterr().out
    assert "1 sets of identical files, 1 extra copies; freed up to 3.0 MB" in out
    assert one.read_bytes() == data and two.read_bytes() == data
    assert one.stat().st_ino != two.stat().st_ino  # separate files, shared blocks
    assert oct(two.stat().st_mode & 0o777) == oct(0o640)
    assert not list(tmp_path.rglob(".*compress-tmp*"))

    # Editing one copy leaves the other alone.
    with open(two, "r+b") as f:
        f.write(b"changed")
    assert one.read_bytes() == data


def test_dedupe_keeps_outside_links(tmp_path, capsys):
    if not _clones_supported(tmp_path):
        pytest.skip("filesystem has no copy-on-write clones")
    data = os.urandom(2 << 20)
    root = tmp_path / "root"
    root.mkdir()
    a, b = root / "a.bin", root / "b.bin"
    a.write_bytes(data)
    b.write_bytes(data)
    os.link(a, tmp_path / "outside_a.bin")
    os.link(b, tmp_path / "outside_b.bin")

    assert main(["--path", str(root), "--dedupe-only"]) == 0
    assert "hard-linked outside --path" in capsys.readouterr().out
    assert a.stat().st_ino == (tmp_path / "outside_a.bin").stat().st_ino
    assert b.stat().st_ino == (tmp_path / "outside_b.bin").stat().st_ino
