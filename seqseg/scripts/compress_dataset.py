#!/usr/bin/env python3
"""Losslessly compress the files in a SeqSeg dataset folder, in place.

Walks ``--path`` recursively (``images/``, ``truths/``, ``centerlines/``,
``surfaces/``, nested datasets, and so on) and rewrites each file it knows how
to compress. File names and extensions stay the same by default, so
``-img_ext`` and ``seeds.json`` keep working.

    .mha / .nrrd     rewritten with zlib / gzip compression (SimpleITK)
    .vtp / .vtu      rewritten as raw appended binary with zlib (VTK)
    .nii             gzipped to .nii.gz, only with ``--nii-to-gz`` (renames!)
    .nii.gz          already compressed; touched only with ``--downcast``

``--downcast`` also stores image voxels in the smallest integer type that
holds them exactly (for example float32 labels -> uint8, float32 CT -> int16).
Values do not change, but the pixel type read back does.

Every rewrite goes to a hidden temp file next to the original, is read back
and compared with the original (voxels, spacing, origin, direction, or points,
cells and arrays), and replaces the original only if it matches and is smaller.

Hard links are kept: a file with several names under ``--path`` is compressed
once and every name is pointed at the new file. A file that also has names
outside ``--path`` is skipped (compressing one name would add space, not free
it); run the script on a common parent folder instead. Symlinks are skipped;
their targets are compressed if they are under ``--path``.

``--dedupe`` then merges files with identical bytes (any type, at least
``--dedupe-min-mb``) into copy-on-write clones (APFS on macOS, reflinks on
btrfs/XFS). Every name stays a separate, normal file: editing one copy never
changes the others; only the disk blocks are shared until then. Files are
matched by size and BLAKE2b hash of their full contents. ``--dedupe-only``
skips the compression pass.

Examples::

    python -m seqseg.scripts.compress_dataset --path /data/aorta_ct --dry-run
    python -m seqseg.scripts.compress_dataset --path /data/aorta_ct
    python -m seqseg.scripts.compress_dataset --path /data --downcast --num-cores 8
    python -m seqseg.scripts.compress_dataset --path /data --dedupe-only
"""

from __future__ import annotations

import argparse
import ctypes
import gzip
import hashlib
import os
import re
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TMP_TAG = ".compress-tmp"
IMAGE_EXTS = (".mha", ".nrrd", ".nii.gz", ".nii")
MESH_EXTS = (".vtp", ".vtu")
INT_TYPES = (np.uint8, np.int8, np.uint16, np.int16, np.uint32, np.int32)


@dataclass
class Result:
    path: str
    status: str  # compressed | skipped | failed
    before: int = 0
    after: int = 0
    note: str = ""
    new_path: str | None = None


def file_ext(path: Path) -> str:
    name = path.name.lower()
    for ext in IMAGE_EXTS + MESH_EXTS:
        if name.endswith(ext):
            return ext
    return ""


def tmp_path_for(path: Path, ext: str) -> Path:
    stem = path.name[: -len(ext)]
    return path.with_name(f".{stem}{TMP_TAG}{ext}")


def read_head(path: Path, n: int = 4096) -> str:
    with open(path, "rb") as f:
        return f.read(n).decode("latin-1")


def is_compressed(path: Path, ext: str) -> bool:
    """Cheap header check, without reading the data."""
    if ext == ".nii.gz":
        return True
    if ext == ".nii":
        return False
    head = read_head(path)
    if ext == ".mha":
        return re.search(r"CompressedData\s*=\s*True", head, re.I) is not None
    if ext == ".nrrd":
        m = re.search(r"^encoding:\s*(\S+)", head, re.M | re.I)
        return m is not None and m.group(1).lower() in ("gzip", "gz", "bzip2", "bz2")
    if ext in MESH_EXTS:
        # Done only if zlib-compressed raw appended data (VTK's default is base64).
        return 'compressor="' in head and appended_encoding(path) == "raw"
    return True


def appended_encoding(path: Path) -> str | None:
    """Encoding of the ``<AppendedData>`` block, or None if there is none."""
    with open(path, "rb") as f:
        chunk = f.read(1 << 20).decode("latin-1")
    m = re.search(r'<AppendedData\s+encoding="(\w+)"', chunk)
    return m.group(1) if m else None


def smallest_int_dtype(arr: np.ndarray):
    """Smallest integer dtype that holds ``arr`` exactly, else None."""
    if arr.size == 0:
        return None
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)) or not np.array_equal(arr, np.round(arr)):
            return None
    elif not np.issubdtype(arr.dtype, np.integer):
        return None
    lo, hi = arr.min(), arr.max()
    for dt in INT_TYPES:
        info = np.iinfo(dt)
        if info.min <= lo and hi <= info.max:
            if np.dtype(dt).itemsize < arr.dtype.itemsize or np.issubdtype(arr.dtype, np.floating):
                return dt
            return None
    return None


# --------------------------------------------------------------------------- images


def same_geometry(a, b, tol: float = 1e-6) -> bool:
    return (
        a.GetSize() == b.GetSize()
        and a.GetNumberOfComponentsPerPixel() == b.GetNumberOfComponentsPerPixel()
        and np.allclose(a.GetSpacing(), b.GetSpacing(), rtol=tol, atol=tol)
        and np.allclose(a.GetOrigin(), b.GetOrigin(), rtol=tol, atol=tol)
        and np.allclose(a.GetDirection(), b.GetDirection(), rtol=tol, atol=tol)
    )


def compress_image(path: Path, tmp: Path, downcast: bool, level: int, already: bool) -> str | None:
    """Write a compressed (and maybe downcast) copy to ``tmp``; return a note.

    Returns None, writing nothing, when the file is already compressed and
    downcasting would not change its pixel type.
    """
    import SimpleITK as sitk

    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayViewFromImage(img)
    out = img
    note = ""
    if downcast and img.GetNumberOfComponentsPerPixel() == 1:
        dt = smallest_int_dtype(arr)
        if dt is not None:
            new = sitk.GetImageFromArray(arr.astype(dt))
            new.CopyInformation(img)
            for k in img.GetMetaDataKeys():
                # ITK_* keys are added by the reader, not stored in the file;
                # writing them back would only grow the header.
                if not k.startswith("ITK_"):
                    new.SetMetaData(k, img.GetMetaData(k))
            out = new
            note = f"{arr.dtype}->{np.dtype(dt).name}"
    if already and not note:
        return None

    sitk.WriteImage(out, str(tmp), useCompression=True, compressionLevel=level)

    back = sitk.ReadImage(str(tmp))
    if not same_geometry(img, back):
        raise ValueError("geometry changed on read-back")
    if not np.array_equal(arr, sitk.GetArrayViewFromImage(back)):
        raise ValueError("voxel values changed on read-back")
    return note


def gzip_nii(path: Path, level: int) -> tuple[Path, Path]:
    """Byte-exact gzip of a .nii; return (temp path, final .nii.gz path)."""
    final = path.with_name(path.name + ".gz")
    if final.exists():
        raise FileExistsError(f"{final.name} already exists")
    tmp = tmp_path_for(final, ".nii.gz")
    lvl = 6 if level < 0 else level
    with open(path, "rb") as src, gzip.open(tmp, "wb", compresslevel=lvl) as dst:
        shutil.copyfileobj(src, dst, 1 << 24)
    with open(path, "rb") as a, gzip.open(tmp, "rb") as b:
        while True:
            x, y = a.read(1 << 24), b.read(1 << 24)
            if x != y:
                raise ValueError("gzip read-back differs")
            if not x:
                break
    return tmp, final


# --------------------------------------------------------------------------- meshes


def _vtk_io(ext: str):
    import vtk

    if ext == ".vtp":
        return vtk.vtkXMLPolyDataReader, vtk.vtkXMLPolyDataWriter
    return vtk.vtkXMLUnstructuredGridReader, vtk.vtkXMLUnstructuredGridWriter


def _read_mesh(path: Path, ext: str):
    reader_cls, _ = _vtk_io(ext)
    r = reader_cls()
    r.SetFileName(str(path))
    r.Update()
    return r.GetOutput()


def _cell_arrays(data, ext: str) -> list[np.ndarray]:
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy as v2n

    out = []
    if ext == ".vtp":
        cas = [data.GetVerts(), data.GetLines(), data.GetPolys(), data.GetStrips()]
    else:
        cas = [data.GetCells()]
        types = data.GetCellTypesArray()
        out.append(v2n(types) if types is not None else np.empty(0))
    for ca in cas:
        ids = vtk.vtkIdTypeArray()
        if ca is not None:
            ca.ExportLegacyFormat(ids)
        out.append(v2n(ids) if ids.GetNumberOfTuples() else np.empty(0))
    return out


def _field_arrays(fd) -> dict[str, np.ndarray]:
    from vtk.util.numpy_support import vtk_to_numpy as v2n

    out = {}
    for i in range(fd.GetNumberOfArrays()):
        a = fd.GetAbstractArray(i)
        name = a.GetName() or f"__unnamed_{i}"
        num = fd.GetArray(i)
        if num is not None:
            out[name] = v2n(num)
        else:  # string / variant arrays
            out[name] = np.array([a.GetVariantValue(j).ToString() for j in range(a.GetNumberOfValues())])
    return out


def same_mesh(a, b, ext: str) -> bool:
    from vtk.util.numpy_support import vtk_to_numpy as v2n

    if a.GetNumberOfPoints() != b.GetNumberOfPoints() or a.GetNumberOfCells() != b.GetNumberOfCells():
        return False
    if a.GetNumberOfPoints() and not np.array_equal(v2n(a.GetPoints().GetData()), v2n(b.GetPoints().GetData())):
        return False
    for x, y in zip(_cell_arrays(a, ext), _cell_arrays(b, ext)):
        if not np.array_equal(x, y):
            return False
    for fa, fb in ((a.GetPointData(), b.GetPointData()), (a.GetCellData(), b.GetCellData()), (a.GetFieldData(), b.GetFieldData())):
        da, db = _field_arrays(fa), _field_arrays(fb)
        if da.keys() != db.keys():
            return False
        for k in da:
            if not np.array_equal(da[k], db[k], equal_nan=da[k].dtype.kind == "f"):
                return False
    return True


def compress_mesh(path: Path, ext: str, level: int) -> Path:
    data = _read_mesh(path, ext)
    _, writer_cls = _vtk_io(ext)
    tmp = tmp_path_for(path, ext)
    w = writer_cls()
    w.SetFileName(str(tmp))
    w.SetInputData(data)
    w.SetDataModeToAppended()
    w.EncodeAppendedDataOff()
    w.SetCompressorTypeToZLib()
    if level >= 0:
        w.SetCompressionLevel(level)
    if not w.Write():
        raise IOError("VTK writer failed")
    if not same_mesh(data, _read_mesh(tmp, ext), ext):
        raise ValueError("mesh changed on read-back")
    return tmp


# --------------------------------------------------------------------------- driver


def process_file(path_str: str, downcast: bool, nii_to_gz: bool, level: int) -> Result:
    path = Path(path_str)
    ext = file_ext(path)
    before = path.stat().st_size
    tmp = None
    try:
        final = path
        note = ""
        already = is_compressed(path, ext)
        if ext == ".nii" and not nii_to_gz:
            return Result(path_str, "skipped", before, before, "uncompressed .nii (use --nii-to-gz)")
        if already and not (downcast and ext in IMAGE_EXTS):
            return Result(path_str, "skipped", before, before, "already compressed")

        if ext == ".nii" and not downcast:
            tmp, final = gzip_nii(path, level)  # byte-exact, keeps the NIfTI header as is
        elif ext in IMAGE_EXTS:
            if ext == ".nii":
                final = path.with_name(path.name + ".gz")
                if final.exists():
                    raise FileExistsError(f"{final.name} already exists")
            tmp = tmp_path_for(final, ".nii.gz" if ext == ".nii" else ext)
            note = compress_image(path, tmp, downcast, level, already)
            if note is None:
                tmp = None
                return Result(path_str, "skipped", before, before, "already compressed, no smaller type")
        else:
            tmp = compress_mesh(path, ext, level)

        after = tmp.stat().st_size
        if after >= before:
            tmp.unlink()
            return Result(path_str, "skipped", before, before, "not smaller")
        shutil.copystat(path, tmp)
        os.replace(tmp, final)
        tmp = None
        if final != path:
            path.unlink()
        return Result(path_str, "compressed", before, after, note, str(final) if final != path else None)
    except Exception as e:  # keep going; the original is untouched
        return Result(path_str, "failed", before, before, f"{type(e).__name__}: {e}")
    finally:
        if tmp is not None and Path(tmp).exists():
            Path(tmp).unlink()


def find_files(root: Path) -> tuple[list[list[Path]], list[Path]]:
    """Files to compress, grouped by inode (hard links), and stale temp files."""
    groups: dict[tuple[int, int], list[Path]] = {}
    stale = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in sorted(filenames):
            p = Path(dirpath) / name
            if p.is_symlink():
                continue
            if TMP_TAG in name:
                stale.append(p)
            elif not name.startswith(".") and file_ext(p):
                st = p.stat()
                groups.setdefault((st.st_dev, st.st_ino), []).append(p)
    return list(groups.values()), stale


def outside_links(group: list[Path]) -> int:
    """Number of hard links to this file that are not under the search root."""
    return group[0].stat().st_nlink - len(group)


def relink(new_file: Path, others: list[Path]) -> None:
    """Point each of ``others`` at ``new_file`` (atomic per name)."""
    for other in others:
        tmp = tmp_path_for(other, file_ext(other))
        if tmp.exists():
            tmp.unlink()
        os.link(new_file, tmp)
        os.replace(tmp, other)


# --------------------------------------------------------------------------- dedupe


def clone_file(src: Path, dst: Path) -> None:
    """Copy-on-write clone of ``src`` to new file ``dst``; raises if unsupported."""
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.clonefile(os.fsencode(src), os.fsencode(dst), 0) != 0:
            err = ctypes.get_errno()
            raise OSError(err, f"clonefile failed: {os.strerror(err)}")
        return
    import fcntl

    FICLONE = 0x40049409
    with open(src, "rb") as s, open(dst, "wb") as d:
        try:
            fcntl.ioctl(d.fileno(), FICLONE, s.fileno())
        except OSError:
            d.close()
            dst.unlink()
            raise


def file_hash(path: Path, limit: int | None = None) -> str:
    h = hashlib.blake2b(digest_size=32)
    left = limit
    with open(path, "rb") as f:
        while True:
            n = 1 << 23 if left is None else min(1 << 23, left)
            if n == 0:
                break
            b = f.read(n)
            if not b:
                break
            h.update(b)
            if left is not None:
                left -= len(b)
    return h.hexdigest()


def _split_by(keyfn, groups: list[list], workers: int) -> list[list]:
    """Split each group of inode records by ``keyfn(first path)``; keep groups of 2+."""
    out = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for group in groups:
            keys = list(ex.map(lambda rec: keyfn(rec["paths"][0]), group))
            by = defaultdict(list)
            for k, rec in zip(keys, group):
                by[k].append(rec)
            out.extend(g for g in by.values() if len(g) > 1)
    return out


def find_duplicates(root: Path, min_bytes: int, workers: int) -> list[list[dict]]:
    """Sets of distinct inodes under ``root`` with identical contents.

    Each inode record is ``{"paths": [...], "size", "nlink", "mtime"}``.
    """
    inodes: dict[tuple[int, int], dict] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in sorted(filenames):
            p = Path(dirpath) / name
            if name.startswith(".") or p.is_symlink() or not p.is_file():
                continue
            st = p.stat()
            if st.st_size < min_bytes:
                continue
            rec = inodes.setdefault((st.st_dev, st.st_ino), {
                "paths": [], "size": st.st_size, "nlink": st.st_nlink, "mtime": st.st_mtime_ns,
                "dev": st.st_dev})
            rec["paths"].append(p)

    by_size = defaultdict(list)
    for rec in inodes.values():
        by_size[(rec["dev"], rec["size"])].append(rec)
    groups = [g for g in by_size.values() if len(g) > 1]
    groups = _split_by(lambda p: file_hash(p, 1 << 20), groups, workers)
    groups = _split_by(file_hash, groups, workers)
    return groups


def merge_duplicates(group: list[dict], dry_run: bool) -> tuple[int, list[str]]:
    """Clone one copy over the others; return (bytes freed at most, messages)."""
    # Keep the inode we cannot free (linked from outside) or the one with most names.
    group = sorted(group, key=lambda r: (r["nlink"] > len(r["paths"]), len(r["paths"])), reverse=True)
    keep, rest = group[0], group[1:]
    src = keep["paths"][0]
    freed, msgs = 0, []
    for rec in rest:
        if rec["nlink"] > len(rec["paths"]):
            msgs.append(f"SKIP    {rec['paths'][0]}: hard-linked outside --path")
            continue
        if dry_run:
            freed += rec["size"]
            continue
        try:
            for p in rec["paths"]:
                st = p.stat()
                if st.st_size != rec["size"] or st.st_mtime_ns != rec["mtime"]:
                    raise RuntimeError(f"{p} changed since it was hashed")
                ext = file_ext(p)
                tmp = tmp_path_for(p, ext) if ext else p.with_name(f".{p.name}{TMP_TAG}")
                if tmp.exists():
                    tmp.unlink()
                clone_file(src, tmp)
                shutil.copystat(p, tmp)
                os.replace(tmp, p)
            freed += rec["size"]
        except Exception as e:
            msgs.append(f"FAILED  {rec['paths'][0]}: {type(e).__name__}: {e}")
    return freed, msgs


def run_dedupe(root: Path, min_bytes: int, dry_run: bool, workers: int) -> int:
    groups = find_duplicates(root, min_bytes, workers)
    total, failed = 0, 0
    for group in groups:
        freed, msgs = merge_duplicates(group, dry_run)
        total += freed
        failed += sum(m.startswith("FAILED") for m in msgs)
        names = [str(p.relative_to(root)) for r in group for p in r["paths"]]
        verb = "would share" if dry_run else "sharing"
        print(f"{human(group[0]['size']):>10}  {verb} {len(group)} copies: {', '.join(names[:3])}"
              f"{' ...' if len(names) > 3 else ''}", flush=True)
        for m in msgs:
            print(m, flush=True)
    copies = sum(len(g) - 1 for g in groups)
    verb = "could free" if dry_run else "freed"
    print(f"\ndedupe: {len(groups)} sets of identical files, {copies} extra copies; {verb} up to "
          f"{human(total)} (less if some were already clones)" + (f"; {failed} failed" if failed else ""))
    return failed


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--path", required=True, type=Path, help="Dataset folder (searched recursively)")
    parser.add_argument("--dry-run", action="store_true", help="List what would be compressed; change nothing")
    parser.add_argument("--downcast", action="store_true",
                        help="Store image voxels in the smallest integer type that holds them exactly")
    parser.add_argument("--nii-to-gz", action="store_true",
                        help="Gzip .nii files to .nii.gz (changes the extension; update -img_ext)")
    parser.add_argument("--dedupe", action="store_true",
                        help="After compressing, merge identical files into copy-on-write clones")
    parser.add_argument("--dedupe-only", action="store_true", help="Only merge identical files; no compression")
    parser.add_argument("--dedupe-min-mb", type=float, default=1.0,
                        help="Ignore files smaller than this for --dedupe (default: 1 MB)")
    parser.add_argument("--level", type=int, default=-1, help="Compression level 1-9 (default: library default)")
    parser.add_argument("--num-cores", type=int, default=max(1, min(4, (os.cpu_count() or 2) // 2)),
                        help="Worker processes (each holds one image in memory)")
    args = parser.parse_args(argv)

    root = args.path.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"{root} is not a directory")

    files, stale = find_files(root)
    for p in stale:
        if args.dry_run:
            print(f"stale temp file (would remove): {p}")
        else:
            p.unlink()
            print(f"removed stale temp file: {p}")

    dedupe = args.dedupe or args.dedupe_only
    min_bytes = int(args.dedupe_min_mb * 2**20)
    if args.dedupe_only:
        return 1 if run_dedupe(root, min_bytes, args.dry_run, max(args.num_cores, 4)) else 0

    if args.dry_run:
        total, todo = 0, 0
        for group in files:
            p = group[0]
            ext = file_ext(p)
            size = p.stat().st_size
            total += size
            if outside_links(group) > 0:
                state = "hard-linked outside --path, skip"
            elif ext == ".nii" and not args.nii_to_gz:
                state = "uncompressed .nii (needs --nii-to-gz)"
            elif is_compressed(p, ext) and not (args.downcast and ext in IMAGE_EXTS):
                state = "already compressed"
            else:
                state = "would compress"
                todo += size
            links = f"  (+{len(group) - 1} hard link(s))" if len(group) > 1 else ""
            print(f"{human(size):>10}  {state:<38} {p.relative_to(root)}{links}")
        print(f"\n{len(files)} files, {human(total)}; {human(todo)} would be rewritten")
        if dedupe:
            print("(dedupe dry run hashes the current files; run it again after compressing)")
            run_dedupe(root, min_bytes, True, max(args.num_cores, 4))
        return 0

    saved = 0
    counts = {"compressed": 0, "skipped": 0, "failed": 0}
    failures = []
    job = (args.downcast, args.nii_to_gz, args.level)
    todo: dict[str, list[Path]] = {}
    for group in files:
        rel = group[0].relative_to(root)
        n_out = outside_links(group)
        if n_out > 0:
            counts["skipped"] += 1
            print(f"SKIP    {rel}: {n_out} hard link(s) outside --path; run on a parent folder", flush=True)
        elif len(group) > 1 and file_ext(group[0]) == ".nii" and args.nii_to_gz:
            counts["skipped"] += 1
            print(f"SKIP    {rel}: hard-linked .nii, not renamed", flush=True)
        else:
            todo[str(group[0])] = group[1:]

    pool = ProcessPoolExecutor(max_workers=args.num_cores) if args.num_cores > 1 else None
    if pool is None:
        results = (process_file(p, *job) for p in todo)
    else:
        results = (f.result() for f in as_completed([pool.submit(process_file, p, *job) for p in todo]))

    for r in results:
        counts[r.status] += 1
        rel = Path(r.path).relative_to(root)
        others = todo[r.path]
        if r.status == "compressed":
            if others:
                try:
                    relink(Path(r.new_path or r.path), others)
                except OSError as e:
                    failures.append(r)
                    print(f"FAILED  relinking {rel}: {e}; other names still hold the old copy", flush=True)
            saved += r.before - r.after
            extra = f" [{r.note}]" if r.note else ""
            moved = f" -> {Path(r.new_path).name}" if r.new_path else ""
            links = f" (+{len(others)} hard link(s))" if others else ""
            print(f"{human(r.before):>10} -> {human(r.after):>10}  {rel}{moved}{links}{extra}", flush=True)
        elif r.status == "failed":
            failures.append(r)
            print(f"FAILED  {rel}: {r.note}", flush=True)
    if pool is not None:
        pool.shutdown()

    print(f"\n{counts['compressed']} compressed, {counts['skipped']} skipped, {counts['failed']} failed; "
          f"saved {human(saved)}")
    if dedupe:
        print()
        failures += [None] * run_dedupe(root, min_bytes, False, max(args.num_cores, 4))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
