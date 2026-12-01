#!/usr/bin/env python3
"""Package the VMR aorta CT cases (thoracic + abdominal) for SeqSeg training, in mm.

VMR images, truths, surfaces, and centerlines are in centimeters. This script
multiplies spacing, origin, point coordinates, and ``MaximumInscribedSphereRadius``
by 10 so the package can be trained with ``--config-name default_mm`` (or the
sampler YAML written next to the data).

Output layout under ``--out``::

    images/{case}.mha
    truths/{case}.mha          binary (0/1), same grid as the image
    centerlines/{case}.vtp     radius in mm
    surfaces/{case}.vtp
    manifest.csv               one row per case, with split
    test_cases.txt             held-out cases
    train_cases.txt            training cases
    centerlines_full/          unclipped centerlines, for cases whose model runs past the image

Centerline points outside the image box are removed (``centerlines/`` holds the
clipped tree). ``--train-list`` restricts the training cases to a given list.
    vmr_aorta_ct_mm.yaml       sampler overlay: TEST_CASES

The held-out test set is every case with a ``{case}.vtp`` in ``--test-dir``
(the AAA cases used in the SeqSeg/simulation paper). Everything else is train.
Test cases stay in the same folder; ``TEST_CASES`` keeps them out of sampling.

Example::

    python -m seqseg.scripts.prepare_vmr_aorta_ct \\
        --vmr /Users/me/datasets/vmr/vmr_all \\
        --test-dir /Users/me/data_papers/data_seqsegsim_gala/SeqSeg_output \\
        --out /Users/me/datasets/vmr/vmr_aorta_ct_seqseg
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import vtk
from vtk.util.numpy_support import numpy_to_vtk as n2v
from vtk.util.numpy_support import vtk_to_numpy as v2n

SCALE = 10.0  # cm -> mm
ANATOMIES = ("Aorta", "Abdominal Aorta")
RADIUS_ARRAY = "MaximumInscribedSphereRadius"


def read_poly(path: Path) -> vtk.vtkPolyData:
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(reader.GetOutput())
    return out


def write_vtp(poly: vtk.vtkPolyData, path: Path) -> None:
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(poly)
    writer.Write()


def scale_poly(poly: vtk.vtkPolyData, scale_radius: bool) -> vtk.vtkPolyData:
    pts = v2n(poly.GetPoints().GetData()).astype(np.float64) * SCALE
    new_pts = vtk.vtkPoints()
    new_pts.SetData(n2v(pts, deep=True))
    poly.SetPoints(new_pts)
    if scale_radius:
        arr = poly.GetPointData().GetArray(RADIUS_ARRAY)
        if arr is None:
            raise ValueError(f"centerline has no {RADIUS_ARRAY}")
        rad = v2n(arr).astype(np.float64) * SCALE
        new = n2v(rad, deep=True)
        new.SetName(RADIUS_ARRAY)
        poly.GetPointData().RemoveArray(RADIUS_ARRAY)
        poly.GetPointData().AddArray(new)
    return poly


def clip_to_box(poly: vtk.vtkPolyData, lo: np.ndarray, hi: np.ndarray) -> vtk.vtkPolyData:
    """Keep the runs of each line cell whose points lie inside [lo, hi]."""
    pts = v2n(poly.GetPoints().GetData())
    keep = np.all((pts >= lo) & (pts <= hi), axis=1)
    lines = vtk.vtkCellArray()
    ids = vtk.vtkIdList()
    for c in range(poly.GetNumberOfCells()):
        poly.GetCellPoints(c, ids)
        run: list[int] = []
        for k in [ids.GetId(i) for i in range(ids.GetNumberOfIds())] + [-1]:
            if k >= 0 and keep[k]:
                run.append(k)
                continue
            if len(run) >= 2:
                lines.InsertNextCell(len(run))
                for pid in run:
                    lines.InsertCellPoint(pid)
            run = []
    out = vtk.vtkPolyData()
    out.SetPoints(poly.GetPoints())
    out.SetLines(lines)
    out.GetPointData().ShallowCopy(poly.GetPointData())
    clean = vtk.vtkCleanPolyData()  # drop points no longer used by any cell
    clean.SetInputData(out)
    clean.PointMergingOff()
    clean.Update()
    res = vtk.vtkPolyData()
    res.DeepCopy(clean.GetOutput())
    return res


def scale_image(img: sitk.Image) -> sitk.Image:
    img.SetSpacing(tuple(s * SCALE for s in img.GetSpacing()))
    img.SetOrigin(tuple(o * SCALE for o in img.GetOrigin()))
    return img


def find_stem(vmr: Path, row: dict) -> str | None:
    for name in (row["Legacy Name"], row["Name"]):
        if (vmr / "images" / f"{name}.mha").is_file():
            return name
    return None


def select_cases(vmr: Path) -> list[dict]:
    """VMR aorta/abdominal-aorta CT rows with image, truth, and centerline on disk."""
    rows = []
    with open(vmr / "VMR_dataset.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["Anatomy"] not in ANATOMIES or row["Image Modality"] != "CT":
                continue
            stem = find_stem(vmr, row)
            missing = []
            if stem is None:
                missing.append("image")
            else:
                for sub, ext in (("truths", ".mha"), ("centerlines", ".vtp"), ("surfaces", ".vtp")):
                    if not (vmr / sub / f"{stem}{ext}").is_file():
                        missing.append(sub)
            rows.append({"case": stem, "vmr_name": row["Name"], "legacy_name": row["Legacy Name"],
                         "anatomy": row["Anatomy"], "disease": row["Disease"], "missing": missing})
    return rows


def package_case(vmr: Path, out: Path, case: str) -> dict:
    img = sitk.ReadImage(str(vmr / "images" / f"{case}.mha"))
    seg = sitk.ReadImage(str(vmr / "truths" / f"{case}.mha"))

    direction = np.array(img.GetDirection())
    identity = bool(np.allclose(direction, np.eye(3).ravel(), atol=1e-4))
    grid_ok = (img.GetSize() == seg.GetSize()
               and np.allclose(img.GetSpacing(), seg.GetSpacing(), rtol=1e-4)
               and np.allclose(img.GetOrigin(), seg.GetOrigin(), atol=1e-3))
    if not grid_ok:
        seg = sitk.Resample(seg, img, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    seg_arr = sitk.GetArrayFromImage(seg)
    labels = np.unique(seg_arr)
    bin_seg = sitk.GetImageFromArray((seg_arr > 0).astype(np.uint8))
    bin_seg.CopyInformation(img)

    sitk.WriteImage(scale_image(img), str(out / "images" / f"{case}.mha"), True)
    sitk.WriteImage(scale_image(bin_seg), str(out / "truths" / f"{case}.mha"), True)

    sp = np.array(img.GetSpacing())
    org = np.array(img.GetOrigin())
    ext = org + sp * (np.array(img.GetSize()) - 1)

    cl = scale_poly(read_poly(vmr / "centerlines" / f"{case}.vtp"), scale_radius=True)
    full_pts = v2n(cl.GetPoints().GetData())
    inside = float(np.mean(np.all((full_pts >= org) & (full_pts <= ext), axis=1)))
    if inside < 1.0:
        # Model runs past the scan: keep the full centerline for reference and
        # train on the part inside the image (sampler maps (p - origin) / spacing).
        write_vtp(cl, out / "centerlines_full" / f"{case}.vtp")
        cl = clip_to_box(cl, org, ext)
    write_vtp(cl, out / "centerlines" / f"{case}.vtp")
    surf = scale_poly(read_poly(vmr / "surfaces" / f"{case}.vtp"), scale_radius=False)
    write_vtp(surf, out / "surfaces" / f"{case}.vtp")

    pts = v2n(cl.GetPoints().GetData())
    # Fraction of centerline points that land on foreground.
    idx = np.round((pts - org) / sp).astype(int)
    size = np.array(img.GetSize())
    ok = np.all((idx >= 0) & (idx < size), axis=1)
    on_fg = float(np.mean(seg_arr[idx[ok, 2], idx[ok, 1], idx[ok, 0]] > 0)) if ok.any() else 0.0
    rad = v2n(cl.GetPointData().GetArray(RADIUS_ARRAY))

    return {
        "size": "x".join(map(str, img.GetSize())),
        "spacing_mm": " ".join(f"{s:.4f}" for s in sp),
        "identity_direction": "yes" if identity else "no",
        "grid_ok": "yes" if grid_ok else "resampled",
        "truth_labels": " ".join(map(str, labels.tolist())),
        "foreground_voxels": int((seg_arr > 0).sum()),
        "radius_mm_min": round(float(rad.min()), 3),
        "radius_mm_max": round(float(rad.max()), 3),
        "cl_inside_image": round(inside, 3),
        "cl_clipped": "yes" if inside < 1.0 else "no",
        "cl_points": int(len(pts)),
        "cl_on_foreground": round(on_fg, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vmr", required=True, type=Path)
    ap.add_argument("--test-dir", required=True, type=Path,
                    help="Folder whose {case}.vtp files name the held-out test cases")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--train-list", default=None, type=Path,
                    help="Text file, one case per line. Only these become train cases; "
                         "default is every non-test VMR aorta CT case with full data")
    args = ap.parse_args()

    test = sorted(p.stem for p in args.test_dir.glob("*.vtp"))
    rows = select_cases(args.vmr)
    known = {r["case"] for r in rows if r["case"] and not r["missing"]}
    train_list = None
    if args.train_list is not None:
        train_list = sorted({l.strip() for l in args.train_list.read_text().splitlines() if l.strip()})
        overlap = set(train_list) & set(test)
        if overlap:
            raise SystemExit(f"train list overlaps the test set: {sorted(overlap)}")
    unknown = [t for t in test + (train_list or []) if t not in known]
    if unknown:
        raise SystemExit(f"cases without image/truth/centerline/surface in VMR aorta CT: {unknown}")

    for sub in ("images", "truths", "centerlines", "centerlines_full", "surfaces"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)

    manifest = []
    for r in rows:
        if r["missing"]:
            print(f"skip {r['case'] or r['legacy_name']} ({r['vmr_name']}): missing {', '.join(r['missing'])}")
            continue
        if r["case"] in test:
            split = "test"
        elif train_list is None or r["case"] in train_list:
            split = "train"
        else:
            print(f"skip {r['case']} ({r['vmr_name']}): not in --train-list")
            continue
        info = package_case(args.vmr, args.out, r["case"])
        print(f"{split:5s} {r['case']}  clipped={info['cl_clipped']}", flush=True)
        manifest.append({"case": r["case"], "split": split, "vmr_name": r["vmr_name"],
                         "anatomy": r["anatomy"], "disease": r["disease"], **info})

    with open(args.out / "manifest.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    (args.out / "test_cases.txt").write_text("\n".join(test) + "\n", encoding="utf-8")
    train = sorted(m["case"] for m in manifest if m["split"] == "train")
    (args.out / "train_cases.txt").write_text("\n".join(train) + "\n", encoding="utf-8")

    n_train = sum(m["split"] == "train" for m in manifest)
    yaml_lines = [
        "# Sampler overlay for the VMR aorta CT package (millimeters).",
        f"# Built by seqseg/scripts/prepare_vmr_aorta_ct.py: {n_train} train, {len(test)} test.",
        "# Test = AAA cases from the SeqSeg simulation paper (data_seqsegsim_gala/SeqSeg_output).",
        "# Use with: seqseg train prepare --config-name <this file> --modality CT",
        "DATASET_NAME: 'other'",
        "TEST_CASES:",
        *[f"  - '{t}'" for t in test],
        "",
    ]
    (args.out / "vmr_aorta_ct_mm.yaml").write_text("\n".join(yaml_lines), encoding="utf-8")
    print(f"done: {n_train} train, {len(test)} test -> {args.out}")


if __name__ == "__main__":
    main()
