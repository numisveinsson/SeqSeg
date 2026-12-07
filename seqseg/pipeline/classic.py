"""Classic SeqSeg batch pipeline (JSON seeds or centerline-based init)."""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Mapping, Optional, Sequence

import SimpleITK as sitk

from seqseg.modules import initialization as init
from seqseg.modules import sitk_functions as sf
from seqseg.modules import vtk_functions as vf
from seqseg.modules.assembly import calc_centerline_global
from seqseg.modules.capping import cap_surface
from seqseg.modules.checkpoint import (
    checkpoint_dir,
    seeds_to_lists,
    try_save_checkpoint,
)
from seqseg.modules.simvascular import (
    write_simvascular_model,
    write_simvascular_proj,
)
from seqseg.modules.tracing import trace_centerline_from_context, TracingContext
from seqseg.pipeline.directories import create_case_directories
from seqseg.pipeline.records import (
    CaseOutputs,
    finish_case_record,
    record_case_inputs,
    record_trace_logs,
    write_run_record,
)
from seqseg.pipeline.done import (
    case_name_from_sample,
    mark_case_done,
    read_done_cases,
    skip_if_done,
)


def run_classic_batch(
    *,
    dir_output0: str,
    data_dir: str,
    dataset: str,
    dir_model_weights: str,
    fold: str,
    img_format: str,
    scale: float,
    test_name: str,
    pt_centerline: int,
    num_seeds: int,
    testing_samples: Sequence,
    directory_data: str,
    start: int,
    stop: int,
    global_config: Mapping[str, Any],
    unit: str,
    max_step_size: int,
    max_n_branches: int,
    max_n_steps_per_branch: int,
    write_samples: bool,
    take_time: bool,
    calc_global_centerline: bool,
    cap_surface_cent: bool,
    assembly_threshold: float,
    resample_spacing: Optional[Sequence[float]],
    simvascular: bool = False,
    force_cpu: bool = False,
    start_seg_path: Optional[str] = None,
    config_name: Optional[str] = None,
    start_time_global: float,
) -> None:
    """Run classic tracing for ``testing_samples[start:stop]``."""
    # The arguments, for runs/{time}_{pid}.json (first statement on purpose).
    run_params = {
        k: v for k, v in locals().items()
        if k not in ("testing_samples", "global_config")
    }
    run_params["n_samples"] = len(testing_samples)
    run_record = None
    cent_max_spacing = global_config.get("CENT_MAX_SPACING", None)
    if cent_max_spacing is not None and float(cent_max_spacing) <= 0:
        raise ValueError("CENT_MAX_SPACING must be > 0 (mm)")

    done = read_done_cases(dir_output0)
    for i, test_case in enumerate(testing_samples[start:stop]):
        case_name = case_name_from_sample(test_case)
        if skip_if_done(done, case_name):
            continue

        print(
            f"\nProcessing test case {i + start + 1} of {len(testing_samples)}: "
            f"{test_case}"
        )
        case_started = time.perf_counter()

        dir_output, dir_image, dir_seg, dir_cent, case, idx, json_file_present = (
            init.process_init(
                test_case, directory_data, dir_output0, img_format, test_name
            )
        )
        if run_record is None:
            run_record = write_run_record(
                dir_output0, "classic", run_params, global_config
            )
        outputs = CaseOutputs(dir_output, dir_output0, case, "classic", run_record)
        outputs.start()

        create_case_directories(dir_output, write_samples, simvascular=simvascular)
        # Pre-segmented tracing never loads nnU-Net, so plans.json is not
        # required. An explicit resample spacing still applies.
        model_specs = []
        if not global_config.get("SEGMENTATION"):
            model_specs = [(dir_model_weights, scale)]
        dir_image, dir_seg = sf.resample_inputs_for_case(
            dir_image,
            dir_seg,
            dir_output,
            case,
            img_format,
            model_specs,
            explicit_spacing=resample_spacing,
        )
        record_case_inputs(outputs, dir_output, dir_image, dir_seg)
        if simvascular:
            vf.write_image_as_vti(
                dir_image,
                os.path.join(dir_output, "simvascular", "Images", f"{case}.vti"),
            )
            write_simvascular_proj(os.path.join(dir_output, "simvascular"))

        potential_branches, initial_seeds = init.initialization(
            json_file_present,
            test_case,
            dir_output,
            dir_cent,
            directory_data,
            unit,
            pt_centerline,
            num_seeds,
            write_samples,
        )

        ref_image = sitk.ReadImage(dir_image)
        sf.validate_potential_branches_image_bounds(
            ref_image, potential_branches, case=case, image_path=dir_image
        )

        start_seg = None
        if start_seg_path:
            start_seg = sf.load_start_segmentation(start_seg_path, ref_image)

        if not global_config["DEBUG"]:
            sys.stdout = open(outputs.record("log", dir_output + "/out.txt"), "w")
        else:
            print("\nStart tracking with debug mode on")

        if json_file_present:
            print("\nWe got seed point from json file")
        else:
            print("\nWe did not get seed point from json file")
        print(test_case)
        print(f"Number of initial points: {len(potential_branches)}")
        print(f"Time is: {time.time() - start_time_global:.2f} sec")

        ctx = TracingContext(
            output_folder=dir_output,
            image_file=dir_image,
            case=case,
            model_folder=dir_model_weights,
            fold=fold,
            potential_branches=potential_branches,
            max_step_size=max_step_size,
            max_n_branches=max_n_branches,
            max_n_steps_per_branch=max_n_steps_per_branch,
            global_config=global_config,
            unit=unit,
            scale=scale,
            seg_file=dir_seg,
            start_seg=start_seg,
            write_samples=write_samples,
            simvascular=simvascular,
            force_cpu=force_cpu,
            save_resume_state=True,
        )
        tr = trace_centerline_from_context(ctx)

        manifest = {
            "pipeline": "classic",
            "case": case,
            "idx": idx,
            "test_name": test_name,
            "image_file": os.path.abspath(dir_image),
            "seg_file": os.path.abspath(dir_seg) if dir_seg else None,
            "model_folder": os.path.abspath(dir_model_weights),
            "fold": fold,
            "config_name": config_name,
            "unit": unit,
            "scale": scale,
            "write_samples": bool(write_samples),
            "simvascular": bool(simvascular),
            "force_cpu": bool(force_cpu),
            "calc_global_centerline": bool(calc_global_centerline),
            "cap_surface_cent": bool(cap_surface_cent),
            "assembly_threshold": assembly_threshold,
            "max_n_steps": max_step_size,
            "max_n_branches": max_n_branches,
            "max_n_steps_per_branch": max_n_steps_per_branch,
            "initial_seeds": seeds_to_lists(initial_seeds),
        }
        try_save_checkpoint(dir_output, tr, manifest, global_config, start_seg)
        if os.path.isdir(checkpoint_dir(dir_output)):
            outputs.record("checkpoint", checkpoint_dir(dir_output))
        record_trace_logs(outputs, dir_output)

        finish_classic_case(
            tr,
            case=case,
            idx=idx,
            test_name=test_name,
            dir_output=dir_output,
            dir_output0=dir_output0,
            start_seg=start_seg,
            initial_seeds=initial_seeds,
            global_config=global_config,
            unit=unit,
            write_samples=write_samples,
            take_time=take_time,
            calc_global_centerline=calc_global_centerline,
            cap_surface_cent=cap_surface_cent,
            assembly_threshold=assembly_threshold,
            simvascular=simvascular,
            start_time_global=start_time_global,
            outputs=outputs,
        )
        finish_case_record(outputs, "done", tr=tr, params=manifest)
        mark_case_done(
            dir_output0,
            done,
            case_name,
            seconds=time.perf_counter() - case_started,
        )

        if not global_config["DEBUG"]:
            sys.stdout.close()
            sys.stdout = sys.__stdout__


def finish_classic_case(
    tr,
    *,
    case: str,
    idx,
    test_name: str,
    dir_output: str,
    dir_output0: str,
    start_seg: Optional[sitk.Image],
    initial_seeds: Sequence,
    global_config: Mapping[str, Any],
    unit: str,
    write_samples: bool,
    take_time: bool,
    calc_global_centerline: bool,
    cap_surface_cent: bool,
    assembly_threshold: float,
    simvascular: bool,
    start_time_global: float,
    outputs: Optional[CaseOutputs] = None,
) -> None:
    """Write segmentation, surfaces, and centerlines for one traced case.

    Each product written is noted in ``outputs`` (``case.json``).
    """
    rec = outputs.record if outputs is not None else (lambda _kind, path: path)
    cent_max_spacing = global_config.get("CENT_MAX_SPACING", None)
    centerlines = tr.centerlines
    surfaces = tr.surfaces
    points = tr.points
    inside_pts = tr.inside_pts
    assembly_obj = tr.assembly
    vessel_tree = tr.vessel_tree
    n_steps_taken = tr.n_steps_taken

    print(
        "\nTotal calculation time is:"
        + f"{((time.time() - start_time_global) / 60):.2f} min\n"
    )

    if take_time:
        vessel_tree.time_analysis()

    if global_config["TREE_ANALYSIS"]:
        vessel_tree.create_tree_polydata_v1(dir_output)
        vessel_tree.create_tree_polydata_v2(dir_output)
        vessel_tree.plot_radius_distribution(dir_output)

    assembly = assembly_obj.assembly
    if start_seg is not None:
        assembly = sf.merge_probability_with_start(assembly, start_seg)
    n_udpates = None
    if write_samples:
        n_udpates = assembly_obj.get_n_updates_image()

    if cent_max_spacing is not None:
        target_spacing = sf.capped_target_spacing(
            assembly.GetSpacing(), cent_max_spacing, unit
        )
        if target_spacing is not None:
            fitted = sf.fit_spacing_to_max_voxels(
                assembly.GetSize(),
                assembly.GetSpacing(),
                target_spacing,
            )
            if fitted is None:
                print(
                    "Skipping assembly upsample: even a coarsened grid "
                    f"would exceed {sf.DEFAULT_MAX_RESAMPLE_VOXELS:,} voxels"
                )
            else:
                if any(
                    abs(a - b) > 1e-12
                    for a, b in zip(fitted, target_spacing)
                ):
                    print(
                        "Relaxed assembly spacing from "
                        f"{target_spacing} to {fitted} to stay <= "
                        f"{sf.DEFAULT_MAX_RESAMPLE_VOXELS:,} voxels"
                    )
                target_spacing = fitted
                print(
                    f"Resampling final assembly to spacing <= "
                    f"{float(cent_max_spacing)} mm: {target_spacing}"
                )
                assembly = sf.resample_to_spacing(
                    assembly, target_spacing, is_label=False
                )
                if write_samples:
                    n_udpates = sf.resample_to_spacing(
                        n_udpates, target_spacing, is_label=True
                    )

    assembly_binary = sitk.BinaryThreshold(
        assembly,
        lowerThreshold=assembly_threshold,
        upperThreshold=1,
    )

    sitk.WriteImage(
        assembly_binary,
        rec("segmentation_raw", dir_output + "/" + case + "_binary_seg_"
            + test_name + "_" + str(idx) + ".mha"), True,
    )
    if write_samples:
        sitk.WriteImage(
            assembly,
            rec("probability", dir_output + "/" + case + "_prob_seg_" + test_name
                + "_" + str(idx) + ".mha"), True,
        )
        sitk.WriteImage(
            n_udpates,
            rec("n_updates", dir_output + "/" + case + "_n_updates_" + test_name
                + "_" + str(idx) + ".mha"), True,
        )

    assembly_obj.calc_ratio_updates()

    assembly_binary = sf.keep_component_seeds(assembly_binary, initial_seeds)
    if start_seg is not None:
        assembly_binary = sf.merge_binary_with_start(
            assembly_binary, start_seg, threshold=assembly_threshold
        )

    sitk.WriteImage(
        assembly_binary,
        rec("segmentation", dir_output0
            + "/"
            + case
            + "_segmentation_"
            + test_name
            + "_"
            + str(n_steps_taken)
            + "_steps"
            + ".mha"), True,
    )

    assembly_surface = vf.evaluate_surface(assembly_binary, 1)

    vf.write_vtk_polydata(
        assembly_surface,
        rec("surface_nonsmooth", dir_output + "/" + case + "_surface_mesh_nonsmooth_"
            + test_name + "_" + str(n_steps_taken) + "_steps" + ".vtp"),
    )

    surface_smooth = vf.taubin_smooth_polydata(
        assembly_surface, it=75, mu1=0.5, mu2=0.51
    )
    surface_smooth = vf.compute_polydata_normals(surface_smooth)
    vf.write_vtk_polydata(
        surface_smooth,
        rec("surface", dir_output0 + "/" + case + "_surface_mesh_" + test_name + "_"
            + str(n_steps_taken) + "_steps" + ".vtp"),
    )
    if simvascular:
        write_simvascular_model(
            surface_smooth,
            os.path.join(dir_output, "simvascular"),
            case,
        )

    if len(centerlines) > 0:
        final_surface = vf.appendPolyData(surfaces)
        final_centerline = vf.appendPolyData(centerlines)
        final_points = vf.appendPolyData(points)

        vf.write_vtk_polydata(
            final_surface,
            rec("step_surfaces", dir_output + "/all_" + case + "_" + test_name + "_"
                + str(idx) + "_" + str(n_steps_taken) + "_surfaces.vtp"),
        )
        vf.write_vtk_polydata(
            final_centerline,
            rec("step_centerlines", dir_output + "/all_" + case + "_" + test_name + "_"
                + str(idx) + "_" + str(n_steps_taken) + "_centerlines.vtp"),
        )
        vf.write_vtk_polydata(
            final_points,
            rec("step_points", dir_output + "/all_" + case + "_" + test_name + "_"
                + str(idx) + "_" + str(n_steps_taken) + "_points.vtp"),
        )

    if calc_global_centerline:
        global_centerline, targets, success = calc_centerline_global(
            assembly_binary,
            initial_seeds,
            nr_seeds=len(initial_seeds),
            merge_method=global_config.get("CENTERLINE_MERGE_METHOD", "clean"),
        )
        if outputs is not None:
            outputs.note(centerline={"success": bool(success),
                                     "n_targets": len(targets)})

        if success or len(targets) > 0:
            vf.write_vtk_polydata(
                global_centerline,
                rec("centerline", dir_output0 + "/" + case + "_centerline_"
                    + test_name + "_" + str(n_steps_taken) + "_steps" + ".vtp"),
            )

            targets_pd = vf.points2polydata([target.tolist() for target in targets])
            vf.write_vtk_polydata(
                targets_pd,
                rec("centerline_targets", dir_output + "/" + case + "_" + test_name
                    + "_" + str(idx) + "_" + str(n_steps_taken) + "_targets.vtp"),
            )

            if cap_surface_cent:
                capped_surface, capped_seg = cap_surface(
                    pred_surface=assembly_surface,
                    centerline=global_centerline,
                    pred_seg=assembly_binary,
                    file_name=case,
                    outdir=dir_output,
                    targets=targets,
                )

                vf.write_vtk_polydata(
                    capped_surface,
                    rec("capped_surface", dir_output + "/" + case + "_" + test_name
                        + "_" + str(idx) + "_" + str(n_steps_taken)
                        + "_capped_surface.vtp"),
                )
                sitk.WriteImage(
                    capped_seg,
                    rec("capped_segmentation", dir_output + "/" + case + "_"
                        + test_name + "_" + str(n_steps_taken) + "_capped_seg.mha"),
                    True,
                )

    if global_config["PREVENT_RETRACE"]:
        if len(inside_pts) > 0:
            final_inside_pts = vf.appendPolyData(inside_pts)
            vf.write_vtk_polydata(
                final_inside_pts,
                rec("inside_points", dir_output + "/final_" + case + "_" + test_name
                    + "_" + str(idx) + "_" + str(n_steps_taken)
                    + "_inside_points.vtp"),
            )
