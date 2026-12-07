"""Sweep + SeqSeg (seqseg_plus) batch pipeline."""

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
from seqseg.modules.datasets import get_testing_samples
from seqseg.modules.simvascular import (
    write_simvascular_model,
    write_simvascular_proj,
)
from seqseg.modules.sweep import run_global_segmentation
from seqseg.modules.fast_predict import predict_options_from_config
from seqseg.modules.tracing import TracingContext, trace_centerline_from_context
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


def run_plus_batch(
    *,
    dir_output0: str,
    data_dir: str,
    seqseg_dataset: str,
    dir_model_weights_seqseg: str,
    seqseg_fold: str,
    seqseg_test_name: str,
    seqseg_scale: float,
    dir_model_weights_global: Optional[str] = None,
    global_fold: str,
    global_scale: float,
    img_format: str,
    unit: str,
    max_step_size: int,
    max_n_branches: int,
    max_n_steps_per_branch: int,
    write_samples: bool,
    take_time: bool,
    calc_global_centerline: bool,
    cap_surface_cent: bool,
    assembly_threshold: float,
    num_seeds: int,
    resample_spacing: Optional[Sequence[float]],
    global_config: Mapping[str, Any],
    start: int,
    stop: int,
    simvascular: bool = False,
    force_cpu: bool = False,
    start_seg_path: Optional[str] = None,
    global_seg_dir: Optional[str] = None,
    config_name: Optional[str] = None,
    start_time_global: float,
) -> None:
    # The arguments, for runs/{time}_{pid}.json (first statement on purpose).
    run_params = {k: v for k, v in locals().items() if k != "global_config"}
    run_record = None
    if not global_seg_dir and not dir_model_weights_global:
        raise ValueError(
            "Global model weights or global_seg_dir is required"
        )
    testing_samples, directory_data = get_testing_samples(seqseg_dataset, data_dir)
    cent_max_spacing = global_config.get("CENT_MAX_SPACING", None)
    if cent_max_spacing is not None and float(cent_max_spacing) <= 0:
        raise ValueError("CENT_MAX_SPACING must be > 0 (mm)")

    done = read_done_cases(dir_output0)
    for test_case in testing_samples[start:stop]:
        case_name = case_name_from_sample(test_case)
        if skip_if_done(done, case_name):
            continue

        print(f"\n{test_case}\n")
        case_started = time.perf_counter()

        dir_output, dir_image, dir_seg, dir_cent, case, idx, json_file_present = (
            init.process_init(
                test_case, directory_data, dir_output0, img_format, seqseg_test_name
            )
        )
        if run_record is None:
            run_record = write_run_record(
                dir_output0, "plus", run_params, global_config
            )
        outputs = CaseOutputs(dir_output, dir_output0, case, "plus", run_record)
        outputs.start()

        # SEGMENTATION skips the local nnU-Net predictor. The global model
        # is still included when this run predicts the sweep from weights.
        model_specs = []
        if not global_config.get("SEGMENTATION"):
            model_specs.append((dir_model_weights_seqseg, seqseg_scale))
        if dir_model_weights_global:
            model_specs.append((dir_model_weights_global, global_scale))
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

        if global_seg_dir:
            ref_image_for_seg = sitk.ReadImage(dir_image)
            binary_path, probability_path = sf.resolve_global_seg_files(
                global_seg_dir, case, img_format
            )
            pred_sweep, prob_pred_sweep = sf.load_global_segmentation(
                binary_path, probability_path, ref_image_for_seg
            )
            write_probability = probability_path is not None
        else:
            existing_sweep = sf.resolve_existing_sweep_seg(
                dir_output, case, dir_output0
            )
            if existing_sweep:
                binary_path, probability_path = existing_sweep
                print(
                    "Existing global segmentation found; "
                    f"skipping prediction:\n  {binary_path}"
                )
                ref_image_for_seg = sitk.ReadImage(dir_image)
                pred_sweep, prob_pred_sweep = sf.load_global_segmentation(
                    binary_path, probability_path, ref_image_for_seg
                )
                write_probability = probability_path is not None
            else:
                pred_sweep, prob_pred_sweep = run_global_segmentation(
                    dir_image=dir_image,
                    model_folder=dir_model_weights_global,
                    fold=global_fold,
                    scale=global_scale,
                    force_cpu=force_cpu,
                    predict_options=predict_options_from_config(global_config),
                )
                write_probability = True
        create_case_directories(dir_output, write_samples, simvascular=simvascular)
        sitk.WriteImage(
            pred_sweep,
            outputs.record("sweep_segmentation", dir_output + case + "_sweep_seg.mha"),
            True,
        )
        if write_probability:
            sitk.WriteImage(
                prob_pred_sweep,
                outputs.record("sweep_probability",
                               dir_output + case + "_sweep_probability.mha"),
                True,
            )
        if global_seg_dir:
            outputs.note(sweep_source=os.path.abspath(binary_path))
        sweep_surface = vf.evaluate_surface(pred_sweep, 1)
        vf.write_vtk_polydata(
            sweep_surface,
            outputs.record("sweep_surface_nonsmooth",
                           dir_output + case + "_sweep_surface_nonsmooth.vtp"),
        )
        sweep_surface_smooth = vf.taubin_smooth_polydata(
            sweep_surface, it=75, mu1=0.5, mu2=0.51
        )
        sweep_surface_smooth = vf.compute_polydata_normals(sweep_surface_smooth)
        vf.write_vtk_polydata(
            sweep_surface_smooth,
            outputs.record("sweep_surface", dir_output + case + "_sweep_surface.vtp"),
        )
        if simvascular:
            vf.write_image_as_vti(
                dir_image,
                os.path.join(dir_output, "simvascular", "Images", f"{case}.vti"),
            )
            write_simvascular_proj(os.path.join(dir_output, "simvascular"))

        potential_branches, initial_seeds, sweep_centerline = init.initialize_from_seg(
            pred_sweep,
            dir_output,
            num_seeds=num_seeds,
            return_centerline=True,
        )
        if sweep_centerline is not None:
            vf.write_vtk_polydata(
                sweep_centerline,
                outputs.record("sweep_centerline",
                               dir_output + case + "_sweep_centerline.vtp"),
            )
        else:
            print("Sweep centerline extraction failed in initialization")

        ref_image = sitk.ReadImage(dir_image)
        sf.validate_potential_branches_image_bounds(
            ref_image, potential_branches, case=case, image_path=dir_image
        )

        user_start_seg = None
        if start_seg_path:
            user_start_seg = sf.load_start_segmentation(start_seg_path, ref_image)
            sweep_prob = sf.as_probability_image(prob_pred_sweep)
            if not sf.geometry_matches(sweep_prob, ref_image):
                sweep_prob = sf.resample_to_reference(
                    sweep_prob, ref_image, is_label=False
                )
            start_seg = sf.merge_probability_with_start(sweep_prob, user_start_seg)
        else:
            start_seg = prob_pred_sweep

        if not global_config.get("DEBUG", False):
            sys.stdout = open(outputs.record("log", dir_output + "/out.txt"), "w")
        else:
            print("Start tracing with debug mode on")

        print(test_case)
        print(f"Initial points: {potential_branches}")
        print(f"Time is: {time.time()}")

        ctx = TracingContext(
            output_folder=dir_output,
            image_file=dir_image,
            case=case,
            model_folder=dir_model_weights_seqseg,
            fold=seqseg_fold,
            potential_branches=potential_branches,
            max_step_size=max_step_size,
            max_n_branches=max_n_branches,
            max_n_steps_per_branch=max_n_steps_per_branch,
            global_config=global_config,
            unit=unit,
            scale=seqseg_scale,
            seg_file=dir_seg,
            start_seg=start_seg,
            write_samples=write_samples,
            simvascular=simvascular,
            force_cpu=force_cpu,
            save_resume_state=True,
        )
        tr = trace_centerline_from_context(ctx)

        manifest = {
            "pipeline": "plus",
            "case": case,
            "idx": idx,
            "test_name": seqseg_test_name,
            "image_file": os.path.abspath(dir_image),
            "seg_file": os.path.abspath(dir_seg) if dir_seg else None,
            "model_folder": os.path.abspath(dir_model_weights_seqseg),
            "fold": seqseg_fold,
            "config_name": config_name,
            "unit": unit,
            "scale": seqseg_scale,
            "write_samples": bool(write_samples),
            "simvascular": bool(simvascular),
            "force_cpu": bool(force_cpu),
            "calc_global_centerline": bool(calc_global_centerline),
            "cap_surface_cent": bool(cap_surface_cent),
            "assembly_threshold": assembly_threshold,
            "num_seeds": num_seeds,
            "max_n_steps": max_step_size,
            "max_n_branches": max_n_branches,
            "max_n_steps_per_branch": max_n_steps_per_branch,
            "initial_seeds": seeds_to_lists(initial_seeds),
        }
        try_save_checkpoint(dir_output, tr, manifest, global_config, user_start_seg)
        if os.path.isdir(checkpoint_dir(dir_output)):
            outputs.record("checkpoint", checkpoint_dir(dir_output))
        record_trace_logs(outputs, dir_output)

        finish_plus_case(
            tr,
            case=case,
            idx=idx,
            seqseg_test_name=seqseg_test_name,
            dir_output=dir_output,
            dir_output0=dir_output0,
            user_start_seg=user_start_seg,
            initial_seeds=initial_seeds,
            num_seeds=num_seeds,
            global_config=global_config,
            unit=unit,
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

        if not global_config.get("DEBUG", False):
            sys.stdout.close()
            sys.stdout = sys.__stdout__


def finish_plus_case(
    tr,
    *,
    case: str,
    idx,
    seqseg_test_name: str,
    dir_output: str,
    dir_output0: str,
    user_start_seg: Optional[sitk.Image],
    initial_seeds: Sequence,
    num_seeds: int,
    global_config: Mapping[str, Any],
    unit: str,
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
        + str((time.time() - start_time_global) / 60) + " min\n"
    )

    if take_time:
        vessel_tree.time_analysis()

    if global_config.get("TREE_ANALYSIS", False):
        vessel_tree.create_tree_polydata_v1(dir_output)
        vessel_tree.create_tree_polydata_v2(dir_output)
        vessel_tree.plot_radius_distribution(dir_output)

    assembly_org = assembly_obj.assembly
    print(
        "\nTotal calculation time is:"
        + str((time.time() - start_time_global) / 60) + " min\n"
    )

    assembly = assembly_org
    if user_start_seg is not None:
        assembly = sf.merge_probability_with_start(assembly, user_start_seg)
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

    assembly_binary = sitk.BinaryThreshold(
        assembly,
        lowerThreshold=assembly_threshold,
        upperThreshold=1,
    )
    sitk.WriteImage(
        assembly_binary,
        rec("segmentation_raw", dir_output + "/" + case + "_raw_seg_"
            + seqseg_test_name + "_" + str(idx) + ".mha"), True,
    )

    assembly_binary = sf.keep_component_seeds(assembly_binary, initial_seeds)
    if user_start_seg is not None:
        assembly_binary = sf.merge_binary_with_start(
            assembly_binary, user_start_seg, threshold=assembly_threshold
        )
    sitk.WriteImage(
        assembly_binary,
        rec("segmentation", dir_output0 + "/" + case + "_segmentation_"
            + str(n_steps_taken) + "_steps.mha"), True,
    )

    assembly_surface = vf.evaluate_surface(assembly_binary, 1)
    vf.write_vtk_polydata(
        assembly_surface,
        rec("surface_nonsmooth", dir_output + "/" + case + "_surface_"
            + str(n_steps_taken) + "_steps.vtp"),
    )
    surface_smooth = vf.smooth_polydata(assembly_surface)
    vf.write_vtk_polydata(
        surface_smooth,
        rec("surface", dir_output0 + "/" + case + "_surface_"
            + str(n_steps_taken) + "_steps.vtp"),
    )
    if simvascular:
        write_simvascular_model(
            surface_smooth,
            os.path.join(dir_output, "simvascular"),
            case,
        )

    final_surface = vf.appendPolyData(surfaces)
    final_centerline = vf.appendPolyData(centerlines)
    final_points = vf.appendPolyData(points)

    vf.write_vtk_polydata(
        final_surface,
        rec("step_surfaces", dir_output + "/all_" + case + "_" + seqseg_test_name + "_"
            + str(idx) + "_" + str(n_steps_taken) + "_surfaces.vtp"),
    )
    vf.write_vtk_polydata(
        final_centerline,
        rec("step_centerlines", dir_output + "/all_" + case + "_" + seqseg_test_name + "_"
            + str(idx) + "_" + str(n_steps_taken) + "_centerlines.vtp"),
    )
    vf.write_vtk_polydata(
        final_points,
        rec("step_points", dir_output + "/all_" + case + "_" + seqseg_test_name + "_"
            + str(idx) + "_" + str(n_steps_taken) + "_points.vtp"),
    )

    if calc_global_centerline:
        global_centerline, targets, success = calc_centerline_global(
            assembly_binary,
            initial_seeds,
            nr_seeds=num_seeds,
            merge_method=global_config.get("CENTERLINE_MERGE_METHOD", "clean"),
        )
        if outputs is not None:
            outputs.note(centerline={"success": bool(success),
                                     "n_targets": len(targets)})
        if success:
            vf.write_vtk_polydata(
                global_centerline,
                rec("centerline", dir_output0 + "/" + case + "_centerline_"
                    + str(n_steps_taken) + "_steps.vtp"),
            )
            targets_pd = vf.points2polydata(
                [target.tolist() for target in targets]
            )
            vf.write_vtk_polydata(
                targets_pd,
                rec("centerline_targets", dir_output + "/" + case + "_"
                    + seqseg_test_name + "_" + str(idx) + "_" + str(n_steps_taken)
                    + "_targets.vtp"),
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
                    rec("capped_surface", dir_output + "/" + case + "_"
                        + seqseg_test_name + "_" + str(idx) + "_" + str(n_steps_taken)
                        + "_capped_surface.vtp"),
                )
                sitk.WriteImage(
                    capped_seg,
                    rec("capped_segmentation", dir_output + "/" + case + "_"
                        + str(n_steps_taken) + "_capped_seg.mha"), True,
                )

    if global_config.get("PREVENT_RETRACE", False):
        final_inside_pts = vf.appendPolyData(inside_pts)
        vf.write_vtk_polydata(
            final_inside_pts,
            rec("inside_points", dir_output + "/final_" + case + "_" + seqseg_test_name
                + "_" + str(idx) + "_" + str(n_steps_taken) + "_inside_points.vtp"),
        )
