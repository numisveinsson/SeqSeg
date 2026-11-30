import sys
import os
import numpy as np
import SimpleITK as sitk

# sys.path.insert(0, './')
from seqseg.modules.vtk_functions import write_geo, points2polydata
from seqseg.modules.tracing_functions import (get_seed,
                                              get_largest_radius_seed,
                                              get_equally_spaced_radius_seeds)
from seqseg.modules.assembly import create_step_dict
from seqseg.modules.datasets import get_directories, normalize_dataset_root
from seqseg.modules.centerline import calc_multi_component_centerlines
from seqseg.modules.sitk_functions import clamp_point_to_grid


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))

# Largest disconnected bodies in the global mask used to place tracing seeds.
# Bodies under 100 voxels are speckle on the sweep masks and are left out.
MAX_INIT_COMPONENTS = 5
MIN_INIT_COMPONENT_VOXELS = 100


def case_output_directory(dir_output0, name):
    """Return ``dir_output0/name/``.

    Callers append relative names onto this string, so the trailing separator
    is always there. ``dir_output0`` may or may not already end with one.
    """
    return os.path.join(os.fspath(dir_output0), name, "")


def process_init(test_case, directory_data, dir_output0, img_format, test):

    root = normalize_dataset_root(directory_data)
    path = os.path.join(root, "seeds.json")
    json_file_present = os.path.isfile(path)

    dir_seg = os.path.isdir(os.path.join(root, "truths"))

    if json_file_present:
        # Information
        i = 0
        case = test_case['name']
        dir_image, dir_seg, dir_cent, _ = get_directories(
            root, case, img_format, dir_seg
        )
        dir_output = case_output_directory(dir_output0, f"{test}_{case}")

    else:
        # Information
        case = test_case[0]
        i = test_case[1]

        print(test_case)

        # dir_image, dir_seg, dir_cent, _ = vmr_directories(directory_data,
        #                                                   case,
        #                                                   dir_seg)
        dir_image, dir_seg, dir_cent, _ = get_directories(
            root, case, img_format, dir_seg
        )
        dir_output = case_output_directory(
            dir_output0, f"{test}_{case}_{i}"
        )

    return dir_output, dir_image, dir_seg, dir_cent, case, i, json_file_present


def initialization(json_file_present, test_case, dir_output, dir_cent,
                   dir_data, unit='mm', pt_centerline=50, num_seeds=1,
                   write_samples=False):

    if json_file_present:
        potential_branches, initial_seeds = initialize_json(test_case,
                                                            dir_output,
                                                            dir_cent,
                                                            dir_data,
                                                            unit,
                                                            write_samples)
    else:
        if_largest_radius=True
        potential_branches, initial_seeds = initialize_cent(test_case,
                                                            dir_output,
                                                            dir_cent,
                                                            if_largest_radius=if_largest_radius,
                                                            pt_centerline=pt_centerline,
                                                            num_seeds=num_seeds,
                                                            write_samples=write_samples)

    return potential_branches, initial_seeds


def initialize_json(test_case, dir_output, dir_cent, dir_data, unit,
                    write_samples=False):
    """
    Initialize the potential branches and initial seeds for the
    segmentation process, based on the json file
    """
    initial_seeds = []
    # Seed points
    potential_branches = []

    if not test_case['seeds']:
        if test_case['cardiac_mesh']:
            print("Cardiac mesh given, getting seed from aortic root")
            (old_seed,
             old_radius,
             initial_seed,
             initial_radius) = get_seeds_cardiac_mesh(dir_data,
                                                      test_case['name'],
                                                      unit)
        else:
            print("""No seed given,
                  trying to get one from centerline ground truth""")
            old_seed, old_radius = get_seed(dir_cent, 0, 150)
            initial_seed, initial_radius = get_seed(dir_cent, 0, 160)
            print(f"Seed found from centerline, took point nr {160}!")

        init_step = create_step_dict(old_seed, old_radius, initial_seed,
                                     initial_radius, 0)
        init_step['connection'] = [0, 0]
        print(f"Old seed: {old_seed}, {old_radius}")
        print(f"Initial seed: {initial_seed}, {initial_radius} ")
        initial_seeds.append(initial_seed)
        potential_branches = [init_step]
        if write_samples:
            write_geo(dir_output + 'points/0_seed_point.vtp',
                      points2polydata([old_seed.tolist()]))
            write_geo(dir_output + 'points/1_seed_point.vtp',
                      points2polydata([initial_seed.tolist()]))
    else:
        for seed in test_case['seeds']:
            step = create_step_dict(np.array(seed[0]),
                                    seed[2],
                                    np.array(seed[1]),
                                    seed[2], 0)
            step['connection'] = [0, 0]
            step['init_seed'] = True
            potential_branches.append(step)
            initial_seeds.append(np.array(seed[1]))
            if write_samples:
                write_geo(dir_output +
                          'points/'+str(test_case['seeds'].index(seed)) +
                          '_oldseed_point.vtp', points2polydata([seed[0]]))

    return potential_branches, initial_seeds


def initialize_cent(test_case, dir_output, dir_cent, if_largest_radius=True,
                    pt_centerline=0, num_seeds=1, write_samples=False):

    # Information
    if if_largest_radius:
        print("Getting seed from longest centerline where the radius is largest")
        (old_seeds, old_radiuss,
         initial_seeds, initial_radiuss) = get_largest_radius_seed(
                dir_cent, pt_centerline, num_seeds)
    else:
        i = test_case[1]
        id_old = test_case[2]
        id_current = test_case[3]

        # Get inital seed point + radius
        old_seed, old_radius = get_seed(dir_cent, i, id_old)
        print(old_seed)
        initial_seed, initial_radius = get_seed(dir_cent, i, id_current)
        initial_seeds = [initial_seed]
        old_seeds = [old_seed]
        old_radiuss = [old_radius]
        initial_radiuss = [initial_radius]

    if write_samples:
        for i in range(len(old_seeds)):
            old_seed = old_seeds[i]
            initial_seed = initial_seeds[i]
            write_geo(dir_output + 'points/0_seed_point.vtp',
                      points2polydata([old_seed.tolist()]))
            write_geo(dir_output + 'points/1_seed_point.vtp',
                      points2polydata([initial_seed.tolist()]))

    potential_branches = create_pots(len(old_seeds), old_seeds, old_radiuss,
                                     initial_seeds, initial_radiuss)

    return potential_branches, initial_seeds


def create_pots(num_seeds, old_seeds, old_radiuss,
                initial_seeds, initial_radiuss):

    potential_branches = []
    for i in range(num_seeds):
        init_step = create_step_dict(old_seeds[i], old_radiuss[i],
                                     initial_seeds[i], initial_radiuss[i], 0)
        init_step['connection'] = [0, 0]
        init_step['init_seed'] = True
        potential_branches.append(init_step)

    return potential_branches


def get_seeds_cardiac_mesh(mesh_dir, name, unit):
    """
    Get testing samples from cardiac meshes
    """
    import os
    from .vtk_functions import process_cardiac_mesh, write_normals_centers

    # radius estimate
    if unit == 'mm':
        radius_est = 13
    elif unit == 'cm':
        radius_est = 1.3

    # list_meshes = os.listdir(mesh_dir)
    mesh_root = normalize_dataset_root(mesh_dir)
    mesh_dir = os.path.join(mesh_root, "cardiac_meshes")

    # Scale is 1 (assume same unit for image and mesh)
    (region_8_center,
     region_8_normal,
     region_3_center) = process_cardiac_mesh(
         os.path.join(mesh_dir, name+'.vtp'), scale=1
         )

    write_normals_centers(mesh_dir, region_8_center,
                          region_8_normal, region_3_center)

    # old_seed, old_radius, initial_seed, initial_radius

    return (region_8_center,
            radius_est,
            region_8_center+1.5*radius_est*region_8_normal,
            radius_est)


def clamp_seed_pairs_to_grid(image, old_seeds, old_radiuss,
                             initial_seeds, initial_radiuss):
    """Put centerline seed pairs on the image grid, dropping any that are far off.

    A component touching a face of the grid gives centerline points up to
    half a voxel outside the voxel centers. Those are clamped onto the grid
    (clamp_point_to_grid). A pair with either point more than one voxel off
    is dropped with a warning. Returns the four lists, filtered.
    """
    out = ([], [], [], [])
    for old, old_r, ini, ini_r in zip(old_seeds, old_radiuss,
                                      initial_seeds, initial_radiuss):
        old_c = clamp_point_to_grid(image, old)
        ini_c = clamp_point_to_grid(image, ini)
        if old_c is None or ini_c is None:
            print(f"Warning: dropping seed pair outside the image grid "
                  f"(old point {tuple(np.round(old, 4))}, "
                  f"initial point {tuple(np.round(ini, 4))})")
            continue
        out[0].append(np.asarray(old_c, dtype=float))
        out[1].append(old_r)
        out[2].append(np.asarray(ini_c, dtype=float))
        out[3].append(ini_r)
    return out


def _component_label_at(labels_np, image, point):
    """Component label at a physical point, or 0 if off the mask or grid.

    A centerline point on the lumen edge can round onto a background voxel,
    so the 3x3x3 neighbourhood is searched when the voxel itself is 0.
    """
    idx = image.TransformPhysicalPointToIndex([float(v) for v in point])
    size = labels_np.shape  # (x, y, z)
    if not all(0 <= idx[d] < size[d] for d in range(3)):
        return 0
    label = int(labels_np[idx[0], idx[1], idx[2]])
    if label:
        return label
    window = labels_np[max(0, idx[0] - 1):idx[0] + 2,
                       max(0, idx[1] - 1):idx[1] + 2,
                       max(0, idx[2] - 1):idx[2] + 2]
    nonzero = window[window > 0]
    return int(np.bincount(nonzero).argmax()) if nonzero.size else 0


def find_unseeded_components(segmentation, component_starts, seed_points):
    """Components that were traced but got no tracing seed.

    Parameters
    ----------
    segmentation : sitk.Image
        Mask the centerlines were extracted from.
    component_starts : list of np.ndarray
        One physical start point per traced component, in tracing order.
    seed_points : list of np.ndarray
        Physical seed points (old and initial) placed on the centerline.

    Returns
    -------
    list of (int, int)
        ``(component number, voxel count)`` for each traced component with
        no seed in it. Component numbers start at 1, in tracing order.
    """
    if not component_starts:
        return []
    mask = sitk.Cast(sitk.NotEqual(segmentation, 0), sitk.sitkUInt8)
    labels = sitk.ConnectedComponent(mask, True)
    labels_np = sitk.GetArrayViewFromImage(labels).transpose(2, 1, 0)
    seeded = {_component_label_at(labels_np, labels, p) for p in seed_points}
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(labels)
    missing = []
    for k, start in enumerate(component_starts, start=1):
        label = _component_label_at(labels_np, labels, start)
        if label and label not in seeded:
            missing.append((k, int(stats.GetNumberOfPixels(label))))
    return missing


def initialize_from_seg(segmentation,
                        dir_output,
                        num_seeds=3,
                        write_samples=False,
                        return_centerline=False,
                        verbose=False):
    """
    Initialize the potential branches and initial seeds for the
    segmentation process, based on the segmentation

    Parameters
    ----------
    segmentation : sitk.Image
        Segmentation image, binary
    dir_output : str
        Output directory
    num_seeds : int
        Number of seeds
    write_samples : bool
        Write samples
    verbose : bool
        Print the multi-component centerline trace. The component, branch,
        seeds-per-branch, and failed-branch summary is printed either way.

    Returns
    -------
    potential_branches : list
        List of potential branches
    initial_seeds : list
        List of initial seeds
    """
    # Seed points
    initial_seeds = []
    potential_branches = []
    extracted_centerline = None

    # Trace the largest disconnected bodies, up to five, skipping speckle.
    centerline, success_info = calc_multi_component_centerlines(
        segmentation,
        nr_seeds=MAX_INIT_COMPONENTS,
        min_component_voxels=MIN_INIT_COMPONENT_VOXELS,
        out_dir=dir_output,
        write_files=write_samples,
        move_target_if_fail=False,
        relax_factor=1,
        verbose=verbose,
        return_failed=False,
    )
    n_components = len(success_info.get('seeds_used', []))
    n_positions = max(1, num_seeds)
    n_branches = 0
    n_failed = 0
    for successful_targets, total_targets in success_info.get(
            'component_target_counts', []):
        n_failed += max(0, total_targets - successful_targets)
    success = bool(success_info.get('overall_success', False))
    if success and centerline.GetNumberOfPoints() > 0:
        extracted_centerline = centerline
        write_geo(dir_output + 'centerline.vtp', centerline)
        # num_seeds controls how many equally spaced seed pairs are placed
        # per branch; use all branches available in the centerline.
        for position_idx in range(n_positions):
            (old_seeds, old_radiuss,
             component_initial_seeds, initial_radiuss) = get_equally_spaced_radius_seeds(
                dir_cent=dir_output+'centerline.vtp',
                num_positions=n_positions,
                position_idx=position_idx,
                num_branches=None
                )
            if position_idx == 0:
                n_branches = len(component_initial_seeds)
            (old_seeds, old_radiuss,
             component_initial_seeds, initial_radiuss) = clamp_seed_pairs_to_grid(
                segmentation, old_seeds, old_radiuss,
                component_initial_seeds, initial_radiuss)
            if len(component_initial_seeds) == 0:
                continue
            potential_branches += create_pots(
                len(component_initial_seeds),
                old_seeds,
                old_radiuss,
                component_initial_seeds,
                initial_radiuss
            )
            initial_seeds.extend(component_initial_seeds)
    print(f"Extracting centerlines for {n_components} connected components")
    branch_line = (
        f"Extracted {n_branches} branches for seed placement, "
        f"{n_positions} seeds per branch"
    )
    if n_failed:
        failed_word = "branch" if n_failed == 1 else "branches"
        branch_line += f", {n_failed} {failed_word} failed"
    print(branch_line)
    unseeded = []
    if success and centerline.GetNumberOfPoints() > 0:
        seed_points = ([b['old point'] for b in potential_branches]
                       + [b['point'] for b in potential_branches])
        unseeded = find_unseeded_components(
            segmentation, success_info.get('seeds_used', []), seed_points)
    for k, n_vox in unseeded:
        print(f"Warning: component {k} ({n_vox} voxels) got no tracing seed; "
              f"its centerline failed or is too short to place one")
    if not (success and centerline.GetNumberOfPoints() > 0):
        print("Centerline calculation failed! - No seeds found!")

    if return_centerline:
        if extracted_centerline is not None:
            return (potential_branches,
                    initial_seeds,
                    extracted_centerline)
        return potential_branches, initial_seeds, None

    return potential_branches, initial_seeds


if __name__ == '__main__':
    "Test the initialization"
    out_dir = '/Users/numisveins/Documents/repositories/SeqSeg/tests/test_init/'
    # Read in segmentation
    seg = sitk.ReadImage('/Users/numisveins/Documents/datasets/ASOCA_dataset/Results_Predictions/output_2d_coroasocact/new_format_mha/coroasocact_001.mha')
    # Initialize
    potential_branches, initial_seeds = initialize_from_seg(seg,
                                                            out_dir,
                                                            num_seeds=1,
                                                            write_samples=True)