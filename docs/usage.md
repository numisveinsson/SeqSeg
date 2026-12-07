# Usage

[← Back to README](../README.md)

For a complete walkthrough with example data, see the [step-by-step tutorial](../seqseg/tutorial/tutorial.md). Weight downloads and which dataset pairs with which config are in [Installation](installation.md).

## Commands and flag spelling

`seqseg run batch` and `seqseg run plus batch` take underscore flags (`-outdir` / `--outdir`). The data folder is `-data_dir` or `--data_directory`. `seqseg run single`, `seqseg run global`, `seqseg train`, and `seqseg paths` take hyphen flags (`--image`, `--model-folder`). `seqseg train prepare` also accepts `-data_dir`.

`-img_ext` is required on every batch command. These three can be omitted when they are saved with `seqseg paths`:

| Flag | Role |
|------|------|
| `-data_dir` / `--data_directory` | Folder with `images/` and `seeds.json` |
| `-outdir` | Where results are written |
| `-nnunet_results_path` | Folder that contains `Dataset00…/` (see [Installation](installation.md)) |

`-train_dataset` defaults to `Dataset010_SEQCOROASOCACT` and `-config_name` defaults to `global`. Set both to the pair for your anatomy:

| Anatomy | `-train_dataset` | `-config_name` |
|---------|------------------|----------------|
| Aorta / femoral MR | `Dataset005_SEQAORTANDFEMOMR` | `global_aorta` |
| Aorta / femoral CT | `Dataset006_SEQAORTANDFEMOCT` | `global_aorta` |
| Coronary CT | `Dataset010_SEQCOROASOCACT` | `global_coro` |
| Cerebral | weights on request | `global_cereb` |
| Pulmonary | weights on request | `global_pulm` |

The tutorial sample uses `-config_name aorta_tutorial` with the aorta MR weights.

## Data Preparation

### Directory Structure
```
your_project/
├── images/              # Medical images (.nii.gz, .mha, .nrrd)
├── seeds.json           # Seed point coordinates
├── centerlines/         # Optional: existing centerlines
└── truths/              # Optional: ground truth segmentations
```

You can scaffold this layout with:

```bash
seqseg init dataset --path your_project/
```

To save disk space, compress a dataset in place without changing any values or file names:

```bash
python -m seqseg.scripts.compress_dataset --path your_project/ --dry-run
python -m seqseg.scripts.compress_dataset --path your_project/
```

It rewrites `.mha` / `.nrrd` with compression and `.vtp` / `.vtu` as zlib binary, checks each file reads back identical, and only then replaces it. `--downcast` also stores voxels in the smallest exact integer type (float labels become `uint8`), and `--nii-to-gz` gzips `.nii` files to `.nii.gz` (update `-img_ext`). Hard-linked copies under `--path` stay linked; files that are also hard-linked from outside `--path` are skipped, so run it on a common parent.

### Supported Image Formats
- **NIfTI**: `.nii`, `.nii.gz`
- **MetaImage**: `.mha`, `.mhd`
- **NRRD**: `.nrrd`
- **DICOM**: Via SimpleITK readers
- **Others**: Any [SimpleITK-supported format](https://simpleitk.readthedocs.io/en/master/IO.html)

### Seed points

`seeds.json` sits next to `images/`. The case `name` plus `-img_ext` is the filename: `case_001` with `-img_ext .mha` loads `images/case_001.mha`, and the same name with `-img_ext .nii.gz` loads `images/case_001.nii.gz`.

Each seed is three values:

1. **Start point** — `[x, y, z]` where tracing begins
2. **Direction point** — a second point further along the vessel, so SeqSeg knows which way to walk
3. **Radius** — approximate lumen radius at the start

Coordinates and that radius use `-unit` (default `mm`). They are physical coordinates, the same space as the image header.

```json
[
    {
        "name": "case_001",
        "seeds": [
            [[-20.7, -22.0, 134.3], [-11.7, -13.4, 122.4], 11]
        ]
    }
]
```

Reading the inner list: start `[-20.7, -22.0, 134.3]`, direction `[-11.7, -13.4, 122.4]`, radius `11` mm. Add another three-item list inside `"seeds"` for a second branch (for example the other coronary ostium).

Radius guesses that work as a starting point, in the default millimeter unit:

- Coronary lumen: `2`
- Aortic root: `11`

YAML tracking thresholds such as `MIN_RADIUS` and `STOP_RADIUS` stay in millimeters, including when `-unit` is `cm`. See [Configuration](configuration.md).

Other ways to initialize:

- **Existing centerlines** in `centerlines/`: tracing can start from the first points (`-num_seeds_centerline`, `-pt_centerline`)
- **Cardiac meshes**: aortic valve (region 8) and LV (region 7) labels

### Units

`-unit` (`mm` or `cm`, default `mm`) is the unit of the seed coordinates and the seed radius. It should match the image header. `-scale` multiplies the voxel spacing passed to nnU-Net. Use `-scale 0.1` when the image spacing is in millimeters and the model was trained with spacing in centimeters. Use `-unit cm` for centimeter images, such as SimVascular models.

By default the input is resampled so each axis is the finer of the image spacing and the model spacing in `plans.json` (converted with `-scale`). An axis already finer than the model stays at the image spacing. `-resample_spacing` overrides that: one value is isotropic spacing, or three values are `sx sy sz`, in image-header units. `seqseg run plus batch` uses the finer spacing across the global and SeqSeg models. The same default applies to `seqseg run single` (`--resample-spacing`).

## Basic Usage

`seqseg run batch` on an aorta MR case:

```bash
seqseg run batch \
    -data_dir /path/to/data/ \
    -nnunet_results_path /path/to/nnUNet_results/ \
    -nnunet_type 3d_fullres \
    -train_dataset Dataset005_SEQAORTANDFEMOMR \
    -fold all \
    -img_ext .mha \
    -config_name global_aorta \
    -outdir results/ \
    -simvascular 1
```

Other common commands:

| Command | Purpose |
| -------- | ------- |
| `seqseg run single` | One volume + seeds (stages under `<outdir>/_seqseg_single_staging/`) |
| `seqseg run global` | Whole-volume nnU-Net prediction from a trainer folder and an image or image folder |
| `seqseg run plus batch` | Global nnU-Net sweep, then SeqSeg. Reuses `{case}_sweep_seg.mha` when that file is already present. `-global_seg_dir` supplies masks instead of predicting them |
| `seqseg run continue` | Continue a case from `{case_dir}/checkpoint` for more steps, optionally with new seeds |
| `seqseg paths init` / `set` / `show` | Save default nnU-Net / data / out dirs (`~/.seqseg/paths.yaml`) |
| `seqseg train prepare` | Extract patches or whole volumes, create an nnU-Net dataset, and preprocess |
| `seqseg train nnunet` | Train with nnU-Net (`--c` continues from the latest checkpoint) |
| `seqseg doctor` | Check imports and optional trainer folder |
| `seqseg config dump` / `fingerprint` | Print a packaged YAML config, or list keys that differ from another |
| `seqseg post global-centerline` | Centerlines from an existing segmentation (all bodies by default) |
| `seqseg simvascular init` | Create/refresh a SimVascular project layout under a case directory |

Training a model on a new dataset is documented in [Training](training.md).

### Whole-volume prediction

`seqseg run global` runs an nnU-Net trainer on one image, or on every volume in a folder. It does not trace vessels and does not read `seeds.json`. `--model-folder` is the trainer directory, the same path `seqseg run single` uses. This command does not load the tracking config named `global`.

```bash
seqseg run global \
    --model-folder /path/to/nnUNetTrainer__nnUNetPlans__3d_fullres \
    --image /path/to/case.nii.gz \
    --outdir results/
```

```bash
seqseg run global \
    --model-folder /path/to/nnUNetTrainer__nnUNetPlans__3d_fullres \
    --image-dir /path/to/images \
    --img-ext .nii.gz \
    --outdir results/
```

Each case writes `{stem}_segmentation.mha` and `{stem}_probability.mha`. `--fold` defaults to `all` and `--scale` to `1`. `-cpu` forces CPU inference. Omit `--img-ext` to accept `.nii.gz`, `.nii`, `.mha`, `.mhd`, and `.nrrd`.

### Centerlines from an existing segmentation

```bash
seqseg post global-centerline single --seg case.mha --out case_centerline.vtp
```

```bash
seqseg post global-centerline batch --seg-dir results/ --seg-glob "*.mha" --out-dir centerlines/
```

With no `--seeds-json`, one seed is placed in each disconnected body. Pass `--seeds-json` and `--case-name` to cap tracing at that many bodies (largest first). Omit `--out-dir` to write next to the segmentations.

## Advanced Usage Examples

#### SimVascular project export:
```bash
seqseg run batch -data_dir data/ -outdir results/ -simvascular 1
```

#### Debugging mode (write out intermediate results):
```bash
seqseg run batch -data_dir data/ -max_n_steps 100 -max_n_branches 10 -write_steps 1
```

#### Batch processing:
```bash
seqseg run batch -data_dir data/ -start 0 -stop 50  # Process cases 0-49
```

#### Scale adjustment:
```bash
seqseg run batch -data_dir data/ -scale 0.1  # Model trained in cm, images in mm
```

#### Start from an existing segmentation:
```bash
seqseg run batch -data_dir data/ -start_seg /path/to/initial_seg.mha
```
Tracing is unchanged; the SeqSeg result is merged (union) into the initial mask.

#### Finished cases

`seqseg run batch` and `seqseg run plus batch` append each finished case to `outdir/done.txt`. The line is the case name, a tab, and how long that case took in seconds (`S-008	842.105 s`). A later run of either command skips names already in that file. A case that stops before it finishes is left off the list, so the next run tries it again. Delete that line, or the file, to run a case again. Older files that list only the case name still skip those cases.

#### Reusing a global segmentation plus already wrote

`seqseg run plus batch` checks for `{case}_sweep_seg.mha` before the global model runs. It looks in the case folder first, then in the output directory (where older runs wrote that file). When the mask is there, plus loads it and skips the global prediction. `{case}_sweep_probability.mha` beside the mask is the tracing prior when that file exists; otherwise the binary mask is the prior. A new prediction writes both files into the case folder. Delete `{case}_sweep_seg.mha` to predict again.

`-global_seg_dir` still takes precedence: plus reads that folder and does not look for a sweep mask.

#### SeqSeg Plus from an existing global segmentation:
```bash
seqseg run plus batch \
    -data_dir /path/to/data/ \
    -global_seg_dir /path/to/global_segs/ \
    -nnunet_results_path /path/to/nnUNet_results/ \
    -seqseg_train_dataset Dataset010_SEQCOROASOCACT \
    -img_ext .mha \
    -outdir results/
```
For each case the folder is searched in this order:

1. `{case}_segmentation.mha`, and `{case}_probability.mha` when that file is present (the files `seqseg run global` writes)
2. `{case}` plus `-img_ext` (for example `case.mha`)
3. `{case}_probability.mha` alone, thresholded at 0.5 for the binary mask used to place seeds

The mask is the global sweep: seeds, sweep surfaces, and the tracing prior come from it. SeqSeg weights are still required. `-global_train_dataset` is ignored. `-start_seg` still merges an extra mask into the result. `seqseg run continue` reloads the checkpoint and does not read this folder again.

#### Continue a stopped run:
```bash
seqseg run continue --case-dir results/3d_fullres_case001 --extra-steps 100
```
Every run writes `{case_dir}/checkpoint/`. Continue reloads that state and takes `X` more steps from the next unprocessed step. Image, model, config, unit, and scale come from the checkpoint. New products are written with the new step count (`…_300_steps.mha` next to `…_200_steps.mha`) and the checkpoint is replaced so you can continue again.

Add seeds without retracing finished branches. They wait until the open branch ends, then start before queued bifurcations:

```bash
seqseg run continue --case-dir results/3d_fullres_case001 --extra-steps 100 \
    --seed 12 34 56 4 --seed 20 10 5 3
```

`--seeds-json` accepts a `seeds.json` (the entry named like the case), a single case object, or a bare list of `[old_point, new_point, radius]` triples. If the previous run already finished the tree, extra steps do nothing unless you give new seeds. If it stopped on `-max_n_branches`, pass `--max-n-branches` higher than the saved cap.

Runs that finished before this feature have no checkpoint and cannot be continued.

## Command Line Arguments

Arguments for `seqseg run batch`:

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `data_dir` | str | required | Path to data directory containing images and seeds.json. Saved `seqseg paths` value is used when omitted |
| `nnunet_results_path` | str | required | Folder that contains `Dataset00…/` weight directories. Saved `seqseg paths` value is used when omitted |
| `nnunet_type` | str | `3d_fullres` | nnUNet model architecture (`3d_fullres`, `2d`) |
| `train_dataset` | str | `Dataset010_SEQCOROASOCACT` | Weight folder name. Change this to match the anatomy (see the table above) |
| `fold` | str | `all` | Cross-validation fold (`all`, `0`, `1`, `2`, `3`, `4`) |
| `img_ext` | str | required | Image file extension (`.nii.gz`, `.mha`, `.nrrd`) |
| `config_name` | str | `global` | Packaged YAML name without `.yaml`. Pair it with `train_dataset` |
| `outdir` | str | required | Output directory for results. Saved `seqseg paths` value is used when omitted |
| `unit` | str | `mm` | Image coordinate units (`mm`, `cm`) |
| `scale` | float | `1.0` | Multiplies voxel spacing passed to nnU-Net. `0.1` converts mm spacing to cm |
| `resample_spacing` | float(s) | finer of image and model | Override input spacing (one isotropic value, or `sx sy sz`). Omit to resample each axis to the finer of the native spacing and the model spacing |
| `max_n_steps` | int | `1000` | Maximum tracking steps. The tutorial sets this to `10` so the demo finishes quickly |
| `max_n_steps_per_branch` | int | `100` | Maximum steps per vessel branch |
| `max_n_branches` | int | `100` | Maximum number of branches to follow |
| `start` | int | `0` | Starting case index for batch processing |
| `stop` | int | `-1` | Ending case index (-1 for all) |
| `write_steps` | int | `0` | Save intermediate results (0/1) |
| `extract_global_centerline` | int | `0` | Extract final centerline (0/1) |
| `cap_surface_cent` | int | `0` | Cap vessel surface ends (0/1) |
| `pt_centerline` | int | `50` | Centerline point spacing for seed extraction |
| `num_seeds_centerline` | int | `1` | Number of seeds for centerline initialization |
| `start_seg` | str | - | Optional initial segmentation; SeqSeg output is merged into it |
| `simvascular` | int | `0` | Write SimVascular project under each case (`0`/`1`) |

Arguments for `seqseg run continue`:

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `case-dir` | str | required | Case output folder that holds `checkpoint/` |
| `extra-steps` | int | required | Steps to add on top of the steps already taken |
| `seed` | X Y Z R | - | New seed (repeat for multiple). Traced after the open branch ends |
| `seeds-json` | str | - | New seeds as `[old_point, new_point, radius]` triples |
| `max-n-branches` | int | checkpoint | Raise the branch cap |
| `max-n-steps-per-branch` | int | checkpoint | Change the per-branch cap |

## Output Files

SeqSeg generates several output files for each processed case. Filenames include `{test_name}` (e.g. `3d_fullres`):

| File | Description |
|------|-------------|
| `{case}_segmentation_{test_name}_{steps}_steps.mha` | Final binary segmentation |
| `{case}_surface_mesh_{test_name}_{steps}_steps.vtp` | Smoothed 3D surface mesh |
| `{case}_centerline_{test_name}_{steps}_steps.vtp` | Extracted vessel centerlines (only when `extract_global_centerline=1`) |
| `{case}_binary_seg_*.mha` | Raw binary segmentation |
| `{case}_prob_seg_*.mha` | Probabilistic segmentation |

Per-case working directory (e.g. `results/3d_fullres_{case}/`):

- `checkpoint/`: State needed by `seqseg run continue` (tree, assembly, counters)
- `case.json`: Record of the case (see below)

### Run records

`seqseg run batch`, `seqseg run plus batch` and `seqseg run continue` also write records of what they did. They do not change where results go or what they are called.

| File | Description |
|------|-------------|
| `{case_dir}/case.json` | One case: status, start and finish time, seconds, run parameters, steps taken, why tracing stopped, branch counts, whether the global centerline succeeded, every product written (path relative to `-outdir`, size in bytes), and the disk use of the case folder by subfolder, with any files no product entry names |
| `{outdir}/summary.csv` | One row per case folder that has a `case.json`: status, steps, stop reason, branches, seconds, case-folder size in MB, and the segmentation, surface and centerline paths. Rewritten after every case |
| `{outdir}/runs/{time}_{pid}.json` | One per batch or continue: command line, working folder, SeqSeg version and git commit, Python and platform, host, the batch arguments and the resolved config. Jobs that share `-outdir` each write their own file, and `case.json` names the one it came from |

`case.json` says `running` while a case is traced and `done` when its files are written. A case that crashed or was stopped (out of memory, wall time) keeps `running`. When a case is run again, or continued, the earlier record moves into the `previous` list of the new one.

**For debugging** (when `write_steps=1`):
- `volumes/`: Local image patches
- `predictions/`: nnUNet predictions
- `centerlines/`: Intermediate centerlines
- `surfaces/`: Intermediate surfaces
- `points/`: Tracking points

### SimVascular project (`-simvascular 1`)

When enabled, each case folder also contains a ready-to-open SimVascular project:

```
{test_name}_{case}/simvascular/
├── simvascular.proj          # Open this in SimVascular
├── Images/{case}.vti         # Volume (+ sidecars for SV)
├── Paths/*.pth               # Pathlines per branch
├── Segmentations/*.ctgr      # Contour groups per path
└── Models/{case}.vtp         # Surface solid (+ companion .mdl)
```

Open `simvascular.proj` (or the `simvascular/` folder) in SimVascular to load the image, paths, contours, and model together. You can also scaffold or refresh a project layout later with:

```bash
seqseg simvascular init --case-dir results/3d_fullres_case_001/
```
