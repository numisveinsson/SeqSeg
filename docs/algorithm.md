# Algorithm Overview

[← Back to README](../README.md)

## Methodology

SeqSeg employs a **sequential tracking approach** that combines:

1. **Local CNN Segmentation**: nnU-Net provides probabilistic segmentation of local 3D patches
2. **Geometric Tracking**: Vessel-specific tracking algorithm follows centerlines and detects bifurcations
3. **Iterative Refinement**: Sequential processing builds complete vascular trees from seed points

## Technical Workflow

![SeqSeg Workflow](https://raw.githubusercontent.com/numisveinsson/SeqSeg/main/seqseg/assets/seqseg.png)

**Step-by-step process:**
1. **Initialization**: Place seed points manually or from prior centerlines
2. **Local Segmentation**: Extract and segment 3D patches using trained nnU-Net
3. **Centerline Extraction**: Compute local vessel centerlines and orientations
4. **Step Planning**: Determine next position along vessel direction
5. **Bifurcation Detection**: Identify and queue branch points
6. **Iteration**: Repeat until vessel termination or max steps reached

Patch size follows the local radius (`VOLUME_SIZE_RATIO` in the YAML config, about 4.9 for aortas and 5.5 for coronaries). Stopping radius and retrace limits are the other YAML knobs; they are listed in [Configuration](configuration.md). Seed coordinates tell the trace where to start and which way to walk ([Usage](usage.md)).

The command-line caps `-max_n_steps` (default 1000), `-max_n_branches` (default 100), and `-max_n_steps_per_branch` (default 100) end the run even if the vessel continues. The [tutorial](../seqseg/tutorial/tutorial.md) sets these much lower so the example finishes in a few minutes. A stopped run writes `{case_dir}/checkpoint/`; `seqseg run continue --case-dir … --extra-steps X` resumes from the next step (see [Usage](usage.md)).

`-max_n_branches` counts branch starts. A branch whose first step fails is restarted: it leaves the tree but still counts toward the cap. The progress line shows both numbers (`40 branches (55 started)`), and the checkpoint's `manifest.json` has a `branch_summary` with branches kept, stubs (fewer than 3 steps), restarts, and a branch that holds only the step queued when the run stopped. `python -m seqseg.scripts.branch_stats <case_dir> …` prints these counts for finished runs, and flags branches whose steps mostly lie on an earlier branch (likely duplicates).

## Training Strategy

![Training Pipeline](https://raw.githubusercontent.com/numisveinsson/SeqSeg/main/seqseg/assets/seqseg_training.png)

The neural network is trained on **local subvolume patches** extracted from annotated vessel datasets. `seqseg train prepare` builds those patches; see [Training](training.md). That design gives:

- **Generalization** across different vessel scales and orientations
- **Efficient training** with limited annotated data
- **Real-time inference** on standard GPUs

## Key Algorithmic Innovations

- **Adaptive patch sizing**: Automatically adjusts to vessel diameter
- **Multi-scale processing**: Handles vessels from 1mm to 30mm diameter
- **Topology preservation**: Maintains vessel connectivity during segmentation
- **Branch prioritization**: Intelligent exploration of vessel trees
