"""SimVascular .pth control steps per branch. No image and no network."""

import numpy as np

from seqseg.modules.assembly import VesselTree, create_step_dict


def _step(x, y=0.0, seed=False):
    point = np.array([x, y, 0.0])
    step = create_step_dict(point - [1.0, 0.0, 0.0], 1.0, point, 1.0, None)
    if seed:
        step['init_seed'] = True
        step['connection'] = [0, 0]
    return step


def _tree():
    # Branch 0: seed 0 then steps 1-3. Branch 1: bifurcation off step 2.
    # Branch 2: a second initialization seed far away, steps 7-9.
    steps = [_step(0, seed=True), _step(1), _step(2), _step(3),
             _step(2, 1), _step(2, 2), _step(2, 3),
             _step(50, 50, seed=True), _step(51, 50), _step(52, 50)]
    tree = VesselTree("case", "image", steps[0], [steps[0]])
    tree.steps = steps
    tree.branches = [[0, 1, 2, 3], [2, 4, 5, 6], [0, 7, 8, 9]]
    return tree


def test_seed_branch_does_not_start_at_first_seed():
    assert _tree().pth_control_step_ids(2, n_mother=1) == [7, 8, 9]


def test_side_branch_still_starts_at_its_connector():
    tree = _tree()
    assert tree.pth_control_step_ids(1, n_mother=1) == [2, 4, 5, 6]
    assert tree.pth_control_step_ids(1, n_mother=2) == [1, 2, 4, 5, 6]


def test_root_branch_unchanged():
    assert _tree().pth_control_step_ids(0, n_mother=1) == [0, 1, 2, 3]
