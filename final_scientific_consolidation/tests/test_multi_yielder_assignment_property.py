"""Property test verifying multi-yielder yield-assignment operator equivariance.
Verifies:
A_yield(P_sigma X_block, S_safe, geometry) = P_sigma A_yield(X_block, S_safe, geometry)
for scenarios with at least two simultaneous yielders.
"""
import itertools
import pytest
from esp_dts import GridState, SpatialResource, plan_local_clearance

RESOURCE = SpatialResource(
    61937,
    ((4, 3), (4, 4), (4, 5)),
    (((3, 3), (4, 2), (5, 3)), ((3, 5), (4, 6), (5, 5))),
    (((2, 3), (3, 2), (4, 1), (5, 2), (6, 3)),
     ((2, 5), (3, 6), (4, 7), (5, 6), (6, 5))),
)
WALL = frozenset((row, 4) for row in range(9) if row != 4)

def test_multi_yielder_permutation_covariance():
    # Setup candidate approaching from side 1 at (4,6) and 2 blockers at (4,2) and (3,2) on exit side (side 0)
    # plus an extra agent at (1,1)
    positions_orig = ((4, 6), (4, 2), (3, 2), (1, 1))
    goals_orig = ((4, 1), (4, 7), (3, 7), (1, 7))
    grid_orig = GridState(9, 9, WALL, positions_orig, goals_orig, (0.1, 0.2, 0.3, 0.4))
    
    plan_orig = plan_local_clearance(
        grid_orig, RESOURCE, 1, (4, 6), exclusive_interiors=frozenset(RESOURCE.cells)
    )
    assert plan_orig.feasible, f"Original plan failed: {plan_orig.reason}"
    assert len(plan_orig.blocker_positions) >= 2, f"Expected >= 2 blockers, got {len(plan_orig.blocker_positions)}"
    assert len(plan_orig.targets_by_position) >= 2
    
    # Test all 4! = 24 permutations of agent indices
    for perm in itertools.permutations([0, 1, 2, 3]):
        pos_perm = tuple(positions_orig[p] for p in perm)
        goals_perm = tuple(goals_orig[p] for p in perm)
        tokens_perm = tuple((0.1, 0.2, 0.3, 0.4)[p] for p in perm)
        grid_perm = GridState(9, 9, WALL, pos_perm, goals_perm, tokens_perm)
        
        plan_perm = plan_local_clearance(
            grid_perm, RESOURCE, 1, (4, 6), exclusive_interiors=frozenset(RESOURCE.cells)
        )
        assert plan_perm.feasible == plan_orig.feasible
        assert plan_perm.reason == plan_orig.reason
        assert plan_perm.minimum_cell_moves == plan_orig.minimum_cell_moves
        assert plan_perm.minimum_joint_steps == plan_orig.minimum_joint_steps
        assert plan_perm.blocker_positions == plan_orig.blocker_positions
        assert plan_perm.first_actions_by_position == plan_orig.first_actions_by_position
        assert plan_perm.targets_by_position == plan_orig.targets_by_position
