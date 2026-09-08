"""Unit tests for canonical LaCAM centralized solver."""
from __future__ import annotations

import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))

from esp_dts.baselines.lacam import LaCAMPlanner
from esp_dts.environment import GridState
from esp_dts.pogema_adapter import pogema_block_both_step

def test_lacam_small_grid():
    # 4x4 grid, 2 agents crossing
    obstacles = frozenset([(1, 1), (2, 2)])
    starts = ((0, 0), (3, 3))
    goals = ((3, 3), (0, 0))
    planner = LaCAMPlanner(4, 4, obstacles, goals, timeout_sec=2.0)
    success, plan, info = planner.solve(starts, max_steps=20)
    print("LaCAM result:", success, "Info:", info)
    assert success, "LaCAM failed to solve simple 4x4 2-agent task!"
    print("Plan length:", len(plan))
    
    # Execute plan in simulator and verify collision-free
    curr = starts
    for step_idx, actions in enumerate(plan):
        state = GridState(4, 4, obstacles, curr, goals, (0.0, 0.0))
        res = pogema_block_both_step(state, actions)
        assert not any(res.collided), f"Collision at step {step_idx}: {res.collided}"
        curr = res.state.positions
    assert curr == goals, "Final positions do not match goals!"
    print("LaCAM execution successfully reached goals with 0 collisions!")

if __name__ == "__main__":
    test_lacam_small_grid()
    print("ALL LACAM TESTS PASSED!")
