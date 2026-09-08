"""Unit tests for canonical MATS-LP decentralized MCTS solver."""
from __future__ import annotations

import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))

from esp_dts.baselines.mats_lp import MATSLPPlanner
from esp_dts.environment import GridState
from esp_dts.pogema_adapter import pogema_block_both_step

def test_mats_lp_small():
    obstacles = frozenset([(1, 1)])
    starts = ((0, 0), (2, 2))
    goals = ((2, 2), (0, 0))
    planner = MATSLPPlanner(3, 3, obstacles, goals, simulations=32)
    
    curr = starts
    for step_idx in range(10):
        if curr == goals:
            break
        actions = planner.step(curr, tokens=(0.5, 0.2))
        state = GridState(3, 3, obstacles, curr, goals, (0.5, 0.2))
        res = pogema_block_both_step(state, actions)
        print(f"Step {step_idx}: actions={actions}, pos={res.state.positions}, collided={res.collided}")
        assert not any(res.collided), f"Collision at step {step_idx}!"
        curr = res.state.positions
    print("MATS-LP test finished with 0 collisions!")

if __name__ == "__main__":
    test_mats_lp_small()
    print("ALL MATS-LP TESTS PASSED!")
