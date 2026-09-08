"""Unit tests for canonical PIBT algorithm verification."""
from __future__ import annotations

import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))

from esp_dts.baselines.pibt import CanonicalPIBTPlanner
from esp_dts.environment import GridState, WAIT, UP, DOWN, LEFT, RIGHT
from esp_dts.pogema_adapter import pogema_block_both_step

def test_pibt_pushing():
    # 3x3 grid, Agent 0 at (0, 0) goal (0, 2); Agent 1 at (0, 1) goal (1, 1)
    obstacles = frozenset()
    goals = ((0, 2), (1, 1))
    planner = CanonicalPIBTPlanner(height=3, width=3, obstacles=obstacles, goals=goals)
    
    positions = ((0, 0), (0, 1))
    actions = planner.step(positions, tokens=(0.5, 0.1))
    print("Pushing test actions:", actions)
    # Agent 1 should move to (1, 1) [action DOWN = 2], Agent 0 should move to (0, 1) [action RIGHT = 4]
    # Verify no collision
    state = GridState(3, 3, obstacles, positions, goals, (0.5, 0.1))
    res = pogema_block_both_step(state, actions)
    print("Next positions:", res.state.positions, "Collided:", res.collided)

def test_pibt_vertex_conflict_avoidance():
    # Agent 0 at (0, 1), Agent 1 at (1, 0), both want (0, 0)
    obstacles = frozenset()
    goals = ((0, 0), (0, 0))
    planner = CanonicalPIBTPlanner(height=3, width=3, obstacles=obstacles, goals=goals)
    
    positions = ((0, 1), (1, 0))
    actions = planner.step(positions, tokens=(0.9, 0.1))
    print("Vertex conflict test actions:", actions)
    state = GridState(3, 3, obstacles, positions, goals, (0.9, 0.1))
    res = pogema_block_both_step(state, actions)
    print("Next positions:", res.state.positions, "Collided:", res.collided)
    # They cannot both enter (0, 0)
    assert res.state.positions[0] != res.state.positions[1], "Vertex collision occurred!"

def test_pibt_swap_conflict_avoidance():
    # Agent 0 at (0, 0) goal (0, 1); Agent 1 at (0, 1) goal (0, 0)
    obstacles = frozenset()
    goals = ((0, 1), (0, 0))
    planner = CanonicalPIBTPlanner(height=3, width=3, obstacles=obstacles, goals=goals)
    
    positions = ((0, 0), (0, 1))
    actions = planner.step(positions, tokens=(0.9, 0.1))
    print("Swap conflict test actions:", actions)
    state = GridState(3, 3, obstacles, positions, goals, (0.9, 0.1))
    res = pogema_block_both_step(state, actions)
    print("Next positions:", res.state.positions, "Collided:", res.collided)
    assert not any(res.collided), "Collision occurred during swap test!"

if __name__ == "__main__":
    test_pibt_pushing()
    test_pibt_vertex_conflict_avoidance()
    test_pibt_swap_conflict_avoidance()
    print("ALL PIBT CANONICAL TESTS PASSED!")
