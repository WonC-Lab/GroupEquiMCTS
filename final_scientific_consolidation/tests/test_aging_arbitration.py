"""Unit tests for starvation-free exchangeable arbitration and matched non-equivariant controls."""

import itertools
import pytest
import torch

from esp_dts.arbitration import ExchangeableArbitrator
from esp_dts.environment import GridState, Position, UP, DOWN, LEFT, RIGHT, WAIT
from esp_dts.nn.models import EquivariantPolicyValueNet
from esp_dts.symmetry import permute_state, permute_values


def test_aging_arbitration_prevents_starvation():
    """Verify that an agent waiting at a bottleneck eventually gains priority."""
    arbitrator = ExchangeableArbitrator(lambda_age=1.0)
    
    # State with 2 agents: Agent 0 at (1, 1) goal (1, 5), Agent 1 at (1, 4) goal (1, 0)
    # Both wanting to step into (1, 2) and (1, 3)
    state = GridState(
        height=3,
        width=7,
        obstacles=((0, 0),),
        positions=((1, 1), (1, 3)),
        goals=((1, 5), (1, 0)),
        coordination_tokens=(0.1, 0.9),  # Agent 1 starts with higher token
    )
    
    # Initially: Agent 1 has priority due to token
    wait_ages = [0, 0]
    proposed = [RIGHT, LEFT]  # Both propose moving to (1, 2)
    
    res1 = arbitrator.arbitrate(state, proposed, wait_ages)
    assert res1.winners == (False, True)  # Agent 1 wins
    assert res1.joint_actions == (WAIT, LEFT)
    assert res1.next_waiting_ages == (1, 0)  # Agent 0 waiting age increments
    
    # After Agent 0 waits for 2 steps, its priority exceeds Agent 1's token advantage
    wait_ages_advanced = [3, 0]
    res2 = arbitrator.arbitrate(state, proposed, wait_ages_advanced)
    assert res2.winners == (True, False)  # Agent 0 now wins due to aging!
    assert res2.joint_actions == (RIGHT, WAIT)


def test_aging_arbitration_strict_permutation_equivariance():
    """Verify that ExchangeableArbitrator commutes strictly with all permutations."""
    arbitrator = ExchangeableArbitrator(lambda_age=0.5)
    
    state = GridState(
        height=5,
        width=5,
        obstacles=(),
        positions=((1, 1), (1, 3), (3, 1), (3, 3)),
        goals=((4, 4), (0, 0), (4, 0), (0, 4)),
        coordination_tokens=(0.2, 0.8, 0.4, 0.6),
    )
    waiting_ages = (2, 0, 1, 3)
    proposed_actions = (RIGHT, LEFT, UP, DOWN)
    
    base_res = arbitrator.arbitrate(state, proposed_actions, waiting_ages)
    
    for perm in itertools.permutations(range(4)):
        perm_state = permute_state(state, perm)
        perm_proposed = permute_values(proposed_actions, perm)
        perm_wait = permute_values(waiting_ages, perm)
        
        perm_res = arbitrator.arbitrate(perm_state, perm_proposed, perm_wait)
        
        expected_actions = permute_values(base_res.joint_actions, perm)
        expected_winners = permute_values(base_res.winners, perm)
        expected_next_wait = permute_values(base_res.next_waiting_ages, perm)
        
        assert perm_res.joint_actions == expected_actions
        assert perm_res.winners == expected_winners
        assert perm_res.next_waiting_ages == expected_next_wait


def test_non_equivariant_model_breaks_symmetry():
    """Verify that setting max_agents > 0 creates a non-equivariant model for causal ablation."""
    torch.manual_seed(42)
    
    # Equivariant model
    eq_net = EquivariantPolicyValueNet(max_agents=0)
    # Matched Non-equivariant model with ID embeddings
    noneq_net = EquivariantPolicyValueNet(max_agents=4)
    
    state = GridState(
        height=5,
        width=5,
        obstacles=(),
        positions=((1, 1), (1, 3), (3, 1), (3, 3)),
        goals=((4, 4), (0, 0), (4, 0), (0, 4)),
        coordination_tokens=(0.2, 0.8, 0.4, 0.6),
    )
    
    perm = (3, 2, 1, 0)
    perm_state = permute_state(state, perm)
    
    # Equivariant net commutes
    pi1, _, _ = eq_net.evaluate_state(state)
    pi1_perm, _, _ = eq_net.evaluate_state(perm_state)
    pi1_expected = pi1[list(perm)]
    assert torch.max(torch.abs(pi1_perm - pi1_expected)).item() < 1e-5
    
    # Non-equivariant net with ID embeddings DOES NOT commute (deliberately broken for ablation)
    pi2, _, _ = noneq_net.evaluate_state(state)
    pi2_perm, _, _ = noneq_net.evaluate_state(perm_state)
    pi2_expected = pi2[list(perm)]
    diff = torch.max(torch.abs(pi2_perm - pi2_expected)).item()
    assert diff > 1e-3, f"Expected non-equivariant model to break symmetry, got diff {diff}"
