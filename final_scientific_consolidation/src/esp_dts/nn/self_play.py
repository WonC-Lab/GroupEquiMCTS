"""Self-play data collection for MCTS policy distillation.

Runs decentralized PUCT episodes and collects exact visit-count target distributions,
discounted returns, and local safe priors for supervised training.
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from typing import Any, Sequence
import torch

from ..arbitration import arbitrate_proposals
from ..commitments import TrajectoryCommitment, advance_commitments
from ..environment import GridState
from ..heuristic import SafePrior, build_safe_prior
from ..manifests import InstanceManifest
from ..pilot import _active_actions_to_original, _argmax, _tokens
from ..pogema_adapter import PogemaAdapter, pogema_block_both_step
from ..search import DecentralizedPUCT
from .evaluator_adapter import NeuralEvaluator
from .training import TrainingSample


def collect_self_play_episode(
    manifest: InstanceManifest,
    evaluator: NeuralEvaluator,
    search_config: dict[str, Any],
) -> list[TrainingSample]:
    """Run one self-play episode and return training samples."""
    adapter = PogemaAdapter(manifest)
    adapter.reset()
    tokens = _tokens(manifest.seed, manifest.num_agents)

    searcher = DecentralizedPUCT(
        evaluator=evaluator,
        simulations=int(search_config.get("simulations", 16)),
        max_depth=int(search_config.get("max_depth", 4)),
        c_puct=float(search_config.get("c_puct", 1.4)),
        gamma=float(search_config.get("gamma", 0.95)),
        temperature=float(search_config.get("temperature", 0.5)),
        transition=pogema_block_both_step,
    )

    trajectory_states: list[GridState] = []
    trajectory_target_policies: list[tuple[tuple[float, ...], ...]] = []
    trajectory_rewards: list[tuple[float, ...]] = []
    trajectory_safe_priors: list[tuple[SafePrior, ...]] = []

    steps = 0
    reached: set[int] = set()

    while steps < manifest.max_episode_steps and len(reached) < manifest.num_agents:
        active = adapter.active_grid_state(tokens)
        if not active.original_indices:
            break

        global_state = active.state
        n = global_state.num_agents

        step_target_policies: list[tuple[float, ...]] = []
        step_proposed: list[int] = []

        # Run decentralized MCTS search for each active agent
        for focal in range(n):
            stats = searcher.search(global_state, focal_agent=focal)
            step_target_policies.append(stats.policy)
            step_proposed.append(_argmax(stats.policy))

        # Compute safe priors under proposed joint actions
        step_safe_priors = tuple(
            build_safe_prior(global_state, i, step_proposed, transition=pogema_block_both_step)
            for i in range(n)
        )

        # Record trajectory snapshot
        trajectory_states.append(global_state)
        trajectory_target_policies.append(tuple(step_target_policies))
        trajectory_safe_priors.append(step_safe_priors)

        # Arbitrate and step environment
        active_actions = arbitrate_proposals(global_state, step_proposed)
        actions = _active_actions_to_original(active_actions, active.original_indices, manifest.num_agents)

        _, step_rewards, terminated, truncated, _ = adapter.step(actions)
        active_rewards = tuple(float(step_rewards[orig]) for orig in active.original_indices)
        trajectory_rewards.append(active_rewards)

        for index, flag in enumerate(terminated):
            if flag:
                reached.add(index)

        steps += 1
        if all(terminated[i] or truncated[i] or i in reached for i in range(manifest.num_agents)):
            break

    # Compute discounted returns-to-go for value targets
    gamma = float(search_config.get("gamma", 0.95))
    num_steps = len(trajectory_states)
    samples: list[TrainingSample] = []

    for t in range(num_steps):
        state = trajectory_states[t]
        n_t = state.num_agents
        returns = [0.0] * n_t

        for agent_idx in range(n_t):
            g = 0.0
            discount = 1.0
            for future_t in range(t, num_steps):
                if agent_idx < len(trajectory_rewards[future_t]):
                    g += discount * trajectory_rewards[future_t][agent_idx]
                discount *= gamma
            returns[agent_idx] = g

        sample = TrainingSample(
            state=state,
            target_policy=trajectory_target_policies[t],
            target_values=tuple(returns),
            safe_priors=trajectory_safe_priors[t],
        )
        samples.append(sample)

    return samples
