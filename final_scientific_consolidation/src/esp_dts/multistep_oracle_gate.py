"""Multi-Step Oracle Gate and Evaluation Pipeline.

Evaluates temporally extended teammate commitments and bounded centralized oracle planning
on the 5 dense-bottleneck gate instances (seeds 201-205).

LABEL: BOUNDED ORACLE GATE — NOT FOR MANUSCRIPT PERFORMANCE CLAIMS.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .arbitration import arbitrate_proposals
from .centralized_planner import BoundedJointAStarOracle
from .commitments import TrajectoryCommitment, advance_commitments
from .diagnostic_evaluators import (
    BFSHeuristicEvaluator,
    HeuristicCommitmentEvaluator,
    MultiStepOracleCommitmentEvaluator,
    OracleIntentionEvaluator,
    StaticBFSHeuristicEvaluator,
    centralized_oracle_actions,
    local_agent_view,
)
from .environment import Position
from .manifests import InstanceManifest, generate_bottleneck_manifest, save_manifest
from .pilot import _active_actions_to_original, _argmax, _tokens
from .pogema_adapter import POGEMA_COMMIT, PogemaAdapter, pogema_block_both_step
from .search import DecentralizedPUCT

GATE_METHODS = (
    "bfs_greedy",
    "static_teammate_puct",
    "oracle_intention_puct",
    "heuristic_trajectory_commitment_puct",
    "multistep_oracle_commitment_puct",
    "centralized_multistep_oracle",
)


@dataclass(frozen=True)
class GateEpisodeRecord:
    instance_id: str
    method: str
    seed: int
    num_agents: int
    success: bool
    reached_agents: int
    steps: int
    total_reward: float
    runtime_seconds: float
    planner_expansions: int
    commitment_replans: int
    deadlock_steps: int
    final_positions: tuple[Position, ...]
    failure_reason: str


def _make_search(evaluator, config: dict[str, Any]) -> DecentralizedPUCT:
    return DecentralizedPUCT(
        evaluator=evaluator,
        simulations=int(config["simulations"]),
        max_depth=int(config["max_depth"]),
        c_puct=float(config["c_puct"]),
        gamma=float(config["gamma"]),
        temperature=float(config["temperature"]),
        transition=pogema_block_both_step,
    )


def evaluate_multistep_gate_episode(
    manifest: InstanceManifest,
    method: str,
    search_config: dict[str, Any],
) -> GateEpisodeRecord:
    adapter = PogemaAdapter(manifest)
    adapter.reset()
    tokens = _tokens(manifest.seed, manifest.num_agents)
    reached: set[int] = set()
    total_reward = 0.0
    steps = 0
    planner_expansions = 0
    commitment_replans = 0
    deadlock_steps = 0
    started = time.perf_counter()

    oracle_planner = BoundedJointAStarOracle(
        transition=pogema_block_both_step,
        max_expansions=int(search_config.get("oracle_max_expansions", 10000)),
        max_horizon=manifest.max_episode_steps,
    )

    cached_oracle_plan: list[tuple[int, ...]] | None = None
    oracle_plan_step_offset = 0

    while steps < manifest.max_episode_steps and len(reached) < manifest.num_agents:
        active = adapter.active_grid_state(tokens)
        if not active.original_indices:
            break

        global_state = active.state

        # Direct centralized oracle execution
        if method == "centralized_multistep_oracle":
            if cached_oracle_plan is None:
                plan_res = oracle_planner.plan(global_state)
                planner_expansions += plan_res.expansions
                cached_oracle_plan = list(plan_res.joint_actions)
                oracle_plan_step_offset = 0

            if oracle_plan_step_offset < len(cached_oracle_plan):
                active_actions = cached_oracle_plan[oracle_plan_step_offset]
                oracle_plan_step_offset += 1
            else:
                # Replan if previous plan exhausted
                plan_res = oracle_planner.plan(global_state)
                planner_expansions += plan_res.expansions
                commitment_replans += 1
                cached_oracle_plan = list(plan_res.joint_actions)
                oracle_plan_step_offset = 0
                active_actions = cached_oracle_plan[0] if cached_oracle_plan else tuple(0 for _ in range(global_state.num_agents))
                oracle_plan_step_offset = 1 if cached_oracle_plan else 0

            actions = _active_actions_to_original(active_actions, active.original_indices, manifest.num_agents)
            _, rewards, terminated, truncated, _ = adapter.step(actions)
            total_reward += float(sum(rewards))
            for index, flag in enumerate(terminated):
                if flag:
                    reached.add(index)
            steps += 1
            if all(terminated[i] or truncated[i] or i in reached for i in range(manifest.num_agents)):
                break
            continue

        # For multistep oracle commitment PUCT: compute / maintain centralized commitments
        oracle_commitments: tuple[TrajectoryCommitment, ...] | None = None
        if method == "multistep_oracle_commitment_puct":
            # Plan from current state to provide fresh multi-step commitments
            plan_res = oracle_planner.plan(global_state, horizon=int(search_config.get("max_depth", 6)))
            planner_expansions += plan_res.expansions
            oracle_commitments = plan_res.agent_commitments
            commitment_replans += 1

        one_step_oracle = (
            centralized_oracle_actions(global_state, pogema_block_both_step)
            if method == "oracle_intention_puct"
            else None
        )

        proposed: list[int] = []
        for global_focal in range(global_state.num_agents):
            local_state, local_focal, visible = local_agent_view(global_state, global_focal, manifest.obs_radius)

            if method == "bfs_greedy":
                evaluator = BFSHeuristicEvaluator(pogema_block_both_step)
                priors, _ = evaluator.evaluate(local_state)
                proposed.append(_argmax(priors[local_focal]))
                continue

            if method == "static_teammate_puct":
                evaluator = StaticBFSHeuristicEvaluator(pogema_block_both_step)
                statistics = _make_search(evaluator, search_config).search(local_state, local_focal)
            elif method == "oracle_intention_puct":
                assert one_step_oracle is not None
                evaluator = OracleIntentionEvaluator(
                    pogema_block_both_step,
                    tuple(one_step_oracle[index] for index in visible),
                )
                statistics = _make_search(evaluator, search_config).search(local_state, local_focal)
            elif method == "heuristic_trajectory_commitment_puct":
                evaluator = HeuristicCommitmentEvaluator(
                    pogema_block_both_step,
                    horizon=int(search_config.get("max_depth", 6)),
                )
                statistics = _make_search(evaluator, search_config).search(local_state, local_focal)
            elif method == "multistep_oracle_commitment_puct":
                assert oracle_commitments is not None
                local_commitments = tuple(oracle_commitments[index] for index in visible)
                evaluator = MultiStepOracleCommitmentEvaluator(
                    pogema_block_both_step,
                    local_commitments,
                )
                statistics = _make_search(evaluator, search_config).search(
                    local_state, local_focal, initial_commitments=local_commitments
                )
            else:
                raise ValueError(f"Unknown gate method: {method}")

            proposed.append(_argmax(statistics.policy))

        active_actions = arbitrate_proposals(global_state, proposed)
        # Check if all active agents waited / were blocked (deadlock indicator)
        if all(a == 0 for a in active_actions):
            deadlock_steps += 1

        actions = _active_actions_to_original(active_actions, active.original_indices, manifest.num_agents)
        _, rewards, terminated, truncated, _ = adapter.step(actions)
        total_reward += float(sum(rewards))
        for index, flag in enumerate(terminated):
            if flag:
                reached.add(index)
        steps += 1
        if all(terminated[i] or truncated[i] or i in reached for i in range(manifest.num_agents)):
            break

    runtime_seconds = time.perf_counter() - started
    final_active = adapter.active_grid_state(tokens)
    final_positions = final_active.state.positions
    success = len(reached) == manifest.num_agents

    if success:
        failure_reason = "none"
    elif deadlock_steps > manifest.max_episode_steps // 2:
        failure_reason = "persistent_doorway_deadlock"
    elif steps >= manifest.max_episode_steps:
        failure_reason = "step_limit_exhausted"
    else:
        failure_reason = "incomplete"

    return GateEpisodeRecord(
        instance_id=manifest.instance_id,
        method=method,
        seed=manifest.seed,
        num_agents=manifest.num_agents,
        success=success,
        reached_agents=len(reached),
        steps=steps,
        total_reward=total_reward,
        runtime_seconds=runtime_seconds,
        planner_expansions=planner_expansions,
        commitment_replans=commitment_replans,
        deadlock_steps=deadlock_steps,
        final_positions=final_positions,
        failure_reason=failure_reason,
    )


def run_multistep_oracle_gate(config_path: Path, output_directory: Path) -> Path:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["family"] != "bottleneck" or config["pogema_commit"] != POGEMA_COMMIT:
        raise ValueError("Multi-step oracle gate requires bottleneck family and pinned POGEMA commit")
    methods = tuple(config.get("methods", GATE_METHODS))
    if any(method not in GATE_METHODS for method in methods):
        raise ValueError("Config contains an unknown gate method")

    output_directory.mkdir(parents=True, exist_ok=True)
    instance_directory = output_directory / "instances"
    manifests = []
    for num_agents in config["agent_counts"]:
        for seed in config["seeds"]:
            manifest = generate_bottleneck_manifest(
                seed=int(seed),
                height=int(config["height"]),
                width=int(config["width"]),
                num_agents=int(num_agents),
                obs_radius=int(config["obs_radius"]),
                max_episode_steps=int(config["max_episode_steps"]),
                collision_system=str(config["collision_system"]),
            )
            save_manifest(manifest, instance_directory / f"{manifest.instance_id}.json")
            manifests.append(manifest)

    records = [
        evaluate_multistep_gate_episode(manifest, method, config["search"])
        for manifest in manifests
        for method in methods
    ]

    import pogema

    payload = {
        "metadata": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": "BOUNDED ORACLE GATE — NOT FOR MANUSCRIPT PERFORMANCE CLAIMS",
            "oracle_scope": "centralized multi-step upper-bound diagnostic; visible teammate commitments only",
            "config_path": str(config_path.resolve()),
            "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "pogema_version": getattr(pogema, "__version__", "unknown"),
            "pogema_commit": POGEMA_COMMIT,
            "python": sys.version,
            "platform": platform.platform(),
            "methods": list(methods),
        },
        "config": config,
        "records": [asdict(record) for record in records],
    }

    output_path = output_directory / "results.json"
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return output_path
