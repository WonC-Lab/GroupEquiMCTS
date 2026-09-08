"""Dense-bottleneck oracle-intention gate.

The oracle variant uses centralized state to produce perfect one-step teammate
intentions. It is an upper-bound diagnostic and must not be reported as a
decentralized method.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .arbitration import arbitrate_proposals
from .diagnostic_evaluators import (
    BFSHeuristicEvaluator,
    OracleIntentionEvaluator,
    StaticBFSHeuristicEvaluator,
    centralized_oracle_actions,
    local_agent_view,
)
from .manifests import InstanceManifest, generate_bottleneck_manifest, save_manifest
from .pilot import EpisodeRecord, _active_actions_to_original, _argmax, _tokens
from .pogema_adapter import POGEMA_COMMIT, PogemaAdapter, pogema_block_both_step
from .search import DecentralizedPUCT

GATE_METHODS = (
    "bfs_greedy",
    "static_teammate_puct",
    "heuristic_intention_puct",
    "oracle_intention_puct",
)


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


def _controller_actions(active, method: str, obs_radius: int, search_config: dict[str, Any]):
    global_state = active.state
    oracle = (
        centralized_oracle_actions(global_state, pogema_block_both_step)
        if method == "oracle_intention_puct"
        else None
    )
    proposed: list[int] = []
    for global_focal in range(global_state.num_agents):
        local_state, local_focal, visible = local_agent_view(global_state, global_focal, obs_radius)
        if method == "bfs_greedy":
            evaluator = BFSHeuristicEvaluator(pogema_block_both_step)
            priors, _ = evaluator.evaluate(local_state)
            proposed.append(_argmax(priors[local_focal]))
            continue
        if method == "static_teammate_puct":
            evaluator = StaticBFSHeuristicEvaluator(pogema_block_both_step)
        elif method == "heuristic_intention_puct":
            evaluator = BFSHeuristicEvaluator(pogema_block_both_step)
        elif method == "oracle_intention_puct":
            assert oracle is not None
            evaluator = OracleIntentionEvaluator(
                pogema_block_both_step,
                tuple(oracle[index] for index in visible),
            )
        else:
            raise ValueError(f"Unknown gate method: {method}")
        statistics = _make_search(evaluator, search_config).search(local_state, local_focal)
        proposed.append(_argmax(statistics.policy))
    return arbitrate_proposals(global_state, proposed)


def evaluate_gate_episode(manifest: InstanceManifest, method: str, search_config: dict[str, Any]) -> EpisodeRecord:
    adapter = PogemaAdapter(manifest)
    adapter.reset()
    tokens = _tokens(manifest.seed, manifest.num_agents)
    reached: set[int] = set()
    total_reward = 0.0
    steps = 0
    started = time.perf_counter()
    while steps < manifest.max_episode_steps and len(reached) < manifest.num_agents:
        active = adapter.active_grid_state(tokens)
        if not active.original_indices:
            break
        active_actions = _controller_actions(active, method, manifest.obs_radius, search_config)
        actions = _active_actions_to_original(active_actions, active.original_indices, manifest.num_agents)
        _, rewards, terminated, truncated, _ = adapter.step(actions)
        total_reward += float(sum(rewards))
        for index, flag in enumerate(terminated):
            if flag:
                reached.add(index)
        steps += 1
        if all(terminated[index] or truncated[index] or index in reached for index in range(manifest.num_agents)):
            break
    return EpisodeRecord(
        instance_id=manifest.instance_id,
        method=method,
        seed=manifest.seed,
        num_agents=manifest.num_agents,
        success=len(reached) == manifest.num_agents,
        reached_agents=len(reached),
        steps=steps,
        total_reward=total_reward,
        runtime_seconds=time.perf_counter() - started,
    )


def run_oracle_gate(config_path: Path, output_directory: Path) -> Path:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["family"] != "bottleneck" or config["pogema_commit"] != POGEMA_COMMIT:
        raise ValueError("Oracle gate requires bottleneck family and the pinned POGEMA commit")
    methods = tuple(config.get("methods", GATE_METHODS))
    if any(method not in GATE_METHODS for method in methods):
        raise ValueError("Config contains an unknown oracle-gate method")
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
        evaluate_gate_episode(manifest, method, config["search"])
        for manifest in manifests
        for method in methods
    ]
    import pogema

    payload = {
        "metadata": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": "ORACLE GATE PILOT — NOT FOR PERFORMANCE CLAIMS",
            "oracle_scope": "centralized one-step upper-bound diagnostic; visible teammate actions only",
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

