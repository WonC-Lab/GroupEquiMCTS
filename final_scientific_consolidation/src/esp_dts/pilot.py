"""Paired bounded-pilot evaluation utilities.

The reference controllers in this module are diagnostic variants, not claimed
external baselines and not learned models.
"""

from __future__ import annotations

import hashlib
import json
import platform
import random
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .arbitration import arbitrate_proposals
from .manifests import InstanceManifest, generate_random_manifest, save_manifest
from .pogema_adapter import POGEMA_COMMIT, PogemaAdapter, pogema_block_both_step
from .reference_evaluator import DistanceEvaluator
from .search import DecentralizedPUCT


class StaticTeammateEvaluator(DistanceEvaluator):
    """Use the same heuristic focal prior/value but predict teammates as WAIT."""

    def intention_distributions(self, state, focal_agent: int, focal_action: int):
        return tuple(
            tuple(1.0 if action == (focal_action if agent == focal_agent else 0) else 0.0 for action in range(5))
            for agent in range(state.num_agents)
        )


@dataclass(frozen=True)
class EpisodeRecord:
    instance_id: str
    method: str
    seed: int
    num_agents: int
    success: bool
    reached_agents: int
    steps: int
    total_reward: float
    runtime_seconds: float


def _argmax(values) -> int:
    return max(range(len(values)), key=lambda index: (values[index], -index))


def _tokens(seed: int, count: int) -> tuple[float, ...]:
    rng = random.Random(seed ^ 0x5EEDC0DE)
    tokens = tuple(rng.random() for _ in range(count))
    if len(set(tokens)) != count:
        raise RuntimeError("Unexpected duplicate continuous coordination token")
    return tokens


def _active_actions_to_original(active_actions, original_indices, num_agents: int) -> list[int]:
    actions = [0] * num_agents
    for active_index, original_index in enumerate(original_indices):
        actions[original_index] = int(active_actions[active_index])
    return actions


def _greedy_controller(active, search_config: dict[str, Any]):
    del search_config
    evaluator = DistanceEvaluator(transition=pogema_block_both_step)
    priors, _ = evaluator.evaluate(active.state)
    proposed = tuple(_argmax(distribution) for distribution in priors)
    return arbitrate_proposals(active.state, proposed)


def _puct_controller(active, search_config: dict[str, Any], *, static_teammates: bool):
    evaluator = (
        StaticTeammateEvaluator(transition=pogema_block_both_step)
        if static_teammates
        else DistanceEvaluator(transition=pogema_block_both_step)
    )
    search = DecentralizedPUCT(
        evaluator=evaluator,
        simulations=int(search_config["simulations"]),
        max_depth=int(search_config["max_depth"]),
        c_puct=float(search_config["c_puct"]),
        gamma=float(search_config["gamma"]),
        temperature=float(search_config["temperature"]),
        transition=pogema_block_both_step,
    )
    proposed = tuple(
        _argmax(search.search(active.state, focal_agent).policy)
        for focal_agent in range(active.state.num_agents)
    )
    return arbitrate_proposals(active.state, proposed)


CONTROLLERS: dict[str, Callable] = {
    "heuristic_greedy": _greedy_controller,
    "static_teammate_puct": lambda active, config: _puct_controller(active, config, static_teammates=True),
    "heuristic_intention_puct": lambda active, config: _puct_controller(active, config, static_teammates=False),
}


def evaluate_episode(
    manifest: InstanceManifest,
    method: str,
    search_config: dict[str, Any],
) -> EpisodeRecord:
    if method not in CONTROLLERS:
        raise ValueError(f"Unknown pilot method: {method}")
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
        active_actions = CONTROLLERS[method](active, search_config)
        actions = _active_actions_to_original(active_actions, active.original_indices, manifest.num_agents)
        _, rewards, terminated, truncated, _ = adapter.step(actions)
        total_reward += float(sum(rewards))
        for index, flag in enumerate(terminated):
            if flag:
                reached.add(index)
        steps += 1
        if all(terminated[index] or truncated[index] or index in reached for index in range(manifest.num_agents)):
            break

    runtime = time.perf_counter() - started
    return EpisodeRecord(
        instance_id=manifest.instance_id,
        method=method,
        seed=manifest.seed,
        num_agents=manifest.num_agents,
        success=len(reached) == manifest.num_agents,
        reached_agents=len(reached),
        steps=steps,
        total_reward=total_reward,
        runtime_seconds=runtime,
    )


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_smoke_pilot(config_path: Path, output_directory: Path) -> Path:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["pogema_commit"] != POGEMA_COMMIT:
        raise ValueError("Config POGEMA commit does not match the adapter")
    output_directory.mkdir(parents=True, exist_ok=True)
    instance_directory = output_directory / "instances"
    methods = tuple(CONTROLLERS)
    manifests: list[InstanceManifest] = []
    for num_agents in config["agent_counts"]:
        for seed in config["seeds"]:
            manifest = generate_random_manifest(
                seed=int(seed),
                height=int(config["height"]),
                width=int(config["width"]),
                density=float(config["density"]),
                num_agents=int(num_agents),
                obs_radius=int(config["obs_radius"]),
                max_episode_steps=int(config["max_episode_steps"]),
                collision_system=str(config["collision_system"]),
            )
            save_manifest(manifest, instance_directory / f"{manifest.instance_id}.json")
            manifests.append(manifest)

    records = [
        evaluate_episode(manifest, method, config["search"])
        for manifest in manifests
        for method in methods
    ]
    try:
        import pogema

        pogema_version = getattr(pogema, "__version__", "unknown")
    except ImportError:
        pogema_version = "unavailable"
    payload = {
        "metadata": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": "SMOKE PILOT ONLY — NOT FOR PERFORMANCE CLAIMS",
            "config_path": str(config_path.resolve()),
            "config_sha256": _file_sha256(config_path),
            "pogema_version": pogema_version,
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

