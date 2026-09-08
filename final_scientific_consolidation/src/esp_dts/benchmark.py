"""Comprehensive Benchmark and Evaluation Pipeline for ESP-DTS.

Evaluates learned and heuristic decentralized tree search methods against baselines
(MATS-LP reconstruction, Static PUCT, BFS Greedy, Ablations, Centralized Oracle)
across diverse MAPF instance families (random grid, corridor, dense bottleneck).

Tracks success rate, makespan, sum-of-costs, deadlocks, compute time, and empirical relabelling invariance.
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
import torch

from .arbitration import ExchangeableArbitrator, arbitrate_proposals
from .centralized_planner import BoundedJointAStarOracle
from .commitments import TrajectoryCommitment, advance_commitments
from .diagnostic_evaluators import (
    BFSHeuristicEvaluator,
    HeuristicCommitmentEvaluator,
    StaticBFSHeuristicEvaluator,
)
from .environment import GridState, Position
from .manifests import (
    InstanceManifest,
    generate_bottleneck_manifest,
    generate_corridor_manifest,
    generate_random_manifest,
    save_manifest,
)
from .nn import EquivariantPolicyValueNet, NeuralEvaluator
from .pilot import _active_actions_to_original, _argmax, _tokens
from .pogema_adapter import POGEMA_COMMIT, PogemaAdapter, pogema_block_both_step
from .search import DecentralizedPUCT
from .symmetry import permute_state

BENCHMARK_METHODS = (
    "bfs_greedy",
    "static_puct",
    "mats_lp_reconstruction",
    "esp_dts_heuristic",
    "esp_dts_learned",
    "esp_dts_learned_id",
    "esp_dts_learned_no_arbitration",
    "centralized_joint_oracle",
)


@dataclass(frozen=True)
class BenchmarkEpisodeRecord:
    instance_id: str
    family: str
    seed: int
    num_agents: int
    method: str
    success: bool
    reached_agents: int
    makespan_steps: int
    sum_of_costs: float
    total_reward: float
    deadlock_steps: int
    runtime_seconds: float
    step_latencies_ms: tuple[float, ...]
    relabelling_invariant: bool


def evaluate_episode(
    manifest: InstanceManifest,
    method: str,
    search_config: dict[str, Any],
    model: EquivariantPolicyValueNet | None = None,
    device: str = "cpu",
) -> BenchmarkEpisodeRecord:
    """Run one evaluation episode of the given method on a manifest."""
    tokens = _tokens(manifest.seed, manifest.num_agents)

    # Initialize evaluator
    if method == "bfs_greedy":
        evaluator = BFSHeuristicEvaluator(transition=pogema_block_both_step)
    elif method == "static_puct":
        evaluator = StaticBFSHeuristicEvaluator(transition=pogema_block_both_step)
    elif method == "mats_lp_reconstruction":
        evaluator = BFSHeuristicEvaluator(transition=pogema_block_both_step)
    elif method == "esp_dts_heuristic":
        evaluator = HeuristicCommitmentEvaluator(
            transition=pogema_block_both_step,
            horizon=int(search_config.get("commitment_horizon", 4)),
        )
    elif method in ("esp_dts_learned", "esp_dts_learned_no_arbitration"):
        if model is None:
            raise ValueError(f"Method {method} requires a trained neural model.")
        evaluator = NeuralEvaluator(model, device=device, temperature=float(search_config.get("temperature", 0.5)))
    elif method == "esp_dts_learned_id":
        id_model = EquivariantPolicyValueNet(max_agents=manifest.num_agents).to(device)
        evaluator = NeuralEvaluator(id_model, device=device, temperature=float(search_config.get("temperature", 0.5)))
    elif method == "centralized_joint_oracle":
        evaluator = None
    else:
        raise ValueError(f"Unknown benchmark method {method}")

    searcher = None
    if evaluator is not None:
        searcher = DecentralizedPUCT(
            evaluator=evaluator,
            simulations=int(search_config.get("simulations", 16)),
            max_depth=int(search_config.get("max_depth", 4)),
            c_puct=float(search_config.get("c_puct", 1.4)),
            gamma=float(search_config.get("gamma", 0.95)),
            temperature=float(search_config.get("temperature", 0.5)),
            transition=pogema_block_both_step,
        )

    # Run episode
    adapter = PogemaAdapter(manifest)
    adapter.reset()

    commitments: tuple[TrajectoryCommitment | None, ...] = tuple(None for _ in range(manifest.num_agents))
    oracle_planner = BoundedJointAStarOracle(max_expansions=int(search_config.get("oracle_expansions", 1000))) if method == "centralized_joint_oracle" else None
    arbitrator = ExchangeableArbitrator(lambda_age=float(search_config.get("lambda_age", 0.5)))
    waiting_ages = [0] * manifest.num_agents

    step_latencies: list[float] = []
    deadlock_steps = 0
    total_reward = 0.0
    steps = 0
    reached: set[int] = set()

    t_start = time.perf_counter()

    while steps < manifest.max_episode_steps and len(reached) < manifest.num_agents:
        active = adapter.active_grid_state(tokens)
        if not active.original_indices:
            break

        global_state = active.state
        n = global_state.num_agents
        step_t0 = time.perf_counter()

        active_wait_ages = [waiting_ages[orig_idx] for orig_idx in active.original_indices]

        if method == "centralized_joint_oracle":
            assert oracle_planner is not None
            plan_res = oracle_planner.plan(global_state, horizon=manifest.max_episode_steps - steps)
            if plan_res.joint_actions:
                active_actions = plan_res.joint_actions[0]
            else:
                active_actions = tuple(0 for _ in range(n))
        elif method == "bfs_greedy":
            assert evaluator is not None
            priors = evaluator.evaluate(global_state)[0]
            proposed = tuple(_argmax(priors[i]) for i in range(n))
            arb_res = arbitrator.arbitrate(global_state, proposed, active_wait_ages)
            active_actions = arb_res.joint_actions
            for i, orig_idx in enumerate(active.original_indices):
                waiting_ages[orig_idx] = arb_res.next_waiting_ages[i]
        elif method == "mats_lp_reconstruction":
            assert searcher is not None
            proposed_list = []
            for focal in range(n):
                stats = searcher.search(global_state, focal_agent=focal)
                proposed_list.append(_argmax(stats.policy))
            active_actions = tuple(proposed_list)
        elif method == "esp_dts_learned_no_arbitration":
            assert searcher is not None
            proposed_list = []
            for focal in range(n):
                stats = searcher.search(global_state, focal_agent=focal)
                proposed_list.append(_argmax(stats.policy))
            active_actions = tuple(proposed_list)
        else:  # esp_dts_heuristic, esp_dts_learned, esp_dts_learned_id, static_puct
            assert searcher is not None
            proposed_list = []
            for focal in range(n):
                stats = searcher.search(global_state, focal_agent=focal)
                proposed_list.append(_argmax(stats.policy))
            arb_res = arbitrator.arbitrate(global_state, tuple(proposed_list), active_wait_ages)
            active_actions = arb_res.joint_actions
            for i, orig_idx in enumerate(active.original_indices):
                waiting_ages[orig_idx] = arb_res.next_waiting_ages[i]

        step_latencies.append((time.perf_counter() - step_t0) * 1000.0)

        # Check if all moving agents were blocked (deadlock step)
        if any(a != 0 for a in active_actions):
            step_res = pogema_block_both_step(global_state, active_actions)
            if step_res.state.positions == global_state.positions:
                deadlock_steps += 1

        actions = _active_actions_to_original(active_actions, active.original_indices, manifest.num_agents)
        _, step_rewards, terminated, truncated, _ = adapter.step(actions)
        total_reward += float(sum(step_rewards))

        for index, flag in enumerate(terminated):
            if flag:
                reached.add(index)

        steps += 1
        if all(terminated[i] or truncated[i] or i in reached for i in range(manifest.num_agents)):
            break

    total_runtime = time.perf_counter() - t_start
    success = len(reached) == manifest.num_agents
    sum_of_costs = float(steps * manifest.num_agents)  # Sum of steps spent until goal/termination

    # Relabelling invariance verification: check if search commutativity holds on initial root
    relabelling_invariant = True
    if searcher is not None and len(manifest.agents_xy) > 1:
        init_state = GridState(
            width=manifest.width,
            height=manifest.height,
            positions=manifest.agents_xy,
            goals=manifest.targets_xy,
            obstacles=frozenset(manifest.obstacles),
            coordination_tokens=tokens,
        )
        base_stats = searcher.search(init_state, focal_agent=0)
        # Reverse permutation: (N-1, ..., 0)
        perm = tuple(reversed(range(manifest.num_agents)))
        p_state = permute_state(init_state, perm)
        new_focal = perm.index(0)
        p_stats = searcher.search(p_state, focal_agent=new_focal)
        relabelling_invariant = (base_stats.visits == p_stats.visits)

    return BenchmarkEpisodeRecord(
        instance_id=manifest.instance_id,
        family=manifest.family,
        seed=manifest.seed,
        num_agents=manifest.num_agents,
        method=method,
        success=success,
        reached_agents=len(reached),
        makespan_steps=steps,
        sum_of_costs=sum_of_costs,
        total_reward=total_reward,
        deadlock_steps=deadlock_steps,
        runtime_seconds=total_runtime,
        step_latencies_ms=tuple(step_latencies),
        relabelling_invariant=relabelling_invariant,
    )


def run_benchmark_suite(
    config_path: Path,
    output_directory: Path,
    model_checkpoint_path: Path | None = None,
) -> Path:
    """Execute the full benchmark suite across all configured instance families and methods."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() and config.get("use_cuda", True) else "cpu"

    output_directory.mkdir(parents=True, exist_ok=True)
    manifests_dir = output_directory / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    # Load neural model if provided or required
    model = None
    if model_checkpoint_path is not None and model_checkpoint_path.exists():
        model_cfg = config.get("model", {})
        model = EquivariantPolicyValueNet(
            hidden_dim=int(model_cfg.get("hidden_dim", 64)),
            num_layers=int(model_cfg.get("num_layers", 2)),
            num_heads=int(model_cfg.get("num_heads", 4)),
            obs_radius=int(config.get("obs_radius", 3)),
        )
        state_dict = torch.load(model_checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()

    # Generate or load instance manifests
    instances_cfg = config.get("instances", [])
    manifests: list[InstanceManifest] = []

    for item in instances_cfg:
        family = item.get("family", "random")
        seed = int(item.get("seed", 100))
        num_agents = int(item.get("num_agents", 4))
        height = int(item.get("height", 8))
        width = int(item.get("width", 8))
        density = float(item.get("density", 0.1))
        obs_radius = int(config.get("obs_radius", 3))
        max_steps = int(config.get("max_episode_steps", 40))

        if family == "bottleneck":
            m = generate_bottleneck_manifest(seed=seed, max_episode_steps=max_steps, obs_radius=obs_radius)
        elif family == "corridor":
            m = generate_corridor_manifest(seed=seed, max_episode_steps=max_steps, obs_radius=obs_radius)
        else:
            m = generate_random_manifest(
                seed=seed,
                height=height,
                width=width,
                num_agents=num_agents,
                density=density,
                obs_radius=obs_radius,
                max_episode_steps=max_steps,
            )
        manifests.append(m)
        save_manifest(m, manifests_dir / f"{m.instance_id}.json")

    # Evaluate methods
    methods = config.get("methods", list(BENCHMARK_METHODS))
    records: list[BenchmarkEpisodeRecord] = []
    started_t = time.perf_counter()

    for m in manifests:
        for meth in methods:
            # Skip learned methods if model not loaded
            if meth in ("esp_dts_learned", "esp_dts_learned_no_arbitration") and model is None:
                continue
            rec = evaluate_episode(m, meth, config.get("search", {}), model=model, device=device)
            records.append(rec)

    total_benchmark_time = time.perf_counter() - started_t
    import pogema

    payload = {
        "metadata": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "config_path": str(config_path.resolve()),
            "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "pogema_version": getattr(pogema, "__version__", "unknown"),
            "pogema_commit": POGEMA_COMMIT,
            "python": sys.version,
            "platform": platform.platform(),
            "device": device,
            "total_benchmark_runtime_seconds": total_benchmark_time,
        },
        "config": config,
        "records": [asdict(r) for r in records],
    }

    results_file = output_directory / "benchmark_results.json"
    results_file.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return results_file
