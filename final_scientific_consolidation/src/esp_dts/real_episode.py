"""Traceable, metric-from-execution runner for real ESP-DTS episodes."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import subprocess
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .commitments import TrajectoryCommitment
from .diagnostic_evaluators import BFSHeuristicEvaluator
from .elrp import ELRPProtocol
from .environment import ACTION_VECTORS, GridState, WAIT
from .manifests import generate_bottleneck_manifest, generate_random_manifest, save_manifest
from .pogema_adapter import pogema_block_both_step
from .resources import extract_spatial_resources
from .search import DecentralizedPUCT


REGISTRY_FIELDS = (
    "run_id", "study", "method", "variant", "physical_instance_id",
    "map_family", "map_hash", "start_goal_hash", "M", "seed",
    "permutation_id", "K", "reservation", "aging", "search_budget",
    "git_commit", "config_hash", "success", "makespan", "SoC",
    "oscillation_count", "replan_count", "wait_times", "latency",
    "trajectory_path", "event_log_path",
)


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_hash(value: object) -> str:
    return _sha_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def _git_metadata(root: Path) -> tuple[str, bool]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip())
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return "UNAVAILABLE", True


def _source_manifest(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)).replace("\\", "/"): _sha_bytes(path.read_bytes())
        for path in sorted((root / "src" / "esp_dts").rglob("*.py"))
    }


def _argmax(values) -> int:
    return max(range(len(values)), key=lambda action: (values[action], -action))


def _map_text(height: int, width: int, obstacles) -> str:
    blocked = set(obstacles)
    return "\n".join("".join("#" if (r, c) in blocked else "." for c in range(width)) for r in range(height)) + "\n"


def run_real_episode(config_path: Path, output_root: Path) -> Path:
    root = Path(__file__).resolve().parents[2]
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    if config.get("evidence_class") != "real_execution":
        raise ValueError("config is not admitted as real_execution evidence")
    seed = int(config["seed"])
    random.seed(seed)
    if config["map_family"] == "bottleneck":
        manifest = generate_bottleneck_manifest(
            seed=seed,
            height=int(config["height"]),
            width=int(config["width"]),
            num_agents=int(config["M"]),
            max_episode_steps=int(config["max_episode_steps"]),
            obs_radius=int(config["communication_radius"]),
        )
    else:
        manifest = generate_random_manifest(
            seed=seed,
            height=int(config["height"]), width=int(config["width"]),
            density=float(config["density"]), num_agents=int(config["M"]),
            obs_radius=int(config["communication_radius"]),
            max_episode_steps=int(config["max_episode_steps"]),
        )
    config_hash = _sha_bytes(config_bytes)
    map_hash = _json_hash({"height": manifest.height, "width": manifest.width, "obstacles": manifest.obstacles})
    start_goal_hash = _json_hash({"starts": manifest.agents_xy, "goals": manifest.targets_xy})
    run_id = _json_hash({"config_hash": config_hash, "instance_id": manifest.instance_id})[:20]
    run_dir = output_root / "episodes" / run_id
    if run_dir.exists():
        raise FileExistsError(f"immutable run directory already exists: {run_dir}")
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_bytes(config_bytes)
    save_manifest(manifest, run_dir / "instance.json")
    (run_dir / "map.txt").write_text(_map_text(manifest.height, manifest.width, manifest.obstacles), encoding="utf-8")
    source_manifest = _source_manifest(root)
    (run_dir / "source_hashes.json").write_text(json.dumps(source_manifest, indent=2, sort_keys=True), encoding="utf-8")

    perm_id = int(config.get("permutation_id", 0))
    if perm_id == 0:
        perm = list(range(manifest.num_agents))
    else:
        rng_perm = random.Random(0xABCD ^ perm_id)
        perm = list(range(manifest.num_agents))
        rng_perm.shuffle(perm)

    raw_tokens = tuple(random.Random(seed ^ (i * 0x9E3779B1)).random() for i in range(manifest.num_agents))
    starts = tuple(manifest.agents_xy[p] for p in perm)
    goals = tuple(manifest.targets_xy[p] for p in perm)
    tokens = tuple(raw_tokens[p] for p in perm)
    grid = GridState(
        manifest.height, manifest.width, frozenset(manifest.obstacles),
        starts, goals, tokens,
    )
    resources = extract_spatial_resources(manifest.height, manifest.width, manifest.obstacles)
    (run_dir / "resources.json").write_text(
        json.dumps([asdict(r) for r in resources], indent=2, sort_keys=True), encoding="utf-8"
    )
    protocol = ELRPProtocol(
        resources if bool(config["reservation"]) else (),
        seed=seed,
        communication_radius=int(config["communication_radius"]),
        lease_steps=int(config["lease_steps"]),
        commitment_horizon=int(config["K"]),
        aging_enabled=bool(config["aging"]),
    )
    protocol_states = protocol.initial_states(manifest.num_agents)
    commitments = tuple(TrajectoryCommitment(()) for _ in range(manifest.num_agents))
    evaluator = BFSHeuristicEvaluator(transition=pogema_block_both_step)
    search_cfg = config["search"]
    searcher = DecentralizedPUCT(
        evaluator,
        simulations=int(search_cfg["simulations"]),
        max_depth=int(search_cfg["max_depth"]),
        c_puct=float(search_cfg["c_puct"]),
        gamma=float(search_cfg["gamma"]),
        temperature=float(search_cfg["temperature"]),
        transition=pogema_block_both_step,
        control_variant=str(config.get("search_control", "equivariant")),
        id_perturbation_lambda=float(config.get("id_perturbation_lambda", 0.1)),
    )

    trajectories: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    arrival = [0 if p == g else None for p, g in zip(grid.positions, grid.goals)]
    wait_bouts: list[list[int]] = [[] for _ in range(grid.num_agents)]
    current_wait = [0] * grid.num_agents
    replans = 0
    oscillations = 0
    last_entry_side: list[tuple[int, int] | None] = [None] * grid.num_agents
    per_agent_latency: list[list[float]] = [[] for _ in range(grid.num_agents)]
    step_latencies: list[float] = []
    total_tx = total_rx = total_messages = 0
    invariant_violations: list[dict[str, Any]] = []
    blocking_categories: set[str] = set()
    pending_clearance_steps = 0

    interior_cells = {cell for resource in resources for cell in resource.cells}
    boundary_cells = {cell for resource in resources for side in resource.boundary_sides for cell in side}
    staging_cells = {cell for resource in resources for side in resource.clearance_sides for cell in side}

    def classify_cell(position) -> str:
        point = tuple(position)
        if point in interior_cells:
            return "A_RESOURCE_INTERIOR"
        if point in boundary_cells:
            return "B_RESOURCE_BOUNDARY"
        if point in staging_cells:
            return "C_EXIT_CLEARANCE_STAGING"
        return "D_TRUE_NON_RESOURCE_MAPF"

    for timestep in range(manifest.max_episode_steps):
        if grid.done:
            break
        step_started = time.perf_counter()
        proposals: list[int] = []
        root_records: list[dict[str, Any]] = []
        updated_commitments = list(commitments)
        for i in range(grid.num_agents):
            if grid.positions[i] == grid.goals[i]:
                proposals.append(WAIT)
                root_records.append({"agent": i, "source": "at_goal"})
                continue
            if not commitments[i].is_empty:
                proposals.append(commitments[i].next_action)
                root_records.append({"agent": i, "source": "commitment", "actions": commitments[i].actions})
                continue
            started = time.perf_counter()
            stats = searcher.search(grid, focal_agent=i)
            elapsed = time.perf_counter() - started
            per_agent_latency[i].append(elapsed)
            replans += 1
            action = _argmax(stats.policy)
            pv = stats.principal_variation
            k = int(config["K"])
            new_commitment = TrajectoryCommitment(tuple(pv[:k])) if k else TrajectoryCommitment(())
            updated_commitments[i] = new_commitment
            proposals.append(action)
            root_records.append({
                "agent": i, "source": "puct", "visits": stats.visits,
                "q_values": stats.q_values, "policy": stats.policy,
                "principal_variation": pv, "latency_seconds": elapsed,
            })
        commitments = tuple(updated_commitments)
        resolved = protocol.resolve(
            grid, tuple(proposals), protocol_states, commitments, timestep=timestep
        )
        before = grid
        transition = pogema_block_both_step(before, resolved.actions)
        grid = transition.state
        protocol_states, commitments, post_events = protocol.advance_after_transition(
            before, grid, resolved.states, resolved.commitments, resolved.actions
        )
        tagged_events = [dict(event, timestep=timestep) for event in (*resolved.events, *post_events)]
        for tagged in tagged_events:
            if tagged["event"] == "GRANT_PENDING_CLEARANCE":
                pending_clearance_steps += 1
                blocker_classes = sorted({classify_cell(position) for _, position in tagged["blockers"]})
                tagged["blocking_categories"] = blocker_classes
                blocking_categories.update(blocker_classes)
            elif tagged["event"] == "PREPARATION_STARTED":
                blocker_classes = sorted({
                    classify_cell(position) for position in tagged["blocker_positions"]
                })
                tagged["blocking_categories"] = blocker_classes
                blocking_categories.update(blocker_classes)
                if tagged["blocker_positions"]:
                    pending_clearance_steps += 1
            elif tagged["event"] == "ACTIVE_CLEARANCE_EXCLUSION":
                category = classify_cell(tagged["destination"])
                tagged["blocking_categories"] = [category]
                blocking_categories.add(category)
        events.extend(tagged_events)

        active_by_resource: dict[int, list[int]] = {}
        for i, state in enumerate(resolved.states):
            if int(state.state) in (2, 4) and state.resource_id is not None:
                active_by_resource.setdefault(state.resource_id, []).append(i)
        for resource_id, owners in active_by_resource.items():
            if len(owners) > 1:
                invariant_violations.append({
                    "timestep": timestep, "kind": "DOUBLE_ACTIVE_OWNER",
                    "resource_id": resource_id, "agents": owners,
                })
        for tagged in tagged_events:
            if tagged["event"] != "GRANT_HOLD":
                continue
            owner = int(tagged["agent"])
            owner_state = resolved.states[owner]
            resource = protocol.by_id[int(tagged["resource_id"])]
            occupied = [
                (j, before.positions[j]) for j in range(before.num_agents)
                if j != owner and before.positions[j] in resource.exit_clearance(owner_state.entry_side)
            ]
            if occupied:
                invariant_violations.append({
                    "timestep": timestep, "kind": "GRANT_WITH_PREBLOCKED_EXIT",
                    "resource_id": resource.resource_id, "agent": owner,
                    "occupants": occupied,
                })
        for event in tagged_events:
            if event["event"] == "REQUEST":
                i = int(event["agent"])
                key = int(event["resource_id"]), int(event["side"])
                if last_entry_side[i] is not None and last_entry_side[i] != key:
                    oscillations += 1
                last_entry_side[i] = key
        for i in range(grid.num_agents):
            forced_wait = proposals[i] != WAIT and not transition.moved[i]
            if forced_wait:
                current_wait[i] += 1
                destination = (
                    before.positions[i][0] + ACTION_VECTORS[proposals[i]][0],
                    before.positions[i][1] + ACTION_VECTORS[proposals[i]][1],
                )
                if not any(
                    e.get("agent") == i or e.get("candidate") == i or i in e.get("contenders", ())
                    for e in tagged_events
                    if e["event"] in {
                        "ACTIVE_CLEARANCE_EXCLUSION", "GRANT_PENDING_CLEARANCE",
                        "PREPARE_CLEARANCE_EXCLUSION", "REQUEST_WAIT_PREPARATION",
                        "TENTATIVE_WINNER", "PREPARATION_STARTED", "YIELD_ACTION",
                    }
                ):
                    blocking_categories.add(classify_cell(destination))
            elif current_wait[i]:
                wait_bouts[i].append(current_wait[i])
                current_wait[i] = 0
            if arrival[i] is None and grid.positions[i] == grid.goals[i]:
                arrival[i] = timestep + 1
        step_elapsed = time.perf_counter() - step_started
        step_latencies.append(step_elapsed)
        total_tx += int(resolved.communication["global_transmit_bytes"])
        total_rx += int(resolved.communication["global_receive_bytes"])
        total_messages += int(resolved.communication["messages_transmitted"])
        trajectories.append({
            "timestep": timestep,
            "positions_before": before.positions,
            "proposed_actions": proposals,
            "executed_actions": resolved.actions,
            "positions_after": grid.positions,
            "moved": transition.moved,
            "collided": transition.collided,
            "invalid": transition.invalid,
            "protocol_states": [asdict(s) for s in protocol_states],
            "commitments": [asdict(c) for c in commitments],
            "root_search": root_records,
            "communication": resolved.communication,
            "serialized_message_hex": [message.hex() for message in resolved.serialized_messages],
            "global_step_latency_seconds": step_elapsed,
        })

    for i, length in enumerate(current_wait):
        if length:
            wait_bouts[i].append(length)
    steps = len(trajectories)
    success = grid.done
    tentative_winner_count = sum(event["event"] == "TENTATIVE_WINNER" for event in events)
    preparation_count = sum(event["event"] == "PREPARATION_STARTED" for event in events)
    preparation_success_count = sum(event["event"] == "PREPARATION_SUCCEEDED" for event in events)
    preparation_failure_count = sum(event["event"] == "PREPARATION_FAILED" for event in events)
    yield_steps = sum(event["event"] == "PREPARATION_YIELD_STEP" for event in events)
    yield_cell_moves = sum(
        sum(tuple(origin) != tuple(destination) for origin, destination in event["moves"])
        for event in events if event["event"] == "PREPARATION_YIELD_STEP"
    )
    hold_count = sum(event["event"] == "GRANT_HOLD" for event in events)
    release_count = sum(event["event"] == "RELEASE" for event in events)
    timeout_count = sum(event["event"] == "TIMEOUT_HALT" for event in events)
    if success:
        terminal_classification = "SUCCESS"
    elif invariant_violations:
        terminal_classification = "PROTOCOL_INVARIANT_VIOLATION"
    elif timeout_count:
        terminal_classification = "BOUNDED_SERVICE_ASSUMPTION_FAILURE"
    elif preparation_failure_count and not preparation_success_count:
        reasons = sorted({
            str(event["reason"]) for event in events if event["event"] == "PREPARATION_FAILED"
        })
        terminal_classification = "LOCAL_PREPARATION_FAILED_" + "+".join(reasons)
    elif preparation_count and not hold_count:
        terminal_classification = "PREPARATION_INCOMPLETE_NO_HOLD"
    elif blocking_categories:
        terminal_classification = "BLOCKED_MAPF_" + "+".join(sorted(blocking_categories))
    else:
        terminal_classification = "HORIZON_EXHAUSTED_NO_BLOCK_EVENT"
    soc = sum(value if value is not None else manifest.max_episode_steps for value in arrival)
    commit, dirty = _git_metadata(root)
    trajectory_path = run_dir / "trajectory.jsonl"
    event_path = run_dir / "events.jsonl"
    trajectory_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in trajectories), encoding="utf-8")
    event_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in events), encoding="utf-8")
    metrics = {
        "success": success,
        "makespan": steps,
        "SoC": soc,
        "arrival_steps": arrival,
        "oscillation_count": oscillations,
        "replan_count": replans,
        "wait_times": wait_bouts,
        "per_agent_planner_latency_seconds": per_agent_latency,
        "global_synchronous_step_latency_seconds": step_latencies,
        "communication": {"global_transmit_bytes": total_tx, "global_receive_bytes": total_rx, "messages_transmitted": total_messages},
        "terminal_classification": terminal_classification,
        "blocking_categories": sorted(blocking_categories),
        "pending_clearance_steps": pending_clearance_steps,
        "tentative_winner_count": tentative_winner_count,
        "preparation_count": preparation_count,
        "preparation_success_count": preparation_success_count,
        "preparation_failure_count": preparation_failure_count,
        "yield_steps": yield_steps,
        "yield_cell_moves": yield_cell_moves,
        "hold_count": hold_count,
        "release_count": release_count,
        "timeout_count": timeout_count,
        "protocol_invariant_violations": invariant_violations,
        "double_hold_count": sum(v["kind"] == "DOUBLE_ACTIVE_OWNER" for v in invariant_violations),
        "preblocked_exit_grant_count": sum(v["kind"] == "GRANT_WITH_PREBLOCKED_EXIT" for v in invariant_violations),
        "elrp_id_fallback_count": 0,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "git_worktree_dirty": dirty,
        "source_manifest_hash": _json_hash(source_manifest),
        "config_hash": config_hash,
        "map_hash": map_hash,
        "start_goal_hash": start_goal_hash,
        "trajectory_hash": _sha_bytes(trajectory_path.read_bytes()),
        "event_log_hash": _sha_bytes(event_path.read_bytes()),
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")

    registry = output_root / "run_registry.csv"
    row = {
        "run_id": run_id, "study": config["study"], "method": config["method"],
        "variant": config["variant"], "physical_instance_id": manifest.instance_id,
        "map_family": manifest.family, "map_hash": map_hash,
        "start_goal_hash": start_goal_hash, "M": manifest.num_agents, "seed": seed,
        "permutation_id": "", "K": config["K"], "reservation": config["reservation"],
        "aging": config["aging"], "search_budget": search_cfg["simulations"],
        "git_commit": commit, "config_hash": config_hash, "success": int(success),
        "makespan": steps, "SoC": soc, "oscillation_count": oscillations,
        "replan_count": replans, "wait_times": json.dumps(wait_bouts, separators=(",", ":")),
        "latency": json.dumps(step_latencies, separators=(",", ":")),
        "trajectory_path": str(trajectory_path.resolve()), "event_log_path": str(event_path.resolve()),
    }
    exists = registry.exists()
    with registry.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REGISTRY_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
    return run_dir
