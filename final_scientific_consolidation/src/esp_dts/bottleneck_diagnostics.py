"""Step-level diagnostics for the frozen pre-redesign bottleneck controller.

This module does not change ESP-DTS decisions.  It replays the exact
``esp_dts_heuristic`` benchmark controller while recording enough state to
explain the theorem/experiment contradiction.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .arbitration import ExchangeableArbitrator
from .diagnostic_evaluators import HeuristicCommitmentEvaluator
from .environment import ACTION_VECTORS, GridState, WAIT
from .manifests import (
    InstanceManifest,
    generate_bottleneck_manifest,
    generate_corridor_manifest,
    save_manifest,
)
from .pilot import _active_actions_to_original, _argmax, _tokens
from .pogema_adapter import POGEMA_COMMIT, PogemaAdapter, pogema_block_both_step
from .search import DecentralizedPUCT, RootStatistics


TAXONOMY_CLASSES = (
    "MUTUAL_WAIT",
    "COLLISION_CYCLE",
    "PRIORITY_STARVATION",
    "COMMITMENT_OSCILLATION",
    "STALE_COMMITMENT",
    "SEARCH_DEPTH_FAILURE",
    "SEARCH_BUDGET_FAILURE",
    "MODEL_PREDICTION_ERROR",
    "RESOURCE_RELEASE_FAILURE",
    "GOAL_BLOCKING",
    "ARBITRATION_NOT_APPLIED",
    "ENVIRONMENT_SEMANTICS",
    "OTHER",
)


@dataclass(frozen=True)
class DiagnosticSummary:
    instance_id: str
    family: str
    seed: int
    method: str
    success: bool
    steps: int
    reached_agents: int
    primary_class: str
    mutual_wait_steps: int
    collision_steps: int
    arbitration_changed_steps: int
    arbitration_blocked_winner_steps: int
    all_wait_proposal_steps: int
    all_wait_action_steps: int
    max_no_progress_streak: int
    trajectory_file: str
    visualization_file: str


def _intended_cells(state: GridState, actions: Sequence[int]) -> tuple[tuple[int, int], ...]:
    cells: list[tuple[int, int]] = []
    for index, action in enumerate(actions):
        if action == WAIT or state.positions[index] == state.goals[index]:
            cells.append(state.positions[index])
        else:
            dr, dc = ACTION_VECTORS[action]
            row, col = state.positions[index]
            cells.append((row + dr, col + dc))
    return tuple(cells)


def _conflict_components(state: GridState, actions: Sequence[int]) -> list[list[int]]:
    intended = _intended_cells(state, actions)
    parent = list(range(state.num_agents))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    has_edge = [False] * state.num_agents
    for i in range(state.num_agents):
        for j in range(i + 1, state.num_agents):
            vertex = intended[i] == intended[j]
            swap = (
                intended[i] == state.positions[j]
                and intended[j] == state.positions[i]
                and intended[i] != state.positions[i]
            )
            if vertex or swap:
                union(i, j)
                has_edge[i] = True
                has_edge[j] = True

    groups: dict[int, list[int]] = {}
    for index, flag in enumerate(has_edge):
        if flag:
            groups.setdefault(find(index), []).append(index)
    return list(groups.values())


def _stats_payload(stats: RootStatistics) -> dict[str, list[float] | list[int]]:
    return {
        "visits": list(stats.visits),
        "q_values": list(stats.q_values),
        "policy": list(stats.policy),
    }


def _classify(
    *,
    steps: int,
    mutual_wait_steps: int,
    collision_steps: int,
    arbitration_blocked_winner_steps: int,
    max_no_progress_streak: int,
) -> str:
    if steps and mutual_wait_steps >= max(2, steps // 2):
        return "MUTUAL_WAIT"
    if steps and collision_steps >= max(2, steps // 2):
        return "COLLISION_CYCLE"
    if arbitration_blocked_winner_steps > 0:
        return "ENVIRONMENT_SEMANTICS"
    if max_no_progress_streak >= 4:
        return "OTHER"
    return "OTHER"


def _svg_trajectory(
    manifest: InstanceManifest,
    histories: dict[int, list[tuple[int, int]]],
    output_path: Path,
    title: str,
) -> None:
    cell = 34
    margin = 36
    legend_height = 54
    width = manifest.width * cell + 2 * margin
    height = manifest.height * cell + 2 * margin + legend_height
    colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{margin}" y="22" font-family="Arial" font-size="15" font-weight="bold">{title}</text>',
    ]
    for row in range(manifest.height):
        for col in range(manifest.width):
            x = margin + col * cell
            y = margin + row * cell
            fill = "#30343B" if (row, col) in manifest.obstacles else "#F7F7F7"
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{fill}" stroke="#C8C8C8" stroke-width="1"/>'
            )
    for agent, path in sorted(histories.items()):
        color = colors[agent % len(colors)]
        points = " ".join(
            f"{margin + col * cell + cell / 2:.1f},{margin + row * cell + cell / 2:.1f}"
            for row, col in path
        )
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round" opacity="0.82"/>'
        )
        start_row, start_col = manifest.agents_xy[agent]
        goal_row, goal_col = manifest.targets_xy[agent]
        start_x = margin + start_col * cell + cell / 2
        start_y = margin + start_row * cell + cell / 2
        goal_x = margin + goal_col * cell + cell / 2
        goal_y = margin + goal_row * cell + cell / 2
        parts.append(f'<circle cx="{start_x}" cy="{start_y}" r="6" fill="{color}"/>')
        parts.append(
            f'<rect x="{goal_x - 6}" y="{goal_y - 6}" width="12" height="12" fill="white" stroke="{color}" stroke-width="3"/>'
        )
        legend_x = margin + (agent % 4) * 145
        legend_y = margin + manifest.height * cell + 30 + (agent // 4) * 20
        parts.append(f'<line x1="{legend_x}" y1="{legend_y}" x2="{legend_x + 22}" y2="{legend_y}" stroke="{color}" stroke-width="4"/>')
        parts.append(
            f'<text x="{legend_x + 28}" y="{legend_y + 5}" font-family="Arial" font-size="12">agent {agent}</text>'
        )
    parts.append("</svg>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(parts), encoding="utf-8")


def diagnose_episode(
    manifest: InstanceManifest,
    search_config: dict[str, Any],
    output_directory: Path,
    figure_directory: Path,
) -> DiagnosticSummary:
    """Replay the frozen heuristic ESP-DTS controller and write JSONL diagnostics."""

    method = "esp_dts_heuristic_pre_redesign"
    tokens = _tokens(manifest.seed, manifest.num_agents)
    evaluator = HeuristicCommitmentEvaluator(
        transition=pogema_block_both_step,
        horizon=int(search_config.get("commitment_horizon", 4)),
    )
    searcher = DecentralizedPUCT(
        evaluator=evaluator,
        simulations=int(search_config.get("simulations", 16)),
        max_depth=int(search_config.get("max_depth", 4)),
        c_puct=float(search_config.get("c_puct", 1.4)),
        gamma=float(search_config.get("gamma", 0.95)),
        temperature=float(search_config.get("temperature", 0.2)),
        transition=pogema_block_both_step,
    )
    arbitrator = ExchangeableArbitrator(lambda_age=float(search_config.get("lambda_age", 0.5)))
    adapter = PogemaAdapter(manifest)
    adapter.reset()

    output_directory.mkdir(parents=True, exist_ok=True)
    trace_path = output_directory / f"{manifest.family}_{manifest.instance_id}.jsonl"
    waiting_ages = [0] * manifest.num_agents
    no_progress_ages = [0] * manifest.num_agents
    reached: set[int] = set()
    histories = {index: [position] for index, position in enumerate(manifest.agents_xy)}
    records: list[dict[str, Any]] = []
    mutual_wait_steps = 0
    collision_steps = 0
    arbitration_changed_steps = 0
    arbitration_blocked_winner_steps = 0
    all_wait_proposal_steps = 0
    all_wait_action_steps = 0
    no_progress_streak = 0
    max_no_progress_streak = 0

    for timestep in range(manifest.max_episode_steps):
        active = adapter.active_grid_state(tokens)
        if not active.original_indices:
            break
        state = active.state
        active_wait = [waiting_ages[index] for index in active.original_indices]
        root_commitments = evaluator.initial_commitments(state)
        priors, _ = evaluator.evaluate(state)
        root_statistics: list[RootStatistics] = []
        proposed: list[int] = []
        predicted_actions: list[list[int]] = []
        for focal in range(state.num_agents):
            stats = searcher.search(state, focal_agent=focal)
            root_statistics.append(stats)
            focal_action = _argmax(stats.policy)
            proposed.append(focal_action)
            predicted_actions.append(
                [
                    focal_action if other == focal else root_commitments[other].next_action
                    for other in range(state.num_agents)
                ]
            )

        proposed_tuple = tuple(proposed)
        conflicts = _conflict_components(state, proposed_tuple)
        arbitration = arbitrator.arbitrate(state, proposed_tuple, active_wait)
        arbitration_actions = arbitration.joint_actions
        predicted_step = pogema_block_both_step(state, arbitration_actions)
        executed_actions = tuple(
            arbitration_actions[index] if predicted_step.moved[index] else WAIT
            for index in range(state.num_agents)
        )
        changed = arbitration_actions != proposed_tuple
        all_wait_proposed = all(action == WAIT for action in proposed_tuple)
        all_wait_after = all(action == WAIT for action in arbitration_actions)
        no_progress = predicted_step.state.positions == state.positions
        collision = any(predicted_step.collided)
        blocked_winner = any(
            arbitration.winners[index]
            and proposed_tuple[index] != WAIT
            and not predicted_step.moved[index]
            for index in range(state.num_agents)
        )

        all_wait_proposal_steps += int(all_wait_proposed)
        all_wait_action_steps += int(all_wait_after)
        mutual_wait_steps += int(all_wait_proposed or all_wait_after)
        collision_steps += int(collision)
        arbitration_changed_steps += int(changed)
        arbitration_blocked_winner_steps += int(blocked_winner)
        no_progress_streak = no_progress_streak + 1 if no_progress else 0
        max_no_progress_streak = max(max_no_progress_streak, no_progress_streak)

        original_actions = _active_actions_to_original(
            arbitration_actions, active.original_indices, manifest.num_agents
        )
        _, rewards, terminated, truncated, _ = adapter.step(original_actions)
        padding = manifest.obs_radius
        absolute_after = adapter.env.unwrapped.get_agents_xy()
        actual_after_by_original = {
            original: (absolute_after[original][0] - padding, absolute_after[original][1] - padding)
            for original in active.original_indices
        }

        agent_records: list[dict[str, Any]] = []
        for local, original in enumerate(active.original_indices):
            moved = predicted_step.moved[local]
            reached_now = bool(terminated[original])
            if reached_now:
                reached.add(original)
            if reached_now or moved:
                no_progress_ages[original] = 0
            else:
                no_progress_ages[original] += 1
            waiting_ages[original] = arbitration.next_waiting_ages[local]
            histories[original].append(predicted_step.state.positions[local])
            deterministic_priority = -float(
                abs(state.positions[local][0] - state.goals[local][0])
                + abs(state.positions[local][1] - state.goals[local][1])
            )
            commitment = root_commitments[local]
            agent_records.append(
                {
                    "agent_id_for_logging_only": original,
                    "position": list(state.positions[local]),
                    "goal": list(state.goals[local]),
                    "proposed_action": proposed_tuple[local],
                    "arbitrated_action": arbitration_actions[local],
                    "executed_action": executed_actions[local],
                    "search_generated_commitment": list(commitment.actions),
                    "execution_commitment": None,
                    "commitment_age": None,
                    "priority_token": tokens[original],
                    "wait_age_before": active_wait[local],
                    "wait_age_after_algorithm": arbitration.next_waiting_ages[local],
                    "observed_no_progress_age_after": no_progress_ages[original],
                    "deterministic_priority_component": deterministic_priority,
                    "final_priority": arbitration.priorities[local],
                    "winner": arbitration.winners[local],
                    "loser": arbitration.conflicted[local] and not arbitration.winners[local],
                    "conflicted": arbitration.conflicted[local],
                    "puct_root": _stats_payload(root_statistics[local]),
                    "policy_logits": None,
                    "policy_prior": list(priors[local]),
                    "predicted_teammate_actions": predicted_actions[local],
                    "collision_event": predicted_step.collided[local],
                    "commitment_violation": "not_applicable_no_execution_commitment",
                    "replanning_event": True,
                    "reached_on_step": reached_now,
                    "reward": float(rewards[original]),
                    "truncated": bool(truncated[original]),
                }
            )

        record = {
            "t": timestep,
            "family": manifest.family,
            "instance_id": manifest.instance_id,
            "active_original_indices": list(active.original_indices),
            "agents": agent_records,
            "resource_conflict_sets": [
                [active.original_indices[local] for local in component]
                for component in conflicts
            ],
            "winner_ids": [
                active.original_indices[index]
                for index, flag in enumerate(arbitration.winners)
                if flag and arbitration.conflicted[index]
            ],
            "loser_ids": [
                active.original_indices[index]
                for index, flag in enumerate(arbitration.winners)
                if not flag
            ],
            "positions_after_internal_transition": [list(position) for position in predicted_step.state.positions],
            "positions_after_environment": {
                str(index): list(position) for index, position in actual_after_by_original.items()
            },
            "arbitration_changed_proposals": changed,
            "arbitration_blocked_winner": blocked_winner,
            "collision_event": collision,
            "deadlock_flag_no_progress": no_progress,
            "all_wait_proposals": all_wait_proposed,
            "all_wait_after_arbitration": all_wait_after,
            "no_progress_streak": no_progress_streak,
            "commitment_protocol_status": "search-only regeneration; no persistent execution commitment",
            "on_target_mode": "finish (implicit pinned POGEMA default)",
        }
        records.append(record)
        if len(reached) == manifest.num_agents:
            break

    trace_path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    steps = len(records)
    primary = _classify(
        steps=steps,
        mutual_wait_steps=mutual_wait_steps,
        collision_steps=collision_steps,
        arbitration_blocked_winner_steps=arbitration_blocked_winner_steps,
        max_no_progress_streak=max_no_progress_streak,
    )
    figure_path = figure_directory / f"{manifest.family}_{manifest.instance_id}.svg"
    _svg_trajectory(
        manifest,
        histories,
        figure_path,
        f"Pre-redesign ESP-DTS diagnostic: {manifest.family}, class={primary}",
    )
    return DiagnosticSummary(
        instance_id=manifest.instance_id,
        family=manifest.family,
        seed=manifest.seed,
        method=method,
        success=len(reached) == manifest.num_agents,
        steps=steps,
        reached_agents=len(reached),
        primary_class=primary,
        mutual_wait_steps=mutual_wait_steps,
        collision_steps=collision_steps,
        arbitration_changed_steps=arbitration_changed_steps,
        arbitration_blocked_winner_steps=arbitration_blocked_winner_steps,
        all_wait_proposal_steps=all_wait_proposal_steps,
        all_wait_action_steps=all_wait_action_steps,
        max_no_progress_streak=max_no_progress_streak,
        trajectory_file=str(trace_path.resolve()),
        visualization_file=str(figure_path.resolve()),
    )


def run_bottleneck_diagnostics(
    config_path: Path,
    output_directory: Path,
    taxonomy_path: Path,
    figure_directory: Path,
) -> Path:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("pogema_commit") != POGEMA_COMMIT:
        raise ValueError("Diagnostic config does not match the pinned POGEMA commit")
    output_directory.mkdir(parents=True, exist_ok=True)
    manifests_directory = output_directory / "manifests"
    manifests_directory.mkdir(parents=True, exist_ok=True)
    summaries: list[DiagnosticSummary] = []
    for item in config.get("instances", []):
        family = item.get("family")
        if family == "corridor":
            manifest = generate_corridor_manifest(
                seed=int(item["seed"]),
                num_agents=int(item.get("num_agents", 2)),
                obs_radius=int(config.get("obs_radius", 3)),
                max_episode_steps=int(config.get("max_episode_steps", 48)),
            )
        elif family == "bottleneck":
            manifest = generate_bottleneck_manifest(
                seed=int(item["seed"]),
                num_agents=int(item.get("num_agents", 4)),
                obs_radius=int(config.get("obs_radius", 3)),
                max_episode_steps=int(config.get("max_episode_steps", 48)),
            )
        else:
            continue
        save_manifest(manifest, manifests_directory / f"{manifest.instance_id}.json")
        summaries.append(
            diagnose_episode(
                manifest,
                config.get("search", {}),
                output_directory / "trajectories",
                figure_directory,
            )
        )

    taxonomy_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(DiagnosticSummary.__dataclass_fields__)
    with taxonomy_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(asdict(summary) for summary in summaries)

    payload = {
        "metadata": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "config_path": str(config_path.resolve()),
            "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "pogema_commit": POGEMA_COMMIT,
            "python": sys.version,
            "platform": platform.platform(),
            "taxonomy_classes": list(TAXONOMY_CLASSES),
            "frozen_controller": "esp_dts_heuristic from benchmark.py before redesign",
        },
        "config": config,
        "summaries": [asdict(summary) for summary in summaries],
    }
    summary_path = output_directory / "diagnostic_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return summary_path
