"""Search-Policy Distillation Training Pipeline for ESP-DTS.

Executes iterative self-play data collection and multi-objective GNN distillation.
Saves model checkpoints, metrics, and complete configuration provenance.
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import torch

from ..manifests import generate_random_manifest, save_manifest
from ..pogema_adapter import POGEMA_COMMIT
from .evaluator_adapter import NeuralEvaluator
from .models import EquivariantPolicyValueNet
from .self_play import collect_self_play_episode
from .training import DistillationLoss, DistillationTrainer, TrainingSample


def run_distillation_experiment(config_path: Path, output_directory: Path) -> Path:
    """Run an end-to-end distillation training experiment from a JSON configuration."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    
    device = "cuda" if torch.cuda.is_available() and config.get("use_cuda", True) else "cpu"
    torch.manual_seed(int(config.get("seed", 42)))

    output_directory.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = output_directory / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    # Initialize model
    model_cfg = config.get("model", {})
    model = EquivariantPolicyValueNet(
        hidden_dim=int(model_cfg.get("hidden_dim", 64)),
        num_layers=int(model_cfg.get("num_layers", 2)),
        num_heads=int(model_cfg.get("num_heads", 4)),
        obs_radius=int(config.get("obs_radius", 3)),
    ).to(device)

    # Initialize loss and trainer
    loss_cfg = config.get("loss", {})
    loss_fn = DistillationLoss(
        c_value=float(loss_cfg.get("c_value", 0.5)),
        lambda_safe_kl=float(loss_cfg.get("lambda_safe_kl", 0.1)),
        c_entropy=float(loss_cfg.get("c_entropy", 0.01)),
    )

    train_cfg = config.get("training", {})
    trainer = DistillationTrainer(
        model=model,
        learning_rate=float(train_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
        loss_fn=loss_fn,
        device=device,
    )

    # Training loop
    num_iterations = int(config.get("num_iterations", 5))
    episodes_per_iter = int(config.get("episodes_per_iteration", 2))
    epochs_per_iter = int(train_cfg.get("epochs_per_iteration", 3))

    metrics_log: list[dict[str, Any]] = []
    started_time = time.perf_counter()

    for iteration in range(num_iterations):
        evaluator = NeuralEvaluator(model, device=device, temperature=1.0)
        iter_samples: list[TrainingSample] = []

        # 1. Collect self-play data
        for ep in range(episodes_per_iter):
            seed = int(config.get("seed", 42)) + iteration * 100 + ep
            manifest = generate_random_manifest(
                seed=seed,
                height=int(config.get("height", 8)),
                width=int(config.get("width", 8)),
                num_agents=int(config.get("num_agents", 4)),
                density=float(config.get("density", 0.1)),
                obs_radius=int(config.get("obs_radius", 3)),
                max_episode_steps=int(config.get("max_episode_steps", 32)),
                collision_system=str(config.get("collision_system", "block_both")),
            )
            samples = collect_self_play_episode(manifest, evaluator, config.get("search", {}))
            iter_samples.extend(samples)

        # 2. Distillation training over collected dataset
        iter_loss_total = 0.0
        iter_loss_policy = 0.0
        iter_loss_value = 0.0
        iter_loss_safe = 0.0
        step_count = 0

        for _ in range(epochs_per_iter):
            for sample in iter_samples:
                metrics = trainer.train_step(sample)
                iter_loss_total += metrics["loss_total"]
                iter_loss_policy += metrics["loss_policy"]
                iter_loss_value += metrics["loss_value"]
                iter_loss_safe += metrics["loss_safe_kl"]
                step_count += 1

        avg_loss = iter_loss_total / max(step_count, 1)
        avg_policy_loss = iter_loss_policy / max(step_count, 1)
        avg_value_loss = iter_loss_value / max(step_count, 1)
        avg_safe_loss = iter_loss_safe / max(step_count, 1)

        iter_record = {
            "iteration": iteration,
            "collected_samples": len(iter_samples),
            "training_steps": step_count,
            "avg_loss_total": avg_loss,
            "avg_loss_policy": avg_policy_loss,
            "avg_loss_value": avg_value_loss,
            "avg_loss_safe_kl": avg_safe_loss,
        }
        metrics_log.append(iter_record)

        # Save checkpoint
        ckpt_path = checkpoints_dir / f"model_iter_{iteration}.pt"
        torch.save(model.state_dict(), ckpt_path)

    # Save final results summary
    total_runtime = time.perf_counter() - started_time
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
            "total_runtime_seconds": total_runtime,
        },
        "config": config,
        "metrics_log": metrics_log,
    }

    results_path = output_directory / "distillation_results.json"
    results_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return results_path
