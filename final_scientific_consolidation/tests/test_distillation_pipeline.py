"""Tests for the end-to-end distillation training experiment runner."""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import tempfile
import unittest
from pathlib import Path

from esp_dts.nn.train_distillation import run_distillation_experiment


class DistillationPipelineTests(unittest.TestCase):
    def test_end_to_end_distillation_experiment(self):
        config_path = Path("configs/distillation_pipeline.json")
        if not config_path.exists():
            config_path = Path("revision_topjournal_v2/configs/distillation_pipeline.json")
        self.assertTrue(config_path.exists())

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            # Create a fast test configuration
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            cfg["num_iterations"] = 2
            cfg["episodes_per_iteration"] = 1
            cfg["search"]["simulations"] = 4
            cfg["search"]["max_depth"] = 2
            cfg["training"]["epochs_per_iteration"] = 1
            cfg["max_episode_steps"] = 8

            test_cfg_path = tmp_path / "test_config.json"
            test_cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

            results_path = run_distillation_experiment(test_cfg_path, tmp_path / "output")
            self.assertTrue(results_path.exists())

            data = json.loads(results_path.read_text(encoding="utf-8"))
            self.assertEqual(len(data["metrics_log"]), 2)
            self.assertIn("config_sha256", data["metadata"])
            self.assertTrue((tmp_path / "output" / "checkpoints" / "model_iter_0.pt").exists())
            self.assertTrue((tmp_path / "output" / "checkpoints" / "model_iter_1.pt").exists())


if __name__ == "__main__":
    unittest.main()
