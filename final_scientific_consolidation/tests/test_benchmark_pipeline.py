"""Tests for the comparative benchmark execution pipeline."""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import tempfile
import unittest
from pathlib import Path

from esp_dts.benchmark import run_benchmark_suite


class BenchmarkPipelineTests(unittest.TestCase):
    def test_benchmark_suite_execution(self):
        config_path = Path("configs/benchmark_suite.json")
        if not config_path.exists():
            config_path = Path("revision_topjournal_v2/configs/benchmark_suite.json")
        self.assertTrue(config_path.exists())

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            # Fast test setup
            cfg["methods"] = ["bfs_greedy", "static_puct", "esp_dts_heuristic", "centralized_joint_oracle"]
            cfg["instances"] = [
                {"family": "random", "seed": 101, "height": 6, "width": 6, "num_agents": 2, "density": 0.0}
            ]
            cfg["max_episode_steps"] = 6
            cfg["search"]["simulations"] = 4
            cfg["search"]["max_depth"] = 2

            test_cfg_path = tmp_path / "test_benchmark.json"
            test_cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

            results_path = run_benchmark_suite(test_cfg_path, tmp_path / "bench_out")
            self.assertTrue(results_path.exists())

            data = json.loads(results_path.read_text(encoding="utf-8"))
            self.assertEqual(len(data["records"]), 4)
            self.assertIn("config_sha256", data["metadata"])
            for rec in data["records"]:
                self.assertIn("makespan_steps", rec)
                self.assertIn("deadlock_steps", rec)
                self.assertIn("relabelling_invariant", rec)


if __name__ == "__main__":
    unittest.main()
