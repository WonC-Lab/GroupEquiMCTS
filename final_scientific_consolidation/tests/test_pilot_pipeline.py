from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from esp_dts.pilot import run_smoke_pilot


class PilotPipelineTests(unittest.TestCase):
    def test_one_instance_pipeline_saves_paired_raw_records(self) -> None:
        config = {
            "schema_version": 1,
            "pogema_commit": "2e27a16af86fe47dfa62ab2f685a659ed5dc9910",
            "family": "random",
            "seeds": [701],
            "agent_counts": [2],
            "height": 7,
            "width": 7,
            "density": 0.1,
            "obs_radius": 2,
            "max_episode_steps": 4,
            "collision_system": "block_both",
            "search": {
                "simulations": 2,
                "max_depth": 2,
                "c_puct": 1.4,
                "gamma": 0.95,
                "temperature": 1.0,
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            output_path = run_smoke_pilot(config_path, root / "raw")
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertIn("NOT FOR PERFORMANCE CLAIMS", payload["metadata"]["status"])
            self.assertEqual(len(payload["records"]), 3)
            self.assertEqual(
                {record["method"] for record in payload["records"]},
                {"heuristic_greedy", "static_teammate_puct", "heuristic_intention_puct"},
            )
            self.assertEqual(len(list((root / "raw" / "instances").glob("*.json"))), 1)


if __name__ == "__main__":
    unittest.main()

