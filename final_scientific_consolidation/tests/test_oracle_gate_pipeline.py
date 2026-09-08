from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from esp_dts.oracle_gate import GATE_METHODS, run_oracle_gate


class OracleGatePipelineTests(unittest.TestCase):
    def test_small_gate_writes_four_paired_diagnostics(self) -> None:
        config = {
            "schema_version": 1,
            "pogema_commit": "2e27a16af86fe47dfa62ab2f685a659ed5dc9910",
            "family": "bottleneck",
            "seeds": [801],
            "agent_counts": [2],
            "height": 7,
            "width": 9,
            "density": None,
            "obs_radius": 2,
            "max_episode_steps": 3,
            "collision_system": "block_both",
            "methods": list(GATE_METHODS),
            "search": {"simulations": 2, "max_depth": 2, "c_puct": 1.4, "gamma": 0.95, "temperature": 1.0},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            output = run_oracle_gate(config_path, root / "raw")
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["records"]), 4)
            self.assertEqual({record["method"] for record in payload["records"]}, set(GATE_METHODS))
            self.assertIn("upper-bound", payload["metadata"]["oracle_scope"])


if __name__ == "__main__":
    unittest.main()

