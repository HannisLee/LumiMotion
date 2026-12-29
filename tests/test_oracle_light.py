"""真值灯方向必须显式声明，且不能混进零真值的结果。不需要 GPU。"""

import argparse
import json
from pathlib import Path
import tempfile
import unittest

import yaml

from pipeline.config import configure
from pipeline.lighting import write_direction_table

ROOT = Path(__file__).resolve().parents[1]


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


class OracleLight(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        for name, flag in (("true", True), ("est", False)):
            meta = dict(gt_read=flag, gt_directions_used=flag, frames={})
            (self.dir / f"{name}.json").write_text(json.dumps(meta))

    def tearDown(self):
        self.tmp.cleanup()

    def run_config(self, role, table, out):
        config = yaml.safe_load((ROOT / "configs/p2_moving_light.yaml").read_text())
        path = str(self.dir / f"{table}.json")
        config.update(
            arm_role=role, pbr_mixed_lights_path=path, init_test_directions=path, model_path=str(self.dir / out / "m")
        )
        parser = Parser()
        configure(parser, config)
        return parser.get_default("gt_read")

    def test_declared_runs_pass(self):
        self.assertIs(self.run_config("oracle_light", "true", "x_ORACLE"), True)
        self.assertIs(self.run_config("estimated_light", "est", "x"), False)

    def test_true_directions_need_declaration(self):
        with self.assertRaisesRegex(ValueError, "不一致"):
            self.run_config("estimated_light", "true", "x")
        with self.assertRaisesRegex(ValueError, "不一致"):
            self.run_config("oracle_light", "est", "x_ORACLE")

    def test_output_path_and_role(self):
        with self.assertRaisesRegex(ValueError, "ORACLE"):
            self.run_config("oracle_light", "true", "x")
        with self.assertRaisesRegex(ValueError, "arm_role"):
            self.run_config("other", "est", "x")

    def test_table_keeps_declaration(self):
        records = {"0001": {"light_dir_world": [0, 0, 1]}}
        for meta, flag in (({}, False), (dict(gt_read=True, gt_directions_used=True), True)):
            out = self.dir / f"t{flag}.json"
            write_direction_table(out, records, {"0001": [0, 0, 1]}, meta)
            data = json.loads(out.read_text())
            self.assertIs(data["gt_read"], flag)
            self.assertIs(data["gt_directions_used"], flag)


if __name__ == "__main__":
    unittest.main()
