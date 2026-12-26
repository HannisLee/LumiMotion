"""tools/ 下三个小工具的测试（标准库 unittest，不用 GPU、不联网）。

运行：python tests/test_tools.py
编号测试一律通过 LM_OUTPUT_ROOT、LM_DOC_ROOT 指向临时目录。
转写脚本的分段测试需要 numpy，没有时自动跳过。
"""

from __future__ import annotations

from contextlib import redirect_stderr
from datetime import datetime, timezone
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(TOOLS))

import gpu_status  # noqa: E402
import new_experiment  # noqa: E402
import transcribe_meeting  # noqa: E402

NUM_PROCS = 20
FIXED_NOW = datetime(2030, 1, 2, 12, 0, tzinfo=timezone.utc)

# 子进程先完成导入，再一起等开始信号，尽量让 20 个进程同时抢号
WORKER = """
import os, sys, time
sys.path.insert(0, sys.argv[1])
import new_experiment
go, ready = sys.argv[2], sys.argv[3]
open(ready, "w").close()
deadline = time.time() + 30
while not os.path.exists(go):
    if time.time() > deadline:
        raise SystemExit("等待开始信号超时")
    time.sleep(0.001)
raise SystemExit(new_experiment.main(sys.argv[4:]))
"""


class TempRootTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="lm_tools_test_")
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.output = self.tmp / "output"
        self.doc = self.tmp / "DOC"
        self.env = dict(
            os.environ,
            LM_OUTPUT_ROOT=str(self.output),
            LM_DOC_ROOT=str(self.doc),
            PYTHONDONTWRITEBYTECODE="1",
        )

    def allocate(self, **kwargs):
        params = dict(
            dataset="hotdog",
            feature="seed0",
            title="标题",
            output_root=self.output,
            doc_root=self.doc,
            now_utc=FIXED_NOW,
        )
        params.update(kwargs)
        return new_experiment.allocate_experiment(**params)


class ConcurrentAllocationTest(TempRootTest):
    def test_20_processes_get_unique_ids_without_overwrite(self):
        go = self.tmp / "go"
        procs, ready = [], []
        for i in range(NUM_PROCS):
            flag = self.tmp / f"ready{i}"
            ready.append(flag)
            # 所有进程用相同的数据集和标题，撞号就会直接表现为同一路径
            argv = [
                sys.executable, "-c", WORKER, str(TOOLS), str(go), str(flag),
                "--dataset", "hotdog", "--feature", f"worker{i:02d}",
                "--title", "并发", "--json",
            ]
            procs.append(
                subprocess.Popen(
                    argv, env=self.env, text=True, encoding="utf-8",
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                )
            )
        try:
            for _ in range(3000):
                if all(f.exists() for f in ready):
                    break
                self.assertTrue(all(p.poll() is None for p in procs), "有子进程提前退出")
                subprocess.run(["sleep", "0.01"], check=True)
            self.assertTrue(all(f.exists() for f in ready), "子进程没有全部就绪")
            go.touch()
            outs = [p.communicate(timeout=40) for p in procs]
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
                    p.communicate()

        for p, (_, err) in zip(procs, outs):
            self.assertEqual(p.returncode, 0, err)
        results = [json.loads(out) for out, _ in outs]

        ids = [r["exp_id"] for r in results]
        self.assertEqual(len(set(ids)), NUM_PROCS, f"出现重号：{sorted(ids)}")
        for key in ("output_dir", "readme_path", "doc_path", "lock_dir"):
            self.assertEqual(len({r[key] for r in results}), NUM_PROCS, key)
        for i, r in enumerate(results):
            readme = Path(r["readme_path"])
            doc = Path(r["doc_path"])
            self.assertTrue(readme.is_relative_to(self.output))
            self.assertTrue(doc.is_relative_to(self.doc))
            self.assertIn(f"worker{i:02d}", readme.read_text(encoding="utf-8"))
            self.assertIn(f"worker{i:02d}", doc.read_text(encoding="utf-8"))
        self.assertEqual(len(list((self.output / ".locks").iterdir())), NUM_PROCS)
        self.assertEqual(len(list((self.doc / "实验").iterdir())), NUM_PROCS)
        dirs = [p for p in self.output.iterdir() if p.name != ".locks"]
        self.assertEqual(len(dirs), NUM_PROCS)


class NumberingAndOverwriteTest(TempRootTest):
    def test_existing_doc_is_not_overwritten(self):
        doc = self.doc / "实验" / "0102-01-标题.md"
        doc.parent.mkdir(parents=True)
        doc.write_text("原有内容", encoding="utf-8")
        for dry_run in (True, False):  # 文档已占用的号要跳过，不能覆盖
            self.assertEqual(self.allocate(dry_run=dry_run)["exp_id"], "0102-02")
            self.assertEqual(doc.read_text(encoding="utf-8"), "原有内容")
        self.assertFalse((self.output / "0102-01-hotdog-seed0").exists())

    def test_numbers_used_by_any_doc_folder_are_skipped(self):
        other = self.doc / "规划" / "0102-07-别的事.md"
        other.parent.mkdir(parents=True)
        other.write_text("规划", encoding="utf-8")
        self.assertEqual(self.allocate()["exp_id"], "0102-08")

    def test_exclusive_write_refuses_existing_file(self):
        path = self.tmp / "README.md"
        path.write_text("原有内容", encoding="utf-8")
        with self.assertRaisesRegex(FileExistsError, "拒绝覆盖"):
            new_experiment._write_exclusive(path, "新内容", "README.md")
        self.assertEqual(path.read_text(encoding="utf-8"), "原有内容")

    def test_used_prefix_is_skipped_and_old_files_kept(self):
        old = self.output / "0102-07-别的名字"
        old.mkdir(parents=True)
        (old / "README.md").write_text("原有内容", encoding="utf-8")
        self.assertEqual(self.allocate()["exp_id"], "0102-08")
        # 同样的参数再申请一次得到新号，不动上一次的目录
        first = self.output / "0102-08-hotdog-seed0" / "README.md"
        before = first.read_bytes()
        self.assertEqual(self.allocate()["exp_id"], "0102-09")
        self.assertEqual(first.read_bytes(), before)
        self.assertEqual((old / "README.md").read_text(encoding="utf-8"), "原有内容")

    def test_smoke_and_dry_run(self):
        preview = self.allocate(dry_run=True)
        self.assertEqual(preview["exp_id"], "0102-01")
        self.assertFalse(self.output.exists())
        self.assertFalse(self.doc.exists())
        smoke = self.allocate(smoke=True, title=None)
        self.assertEqual(Path(smoke["output_dir"]).parent, self.output / "smoke_test")
        self.assertIsNone(smoke["doc_path"])
        self.assertFalse(self.doc.exists())
        self.assertEqual(self.allocate()["exp_id"], "0102-02")


class GitCommitTest(unittest.TestCase):
    def test_slow_git_does_not_fail_allocation(self):
        timeout = subprocess.TimeoutExpired("git", 30)
        with mock.patch.object(new_experiment.subprocess, "run", side_effect=timeout):
            self.assertEqual(new_experiment._get_git_commit(), "待填")


class GpuStatusParseTest(unittest.TestCase):
    def test_launch_rules(self):
        stdout = (
            "0, U0, A40, 46068, 100, 45968, 0\n"
            "1, U1, A40, 46068, 40000, 6068, 90\n"
            "2, U2, A40, 46068, 3000, 43068, 50\n"
            "__COMPUTE_APPS__\n"
            "U2, 11, python, 1000\nU2, 12, python, 1000\nU2, 13, python, 1000\n"
            "U1, 99, python, 40000\n"
            "__PS_USERS__\n"
            "11 me\n12 me\n13 me\n99 other\n"
        )
        gpus = gpu_status.parse_probe_output(stdout, current_user="me", need_gb=8)
        self.assertEqual([g.can_launch for g in gpus], [True, False, False])
        self.assertEqual((gpus[1].own_procs, gpus[1].other_procs), (0, 1))
        self.assertEqual((gpus[2].own_procs, gpus[2].other_procs), (3, 0))

    def test_ssh_failure_is_reported(self):
        failed = subprocess.CompletedProcess([], 255, "", "Connection refused")
        with mock.patch.object(gpu_status.subprocess, "run", return_value=failed):
            result = gpu_status.query_host("38", "me", 0, 1, local_hostname="garuda")
        self.assertFalse(result.ok)
        self.assertIn("Connection refused", result.error)


class TranscribeTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("numpy"), "需要 numpy")
    def test_segments_cover_over_one_hour_without_gap(self):
        import numpy as np

        sr = 1000  # 降低采样率只为让测试快，分段逻辑与采样率无关
        rng = np.random.default_rng(0)
        wav = rng.normal(0, 0.1, size=3700 * sr + 123).astype(np.float32)
        wav[20 * sr : 21 * sr] = 0  # 停顿应被选为第一个切点
        wav[600 * sr : 700 * sr] = 0  # 长静音也不能丢
        segments = transcribe_meeting.split_on_silence(wav, sr, 15, 30)
        transcribe_meeting.check_coverage(segments, len(wav))
        self.assertTrue(20 * sr <= segments[0][1] <= 21 * sr)
        self.assertTrue(all(e - s <= 30 * sr for s, e in segments))
        self.assertTrue(all(e - s >= 14 * sr for s, e in segments[:-1]))

    def test_coverage_check_rejects_gap(self):
        with self.assertRaises(RuntimeError):
            transcribe_meeting.check_coverage([(0, 5), (6, 10)], 10)
        with self.assertRaises(RuntimeError):
            transcribe_meeting.check_coverage([(0, 5)], 10)

    def test_existing_transcript_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio, out = Path(tmp) / "a.wav", Path(tmp) / "a.md"
            audio.write_bytes(b"")
            out.write_text("原有内容", encoding="utf-8")
            with redirect_stderr(io.StringIO()) as err:
                code = transcribe_meeting.main([str(audio), "-o", str(out)])
            self.assertEqual(code, 1)
            self.assertIn("拒绝覆盖", err.getvalue())
            self.assertEqual(out.read_text(encoding="utf-8"), "原有内容")


class HelpTest(unittest.TestCase):
    def test_help(self):
        for name in ("new_experiment.py", "gpu_status.py", "transcribe_meeting.py"):
            res = subprocess.run(
                [sys.executable, "-B", str(TOOLS / name), "--help"],
                capture_output=True, text=True, encoding="utf-8", timeout=30,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("--", res.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
