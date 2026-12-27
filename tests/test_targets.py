"""Run with python -B tests/test_targets.py. No device or execution of example code."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import targets as T


class Targets(unittest.TestCase):
    def test_all_sources(self):
        for target in T.TARGETS:
            self.assertTrue(T.sources(target))
            for op in T.sources(target):
                with self.subTest(target=target, op=op):
                    r = T.inspect_program(target, op)
                    source = Path(r["source"])
                    self.assertEqual(source, source.resolve())
                    self.assertEqual(source.parent, ROOT / "examples" / target)
                    self.assertEqual(Path(r["schedule"]), T.serial_front.schedule_of(source))
                    self.assertTrue(r["blocks"])
                    self.assertTrue(all(b["engine"] in T.serial_front.ENGINES for b in r["blocks"]))
                    self.assertTrue(r["mode"] != "inspect-only" or (target, op) in T.INSPECT_ONLY)
                    json.dumps(r)

    def test_real_parsers(self):
        for name, first in [("fa_prefill_range", "fetch_mask"), ("gemm_prefill_packed", "layout_x")]:
            r = T.inspect_program("hexagon", name)
            self.assertEqual(r["parser"], "tw_kernel.common.parse")
            self.assertEqual(r["blocks"][0]["name"], first)
        h, a = [T.inspect_program(t, "gdn_decode") for t in T.TARGETS]
        self.assertEqual(h["parser"], a["parser"])
        self.assertEqual([x["name"] for x in h["blocks"]][-3:], ["gdd_out", "gdd_update", "store_state"])
        self.assertEqual([x["name"] for x in a["blocks"]][-2:], ["update", "readout"])
        self.assertNotEqual(h["schedule"], a["schedule"])

    def test_router(self):
        out = Path("/tmp/no-build")
        for op, gen in T.GENERATORS.items():
            row = T.inspect_program("hexagon", op)
            (cwd, cmd), = T.commands(row, out, ["--shape", "0"])
            self.assertEqual((cwd, cmd[:4]), (T.STEPS, [sys.executable, "-B", gen+"_generate.py", row["source"]]))
            self.assertEqual(cmd[-2:], ["--shape", "0"])
        row = T.inspect_program("hexagon", "fa_prefill_range")
        (_, cmd), = T.commands(row, out, ["--load", "causal"])
        self.assertEqual(cmd[-4:], ["--small", "0", "--load", "causal"])
        row = T.inspect_program("hexagon", "gdn_prefill")
        jobs = T.commands(row, out, ["--tokens", "960"])
        self.assertEqual([cmd[2] for _, cmd in jobs], ["solve.py", "generate.py"])
        self.assertEqual(jobs[0][1][-1], jobs[1][1][4])

    def test_no_implicit_build(self):
        with patch("targets.subprocess.run") as run, tempfile.TemporaryDirectory() as d:
            out = Path(d) / "dry"
            for t, name in T.INSPECT_ONLY:
                with self.assertRaises(ValueError):
                    T.commands(T.describe(t, name), out, [])
            for name in ("mamba2_ssd", "gdn_prefill"):
                with self.assertRaises(ValueError):
                    T.commands(T.describe("ascend", name), out, [])
            with self.assertRaises(ValueError):
                T.commands(T.describe("ascend", "fa_dense"), out, ["--device"])
            with self.assertRaises(ValueError):
                T.describe("ascend", "../hexagon/gemm_decode")
            with patch("builtins.print"):
                T.main(["build", "ascend", "gemm_decode", str(out), "--dry-run", "--extent", "4096"])
            self.assertFalse(out.exists())
            run.assert_not_called()

    def test_process_boundary(self):
        with patch("targets.subprocess.run") as run:
            run.return_value.returncode = 17
            self.assertEqual(T.main(["build", "ascend", "fa_dense", "out", "--shape", "1,16,512,128",
                                    "--plan-only"]), 17)
            cmd = run.call_args.args[0]
            self.assertEqual(cmd, ["bash", str(T.ASCEND / "pipeline.sh"), "fa_dense", str(Path.cwd() / "out"),
                                   "--shape", "1,16,512,128", "--plan-only"])

    def test_locations(self):
        def cli(cwd, script):
            return subprocess.check_output([sys.executable, "-BS", script, "inspect", "hexagon",
                                            "gemm_decode", "--json"], cwd=cwd)
        self.assertEqual(cli(ROOT.parent, "tileweave/targets.py"), cli(ROOT, "targets.py"))


if __name__ == "__main__":
    unittest.main()
