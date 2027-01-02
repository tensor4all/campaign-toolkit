import contextlib
import datetime
import io
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from campaign_toolkit import rehearsal, run_state, submit, submit_chain

REPO_ROOT = Path(__file__).resolve().parent.parent
BEFORE_REV = "007a9f120b63b2818297a179ea79026d8cded4f6"
AFTER_REV = "6520d13685561715af6cd42a776a68e33c71f83d"
OTHER_REV = "1111111111111111111111111111111111111111"


class FakeSlurm:
    """In-memory Slurm queue implementing afterok, afterany, after, and --kill-on-invalid-dep."""

    def __init__(self, *, foreign_states=None):
        self.next_id = 1000
        self.jobs = {}
        self.order = []
        self.calls = []
        self.foreign_states = dict(foreign_states or {})

    def _parse_sbatch(self, argv):
        # Strip leading `env K=V ...` wrapper if present.
        env_overrides = {}
        tokens = list(argv)
        if tokens and tokens[0] == "env":
            tokens = tokens[1:]
            while tokens and "=" in tokens[0] and not tokens[0].startswith("-"):
                k, _, v = tokens.pop(0).partition("=")
                env_overrides[k] = v
        assert tokens and tokens[0].endswith("sbatch"), f"unexpected argv: {argv!r}"
        dep = None
        kill_invalid = False
        wrap = None
        chdir = None
        for token in tokens[1:]:
            if token.startswith("--dependency="):
                dep = token.split("=", 1)[1]
            elif token == "--kill-on-invalid-dep=yes":
                kill_invalid = True
            elif token.startswith("--wrap="):
                wrap = token.split("=", 1)[1]
            elif token.startswith("--chdir="):
                chdir = token.split("=", 1)[1]
        return env_overrides, dep, kill_invalid, wrap, chdir

    def sbatch(self, argv):
        self.calls.append(list(argv))
        env_overrides, dep, kill_invalid, wrap, chdir = self._parse_sbatch(argv)
        self.next_id += 1
        job_id = str(self.next_id)
        self.jobs[job_id] = {
            "id": job_id,
            "argv": list(argv),
            "env": env_overrides,
            "dependency": dep,
            "kill_on_invalid_dep": kill_invalid,
            "wrap": wrap,
            "chdir": chdir,
            "state": "PENDING",
            "returncode": None,
            "stdout": "",
            "stderr": "",
        }
        self.order.append(job_id)
        return submit.CommandResult(0, f"{job_id}\n", "")

    def _state_of(self, job_id):
        if job_id in self.jobs:
            return self.jobs[job_id]["state"]
        return self.foreign_states.get(job_id, "PENDING")

    def _dep_status(self, dep):
        """Return 'ready', 'wait', or 'invalid' for a Slurm dependency expression."""
        if not dep:
            return "ready"
        all_ready = True
        for clause in dep.split(","):
            clause = clause.strip()
            if not clause:
                continue
            parts = clause.split(":")
            kind, targets = parts[0], parts[1:]
            for target in targets:
                state = self._state_of(target)
                if kind == "afterok":
                    if state in ("FAILED", "CANCELLED"):
                        return "invalid"
                    if state != "COMPLETED":
                        all_ready = False
                elif kind == "afterany":
                    if state not in ("COMPLETED", "FAILED", "CANCELLED"):
                        all_ready = False
                elif kind == "after":
                    if state not in ("RUNNING", "COMPLETED", "FAILED", "CANCELLED"):
                        all_ready = False
                else:
                    raise AssertionError(f"unsupported fake slurm dependency kind: {kind!r}")
        return "ready" if all_ready else "wait"

    def drain(self):
        """Run eligible jobs and cancel invalid-dependency jobs until quiescent."""
        while True:
            progressed = False
            for job_id in self.order:
                job = self.jobs[job_id]
                if job["state"] != "PENDING":
                    continue
                status = self._dep_status(job["dependency"])
                if status == "invalid":
                    if job["kill_on_invalid_dep"]:
                        job["state"] = "CANCELLED"
                        progressed = True
                    continue
                if status == "ready":
                    job["state"] = "RUNNING"
                    env = dict(os.environ)
                    env.update(job["env"])
                    env["SLURM_JOB_ID"] = job_id
                    existing_pp = env.get("PYTHONPATH")
                    env["PYTHONPATH"] = os.pathsep.join(
                        [str(REPO_ROOT), *([existing_pp] if existing_pp else [])]
                    )
                    proc = subprocess.run(
                        ["bash", "-c", job["wrap"]],
                        cwd=job["chdir"] or None,
                        env=env,
                        capture_output=True,
                        text=True,
                    )
                    job["returncode"] = proc.returncode
                    job["stdout"] = proc.stdout
                    job["stderr"] = proc.stderr
                    job["state"] = "COMPLETED" if proc.returncode == 0 else "FAILED"
                    progressed = True
                    break
            if not progressed:
                break

    def queued(self):
        return [jid for jid in self.order if self.jobs[jid]["state"] in ("PENDING", "RUNNING")]


class AbbaSequenceTests(unittest.TestCase):
    def test_abba_sequence_rounds(self):
        self.assertEqual(
            submit_chain.abba_sequence(3),
            [("before", 1), ("after", 1), ("after", 2), ("before", 2), ("before", 3), ("after", 3)],
        )
        self.assertEqual(
            submit_chain.abba_sequence(4),
            [
                ("before", 1), ("after", 1),
                ("after", 2), ("before", 2),
                ("before", 3), ("after", 3),
                ("after", 4), ("before", 4),
            ],
        )
        seq5 = submit_chain.abba_sequence(5)
        self.assertEqual(len(seq5), 10)
        self.assertEqual([s for s, _ in seq5].count("before"), 5)
        self.assertEqual([s for s, _ in seq5].count("after"), 5)

    def test_abba_sequence_rejects_fewer_than_three_rounds(self):
        for bad in (0, 1, 2, -1, True, False, "3"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    submit_chain.abba_sequence(bad)


class BeforeAfterChainTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.tmp = Path(directory)
        self.enterContext(contextlib.chdir(directory))
        self.chain_path = self.tmp / "paired.yaml"
        self.fake_slurm = FakeSlurm()
        self.enterContext(patch.object(submit, "resolve_target_paths", return_value={
            "entries": [submit.ResolvedPath("python", sys.executable, "--python")],
            "workdir": str(self.tmp),
        }))
        for name in ("verify_target_paths", "check_saved_runs"):
            self.enterContext(patch.object(submit, name, return_value=[]))
        self.enterContext(patch.object(submit, "check_rehearsal", return_value={
            "ok": True,
            "record": {"host": {"hostname": "fixture-host"}, "recorded_at": "2026-12-31T00:00:00+00:00"},
            "record_path": "/fixture/target/rehearsals/p/s/a.json",
            "diffs": [],
            "lines": ["[rehearsal] passed on fixture-host at 2026-12-31T00:00:00+00:00"],
            "override_reason": None,
        }))
        self.enterContext(patch.object(submit, "verify_boundary_protocol", return_value={
            "ok": True, "deferred": False, "path": "benchmarks/scripts/pinned.sh",
            "found": "b1", "required": "b1",
        }))
        self.enterContext(patch.object(submit, "run_remote_link_preflight", return_value={
            "ran": False, "ok": True, "text": "", "arms": [], "missing_count": 0,
        }))

    def _write_chain(self, data):
        self.chain_path.write_text(yaml.safe_dump(data, sort_keys=False))

    def _cli(self, *args, submit_flag=True, cls="A", sbatch_runner=None, ssh_runner=None):
        out, err = io.StringIO(), io.StringIO()
        argv = ["--local", "--python", sys.executable, "--chain", str(self.chain_path)]
        if cls is not None:
            argv += ["--class", cls]
        if submit_flag:
            argv.append("--submit")
        argv.extend(args)
        rc = submit.main(
            argv,
            ssh_runner=ssh_runner or submit.default_runner,
            sbatch_runner=sbatch_runner or self.fake_slurm.sbatch,
            stdout=out,
            stderr=err,
        )
        return rc, out.getvalue(), err.getvalue()

    def _fft_like_config(self, *, build_cmd, pass_script, rounds=3, time="00:50:00"):
        return {
            "kind": "before_after",
            "job_name": "fft396",
            "revisions": {"before": BEFORE_REV, "after": AFTER_REV},
            "rounds": rounds,
            "time": time,
            "nodes": 1,
            "ntasks": 1,
            "cpus_per_task": 16,
            "mem": "29000M",
            "build": {
                "command": build_cmd,
                "time": "00:45:00",
                "env": {"CARGO_BUILD_JOBS": "8"},
            },
            "steps": [
                {
                    "name": "fft_cubes-4k",
                    "env": {"GLIBC_TUNABLES": None},
                    "command": [
                        "{python}", str(pass_script),
                        "--suite", "fft_cubes", "--page-mode", "4k",
                        "--threads", "{threads}", "--side", "{side}",
                        "--rev", "{rev}", "--round", "{round}", "--seq", "{seq}",
                    ],
                },
                {
                    "name": "fft_cubes-2m",
                    "env": {"GLIBC_TUNABLES": "glibc.malloc.hugetlb=1"},
                    "command": [
                        "{python}", str(pass_script),
                        "--suite", "fft_cubes", "--page-mode", "2m",
                        "--threads", "{threads}", "--side", "{side}",
                        "--rev", "{rev}", "--round", "{round}", "--seq", "{seq}",
                    ],
                },
                {
                    "name": "strided_width-4k",
                    "threads": [1, 16],
                    "env": {"GLIBC_TUNABLES": None},
                    "command": [
                        "{python}", str(pass_script),
                        "--suite", "strided_width", "--page-mode", "4k",
                        "--threads", "{threads}", "--side", "{side}",
                        "--rev", "{rev}", "--round", "{round}", "--seq", "{seq}",
                    ],
                },
            ],
            "jobs": [
                {"threads": 1, "env": {"CPU_SET": "4"}},
                {"threads": 8, "env": {"CPU_SET": "0-7"}},
                {"threads": 16, "env": {"CPU_SET": "0-15"}},
            ],
        }

    def test_failed_build_cancels_all_waiting_cells_in_fake_slurm(self):
        cell_marker = self.tmp / "cell-ran.txt"
        build_script = self.tmp / "fail_build.py"
        build_script.write_text("import sys; sys.stderr.write('compile error\\n'); sys.exit(1)\n")
        pass_script = self.tmp / "pass.py"
        pass_script.write_text(f"import pathlib; pathlib.Path({str(cell_marker)!r}).write_text('ran')\n")

        self._write_chain(self._fft_like_config(
            build_cmd=["{python}", str(build_script), "{before}", "{after}"],
            pass_script=pass_script,
        ))
        rc, out, err = self._cli()
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(len(self.fake_slurm.order), 4)

        self.fake_slurm.drain()

        build_id, c1, c8, c16 = self.fake_slurm.order
        self.assertEqual(self.fake_slurm.jobs[build_id]["state"], "FAILED")
        for cid in (c1, c8, c16):
            self.assertEqual(self.fake_slurm.jobs[cid]["state"], "CANCELLED")
            self.assertTrue(self.fake_slurm.jobs[cid]["kill_on_invalid_dep"])
        self.assertEqual(self.fake_slurm.queued(), [])
        self.assertFalse(cell_marker.exists())

        receipt = json.loads((self.tmp / "target/campaign-submit" / f"paired-build-{build_id}.json").read_text())
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(receipt["returncode"], 1)
        self.assertEqual(receipt["before"], BEFORE_REV)
        self.assertEqual(receipt["after"], AFTER_REV)

    def test_full_fft_shape_chain_runs_abba_and_respects_all_slurm_invariants(self):
        build_log = self.tmp / "build.jsonl"
        pass_log = self.tmp / "passes.jsonl"
        build_script = self.tmp / "ok_build.py"
        build_script.write_text(
            "import json, os, pathlib, sys\n"
            f"p = pathlib.Path({str(build_log)!r})\n"
            "p.write_text(json.dumps({'args': sys.argv[1:], "
            "'before': os.environ['CAMPAIGN_PAIRED_BEFORE'], "
            "'after': os.environ['CAMPAIGN_PAIRED_AFTER'], "
            "'jobs': os.environ['CARGO_BUILD_JOBS'], "
            "'role': os.environ['CAMPAIGN_PAIRED_ROLE']}) + '\\n')\n"
        )
        pass_script = self.tmp / "ok_pass.py"
        pass_script.write_text(
            "import argparse, json, os, pathlib\n"
            "ap = argparse.ArgumentParser()\n"
            "for k in ('suite', 'page-mode', 'threads', 'side', 'rev', 'round', 'seq'):\n"
            "    ap.add_argument('--' + k)\n"
            "ns = ap.parse_args()\n"
            "rec = {\n"
            "    'suite': ns.suite, 'page_mode': ns.page_mode, 'threads': int(ns.threads),\n"
            "    'side': ns.side, 'rev': ns.rev, 'round': int(ns.round), 'seq': int(ns.seq),\n"
            "    'glibc': os.environ.get('GLIBC_TUNABLES'),\n"
            "    'cpu_set': os.environ.get('CPU_SET'),\n"
            "    'job': os.environ.get('CAMPAIGN_PAIRED_JOB'),\n"
            "    'step': os.environ.get('CAMPAIGN_PAIRED_STEP'),\n"
            "    'slurm_job_id': os.environ.get('SLURM_JOB_ID'),\n"
            "    'job_class': os.environ.get('CAMPAIGN_JOB_CLASS'),\n"
            "}\n"
            f"with pathlib.Path({str(pass_log)!r}).open('a') as fh:\n"
            "    fh.write(json.dumps(rec) + '\\n')\n"
        )

        self._write_chain(self._fft_like_config(
            build_cmd=["{python}", str(build_script), "{before}", "{after}"],
            pass_script=pass_script,
        ))
        with patch.dict(os.environ, {"GLIBC_TUNABLES": "stale.tunable=1"}):
            rc, out, err = self._cli()
            self.assertEqual(rc, 0, out + err)
            self.fake_slurm.drain()

        self.assertEqual(self.fake_slurm.queued(), [])
        build_id, c1, c8, c16 = self.fake_slurm.order
        for jid in self.fake_slurm.order:
            job = self.fake_slurm.jobs[jid]
            self.assertEqual(job["state"], "COMPLETED", job["stderr"])
            self.assertIn("--exclusive", job["argv"])
            self.assertIn("--parsable", job["argv"])
            self.assertFalse(any(a.startswith("--partition=") for a in job["argv"]))
            self.assertIn("--nodes=1", job["argv"])
            self.assertIn("--cpus-per-task=16", job["argv"])
            self.assertIn("--mem=29000M", job["argv"])

        # Check class A nice and job names.
        self.assertIn("--job-name=A-fft396-build", self.fake_slurm.jobs[build_id]["argv"])
        self.assertIn("--nice=14500", self.fake_slurm.jobs[build_id]["argv"])
        self.assertIsNone(self.fake_slurm.jobs[build_id]["dependency"])

        self.assertIn("--job-name=A-fft396-1T", self.fake_slurm.jobs[c1]["argv"])
        self.assertIn("--nice=15000", self.fake_slurm.jobs[c1]["argv"])
        self.assertEqual(self.fake_slurm.jobs[c1]["dependency"], f"afterok:{build_id}")

        self.assertIn("--job-name=A-fft396-8T", self.fake_slurm.jobs[c8]["argv"])
        self.assertEqual(self.fake_slurm.jobs[c8]["dependency"], f"afterok:{build_id},afterany:{c1}")

        self.assertIn("--job-name=A-fft396-16T", self.fake_slurm.jobs[c16]["argv"])
        self.assertEqual(self.fake_slurm.jobs[c16]["dependency"], f"afterok:{build_id},afterany:{c8}")

        # Verify build ran once for both revisions.
        built = json.loads(build_log.read_text())
        self.assertEqual(built["args"], [BEFORE_REV, AFTER_REV])
        self.assertEqual(built["before"], BEFORE_REV)
        self.assertEqual(built["after"], AFTER_REV)
        self.assertEqual(built["role"], "build")

        # Verify passes: 1T (3 steps * 6), 8T (2 steps * 6), 16T (3 steps * 6) = 48 passes.
        rows = [json.loads(line) for line in pass_log.read_text().splitlines()]
        self.assertEqual(len(rows), 48)
        expected_abba = [("before", 1), ("after", 1), ("after", 2), ("before", 2), ("before", 3), ("after", 3)]
        by_group = {}
        for r in rows:
            by_group.setdefault((r["threads"], r["step"]), []).append(r)
        self.assertEqual(
            set(by_group),
            {
                (1, "fft_cubes-4k"), (1, "fft_cubes-2m"), (1, "strided_width-4k"),
                (8, "fft_cubes-4k"), (8, "fft_cubes-2m"),
                (16, "fft_cubes-4k"), (16, "fft_cubes-2m"), (16, "strided_width-4k"),
            },
        )
        for (threads, step), items in by_group.items():
            self.assertEqual([(i["side"], i["round"]) for i in items], expected_abba)
            for item in items:
                self.assertEqual(item["rev"], BEFORE_REV if item["side"] == "before" else AFTER_REV)
                self.assertEqual(item["job_class"], "A")
                if step.endswith("-2m"):
                    self.assertEqual(item["glibc"], "glibc.malloc.hugetlb=1")
                else:
                    self.assertIsNone(item["glibc"])

        # Verify receipts exist for build and all 3 thread jobs.
        r1 = json.loads((self.tmp / "target/campaign-submit" / f"paired-1T-{c1}.json").read_text())
        self.assertEqual(r1["status"], "ok")
        self.assertEqual(r1["threads"], 1)
        self.assertEqual(len(r1["passes"]), 18)

    def test_generated_jobs_create_output_dirs_and_export_absolute_paths_before_commands_run(self):
        away = self.tmp / "elsewhere"
        away.mkdir()
        build_script = self.tmp / "build_dirs.py"
        build_script.write_text(
            "import os, pathlib\n"
            "logs = pathlib.Path(os.environ['CAMPAIGN_LOGS_DIR'])\n"
            "results = pathlib.Path(os.environ['CAMPAIGN_RESULTS_DIR'])\n"
            "assert logs.is_absolute() and results.is_absolute(), (logs, results)\n"
            "assert logs.is_dir() and results.is_dir(), (logs, results)\n"
            "expected = {\n"
            "    '1T': ('fft_cubes-4k', 'fft_cubes-2m', 'strided_width-4k'),\n"
            "    '8T': ('fft_cubes-4k', 'fft_cubes-2m'),\n"
            "    '16T': ('fft_cubes-4k', 'fft_cubes-2m', 'strided_width-4k'),\n"
            "}\n"
            "for job, steps in expected.items():\n"
            "    for step in steps:\n"
            "        assert (results / job / step).is_dir(), (job, step)\n"
            f"os.chdir({str(away)!r})\n"
            "(logs / 'build.meta.txt').write_text('ok\\n')\n"
        )
        pass_script = self.tmp / "pass_dirs.py"
        pass_script.write_text(
            "import os, pathlib\n"
            "logs = pathlib.Path(os.environ['CAMPAIGN_LOGS_DIR'])\n"
            "results = pathlib.Path(os.environ['CAMPAIGN_RESULTS_DIR'])\n"
            "cell = pathlib.Path(os.environ['CAMPAIGN_CELL_DIR'])\n"
            "step = pathlib.Path(os.environ['CAMPAIGN_STEP_DIR'])\n"
            "job = os.environ['CAMPAIGN_PAIRED_JOB']\n"
            "step_name = os.environ['CAMPAIGN_PAIRED_STEP']\n"
            "for p in (logs, results, cell, step):\n"
            "    assert p.is_absolute(), p\n"
            "    assert p.is_dir(), p\n"
            "assert cell == results / job, (cell, job)\n"
            "assert step == cell / step_name, (step, step_name)\n"
            f"os.chdir({str(away)!r})\n"
            "(step / 'pass.txt').write_text('ok\\n')\n"
        )
        self._write_chain(self._fft_like_config(
            build_cmd=["{python}", str(build_script)],
            pass_script=pass_script,
        ))
        rc, out, err = self._cli()
        self.assertEqual(rc, 0, out + err)
        self.fake_slurm.drain()
        self.assertEqual(self.fake_slurm.queued(), [])
        for jid in self.fake_slurm.order:
            self.assertEqual(self.fake_slurm.jobs[jid]["state"], "COMPLETED",
                             self.fake_slurm.jobs[jid]["stderr"])
        self.assertTrue((self.tmp / "logs" / "build.meta.txt").is_file())
        self.assertTrue((self.tmp / "results" / "1T" / "fft_cubes-4k" / "pass.txt").is_file())
        self.assertTrue((self.tmp / "results" / "16T" / "strided_width-4k" / "pass.txt").is_file())

    def test_logs_dir_that_cannot_be_created_fails_rehearsal_job_before_command_runs(self):
        marker = self.tmp / "ran.txt"
        script = self.tmp / "mark.py"
        script.write_text(f"import pathlib; pathlib.Path({str(marker)!r}).write_text('ran')\n")
        (self.tmp / "logs").write_text("not a directory\n")
        cfg = self._fft_like_config(build_cmd=["{python}", str(script)], pass_script=script)
        cfg["rehearsal"] = {"command": ["{python}", str(script)], "time": "00:10:00"}
        self._write_chain(cfg)
        rc, out, err = self._cli("--rehearsal-job")
        self.assertEqual(rc, 0, out + err)
        self.fake_slurm.drain()
        rehearsal_id = self.fake_slurm.order[0]
        self.assertEqual(self.fake_slurm.jobs[rehearsal_id]["state"], "FAILED")
        self.assertIn("output directory", self.fake_slurm.jobs[rehearsal_id]["stderr"])
        self.assertIn("logs", self.fake_slurm.jobs[rehearsal_id]["stderr"])
        self.assertFalse(marker.exists())
        self.assertEqual(self.fake_slurm.queued(), [])

    def test_cell_dir_that_cannot_be_created_fails_rehearsal_job_and_build_never_runs(self):
        marker = self.tmp / "ran.txt"
        script = self.tmp / "mark.py"
        script.write_text(f"import pathlib; pathlib.Path({str(marker)!r}).write_text('ran')\n")
        (self.tmp / "results").mkdir()
        (self.tmp / "results" / "1T").write_text("not a directory\n")
        cfg = self._fft_like_config(build_cmd=["{python}", str(script)], pass_script=script)
        cfg["rehearsal"] = {"command": ["{python}", str(script)], "time": "00:10:00"}
        self._write_chain(cfg)
        rc, out, err = self._cli("--rehearsal-job")
        self.assertEqual(rc, 0, out + err)
        self.fake_slurm.drain()
        rehearsal_id, build_id = self.fake_slurm.order[:2]
        self.assertEqual(self.fake_slurm.jobs[rehearsal_id]["state"], "FAILED")
        self.assertIn("output directory", self.fake_slurm.jobs[rehearsal_id]["stderr"])
        self.assertIn("results/1T", self.fake_slurm.jobs[rehearsal_id]["stderr"])
        self.assertEqual(self.fake_slurm.jobs[build_id]["state"], "CANCELLED")
        self.assertFalse(marker.exists())
        self.assertEqual(self.fake_slurm.queued(), [])

    def test_cell_dir_that_cannot_be_created_fails_build_job_before_command_runs(self):
        marker = self.tmp / "ran.txt"
        script = self.tmp / "mark.py"
        script.write_text(f"import pathlib; pathlib.Path({str(marker)!r}).write_text('ran')\n")
        (self.tmp / "results").mkdir()
        (self.tmp / "results" / "8T").write_text("not a directory\n")
        self._write_chain(self._fft_like_config(build_cmd=["{python}", str(script)], pass_script=script))
        rc, out, err = self._cli()
        self.assertEqual(rc, 0, out + err)
        self.fake_slurm.drain()
        build_id = self.fake_slurm.order[0]
        self.assertEqual(self.fake_slurm.jobs[build_id]["state"], "FAILED")
        self.assertIn("output directory", self.fake_slurm.jobs[build_id]["stderr"])
        self.assertIn("results/8T", self.fake_slurm.jobs[build_id]["stderr"])
        for cell_id in self.fake_slurm.order[1:]:
            self.assertEqual(self.fake_slurm.jobs[cell_id]["state"], "CANCELLED")
        self.assertFalse(marker.exists())
        self.assertEqual(self.fake_slurm.queued(), [])

    def test_cell_failure_does_not_block_subsequent_thread_cells(self):
        build_script = self.tmp / "ok_build.py"
        build_script.write_text("import sys; sys.exit(0)\n")
        pass_script = self.tmp / "flaky_pass.py"
        pass_script.write_text(
            "import os, sys\n"
            "if os.environ['CAMPAIGN_PAIRED_THREADS'] == '1' and os.environ['CAMPAIGN_PAIRED_SEQ'] == '2':\n"
            "    sys.exit(42)\n"
        )
        self._write_chain(self._fft_like_config(
            build_cmd=["{python}", str(build_script)],
            pass_script=pass_script,
        ))
        rc, out, err = self._cli()
        self.assertEqual(rc, 0, out + err)
        self.fake_slurm.drain()

        build_id, c1, c8, c16 = self.fake_slurm.order
        self.assertEqual(self.fake_slurm.jobs[build_id]["state"], "COMPLETED")
        self.assertEqual(self.fake_slurm.jobs[c1]["state"], "FAILED")
        self.assertEqual(self.fake_slurm.jobs[c1]["returncode"], 42)
        self.assertEqual(self.fake_slurm.jobs[c8]["state"], "COMPLETED")
        self.assertEqual(self.fake_slurm.jobs[c16]["state"], "COMPLETED")

        r1 = json.loads((self.tmp / "target/campaign-submit" / f"paired-1T-{c1}.json").read_text())
        self.assertEqual(r1["status"], "failed")
        self.assertEqual(len(r1["passes"]), 2)

    def test_dry_run_previews_entire_chain_and_submits_nothing(self):
        self._write_chain({
            "kind": "before_after",
            "job_name": "fft396",
            "revisions": {"before": BEFORE_REV, "after": AFTER_REV},
            "rounds": 3,
            "time": "00:50:00",
            "build": {"command": ["echo", "build", "{before}", "{after}"], "time": "00:30:00"},
            "cell": {"command": ["echo", "{side}", "{rev}", "{threads}", "{round}"]},
            "jobs": [1, 8, 16],
        })
        rc, out, err = self._cli(submit_flag=False)
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(self.fake_slurm.calls, [])
        self.assertIn("[chain] build build (00:30:00, --exclusive)", out)
        self.assertIn("[chain] cell 1/3 1T (1T, ABBA x3", out)
        self.assertIn("dep afterok:<build>", out)
        self.assertIn("dep afterok:<build>,afterany:<cell-1>", out)
        self.assertIn("dep afterok:<build>,afterany:<cell-2>", out)
        self.assertIn("[dry run] nothing submitted", out)

        rc, out, err = self._cli("--json", submit_flag=False)
        self.assertEqual(rc, 0, out + err)
        payload = json.loads(out)
        self.assertEqual(payload["kind"], "before_after")
        self.assertTrue(payload["dry_run"])
        self.assertFalse(payload["submitted"])
        self.assertEqual(payload["revisions"], {"before": BEFORE_REV, "after": AFTER_REV})
        self.assertEqual([j["threads"] for j in payload["jobs"]], [1, 8, 16])

    def test_failed_later_sbatch_reports_already_submitted_job_ids(self):
        self._write_chain({
            "kind": "before_after",
            "job_name": "fft396",
            "revisions": {"before": BEFORE_REV, "after": AFTER_REV},
            "rounds": 3,
            "time": "00:50:00",
            "build": {"command": ["echo", "build"]},
            "cell": {"command": ["echo", "{side}"]},
            "jobs": [1, 8, 16],
        })
        for json_mode in (False, True):
            with self.subTest(json_mode=json_mode):
                self.fake_slurm = FakeSlurm()
                real = self.fake_slurm.sbatch
                calls = []

                def failing(argv, real=real, calls=calls):
                    calls.append(list(argv))
                    if len(calls) == 3:
                        return submit.CommandResult(1, "", "sbatch: error: batch job submission failed")
                    return real(argv)

                args = ("--json",) if json_mode else ()
                rc, out, err = self._cli(*args, sbatch_runner=failing)
                self.assertNotEqual(rc, 0)
                self.assertEqual(len(self.fake_slurm.order), 2)
                build_id, cell_id = self.fake_slurm.order
                if json_mode:
                    payload = json.loads(out)
                    self.assertEqual(
                        [item["job_id"] for item in payload["submitted_jobs"]], [build_id, cell_id])
                    self.assertIn("sbatch: error", payload["error"])
                else:
                    self.assertIn(build_id, out + err)
                    self.assertIn(cell_id, out + err)
                self.assertIn("still queued", out + err)

    def test_static_policy_rejections(self):
        base = {
            "kind": "before_after",
            "revisions": {"before": BEFORE_REV, "after": AFTER_REV},
            "rounds": 3,
            "time": "00:50:00",
            "build": {"command": ["echo", "build"]},
            "cell": {"command": ["echo", "{side}"]},
            "jobs": [1, 8, 16],
        }

        cases = [
            ("rounds < 3", {**base, "rounds": 2}, "integer >= 3"),
            ("rounds bool", {**base, "rounds": True}, "integer >= 3"),
            ("job rounds < 3", {**base, "jobs": [{"threads": 1, "rounds": 2}]}, "integer >= 3"),
            ("step rounds < 3", {**base, "cell": {"command": ["echo"], "rounds": 1}}, "integer >= 3"),
            ("default time > 60m", {**base, "time": "01:01:00"}, "60-minute limit"),
            ("default time > 60m with job times", {
                **base, "time": "01:01:00",
                "build": {"command": ["echo"], "time": "00:10:00"},
                "jobs": [{"threads": 1, "time": "00:10:00"}],
            }, "60-minute limit"),
            ("build time > 60m", {**base, "build": {"command": ["echo"], "time": "01:30:00"}}, "60-minute limit"),
            ("cell time > 60m", {**base, "jobs": [{"threads": 1, "time": "65"}]}, "60-minute limit"),
            ("bad before rev", {**base, "revisions": {"before": "main", "after": AFTER_REV}}, "7 to 40 hex"),
            ("bad after rev", {**base, "revisions": {"before": BEFORE_REV, "after": "HEAD"}}, "7 to 40 hex"),
            ("before equals after", {
                **base, "revisions": {"before": BEFORE_REV, "after": BEFORE_REV},
            }, "must differ"),
            ("duplicate job name", {**base, "jobs": [1, 1]}, "duplicate job name"),
            ("job name collides with build", {**base, "jobs": [{"threads": 1, "name": "build"}]}, "duplicate job name"),
            ("rehearsal name collides with build", {
                **base, "rehearsal": {"name": "build", "command": ["echo", "reh"]},
            }, "duplicate job name"),
            ("bool env value", {**base, "build": {"command": ["echo"], "env": {"FLAG": True}}}, "string, number or null"),
            ("per-job step threads key", {
                **base, "cell": None,
                "jobs": [{"threads": 1, "steps": [{"name": "s", "threads": [1], "command": ["echo"]}]}],
            }, "unknown key"),
            ("job matches 0 steps", {
                **base, "cell": None, "steps": [{"name": "only16", "threads": [16], "command": ["echo"]}],
                "jobs": [1, 16],
            }, "no matching steps"),
            ("unknown placeholder", {**base, "cell": {"command": ["echo", "{bogus}"]}}, "unsupported placeholder"),
            ("unset vendor placeholder", {**base, "cell": {"command": ["echo", "{vendor}"]}}, "which is not set"),
            ("unknown top key", {**base, "round": 3}, "unknown top-level key"),
        ]
        for label, cfg, expected in cases:
            with self.subTest(case=label):
                clean = {k: v for k, v in cfg.items() if v is not None}
                self._write_chain(clean)
                rc, out, err = self._cli()
                self.assertEqual(rc, 2, f"{label}: {out + err}")
                self.assertIn(expected, out + err)
                self.assertEqual(self.fake_slurm.calls, [])

    def test_cli_flag_guardrails_and_class_c_and_foreign_dependency(self):
        self._write_chain({
            "kind": "before_after",
            "revisions": {"before": BEFORE_REV, "after": AFTER_REV},
            "rounds": 3,
            "time": "00:40:00",
            "build": {"command": ["echo", "build"], "time": "00:20:00"},
            "cell": {"command": ["echo", "{side}"]},
            "jobs": [1, 8],
        })

        # Missing --class is refused with the class table.
        rc, out, err = self._cli(cls=None)
        self.assertEqual(rc, 2, out + err)
        self.assertIn("--class A|B|C is required", err)
        self.assertEqual(self.fake_slurm.calls, [])

        # --run-pilot / --pilot-job-id / --rev are refused on before_after chains.
        for bad_args in (("--run-pilot",), ("--pilot-job-id", "123"), ("--rev", AFTER_REV)):
            rc, out, err = self._cli(*bad_args)
            self.assertEqual(rc, 2, out + err)
            self.assertEqual(self.fake_slurm.calls, [])

        # --rehearsal-job and --rehearsal-override are mutually exclusive; empty override is refused.
        rc, out, err = self._cli("--rehearsal-job", "--rehearsal-override", "already rehearsed")
        self.assertEqual(rc, 2, out + err)
        self.assertIn("mutually exclusive", err)
        self.assertEqual(self.fake_slurm.calls, [])

        rc, out, err = self._cli("--rehearsal-override", "   ")
        self.assertEqual(rc, 2, out + err)
        self.assertIn("written reason", err)
        self.assertEqual(self.fake_slurm.calls, [])

        # --rehearsal-job without a rehearsal: block is refused (record_run rehearses only HEAD).
        rc, out, err = self._cli("--rehearsal-job")
        self.assertEqual(rc, 2, out + err)
        self.assertIn("rehearsal:", err)
        self.assertEqual(self.fake_slurm.calls, [])

        # --output is refused: every job would write to the same file.
        rc, out, err = self._cli("--output", "run.log")
        self.assertEqual(rc, 2, out + err)
        self.assertIn("output", err)
        self.assertEqual(self.fake_slurm.calls, [])

        # Foreign afterok is refused; foreign after:<id> + --after-foreign + --reason attaches to build only.
        rc, out, err = self._cli("--dependency", "afterok:99", "--after-foreign", "99", "--reason", "wait")
        self.assertEqual(rc, 2, out + err)
        self.assertIn("managed chains manage afterok/afterany", err)

        self.fake_slurm = FakeSlurm(foreign_states={"99": "COMPLETED"})
        daytime = datetime.datetime(2026, 12, 31, 14, 0)
        with patch.object(submit, "_local_now", return_value=daytime):
            rc, out, err = self._cli(
                "--dependency", "after:99", "--after-foreign", "99", "--reason", "finish prior run",
                cls="C",
            )
        self.assertEqual(rc, 0, out + err)
        build_id, c1, c8 = self.fake_slurm.order
        self.assertEqual(self.fake_slurm.jobs[build_id]["dependency"], "after:99")
        self.assertIn("--nice=32000", self.fake_slurm.jobs[build_id]["argv"])
        self.assertIn("--begin=22:00", self.fake_slurm.jobs[build_id]["argv"])
        self.assertTrue(any("CAMPAIGN_AFTER_FOREIGN=" in a for a in self.fake_slurm.jobs[build_id]["argv"]))

        self.assertEqual(self.fake_slurm.jobs[c1]["dependency"], f"afterok:{build_id}")
        self.assertIn("--nice=34000", self.fake_slurm.jobs[c1]["argv"])
        self.assertFalse(any("CAMPAIGN_AFTER_FOREIGN=" in a for a in self.fake_slurm.jobs[c1]["argv"]))
        self.assertEqual(self.fake_slurm.jobs[c8]["dependency"], f"afterok:{build_id},afterany:{c1}")

    def test_custom_rehearsal_job_failure_cancels_build_and_all_cells(self):
        fail_reh = self.tmp / "fail_reh.py"
        fail_reh.write_text("import sys; sys.exit(1)\n")
        self._write_chain({
            "kind": "before_after",
            "job_name": "fft396",
            "revisions": {"before": BEFORE_REV, "after": AFTER_REV},
            "rounds": 3,
            "rehearsal": {"command": ["{python}", str(fail_reh)], "time": "00:10:00"},
            "build": {"command": ["echo", "build"]},
            "cell": {"command": ["echo", "{side}"]},
            "jobs": [1, 8, 16],
        })
        rc, out, err = self._cli("--rehearsal-job")
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(len(self.fake_slurm.order), 5)
        self.fake_slurm.drain()
        reh_id, build_id, c1, c8, c16 = self.fake_slurm.order
        self.assertEqual(self.fake_slurm.jobs[reh_id]["state"], "FAILED")
        for jid in (build_id, c1, c8, c16):
            self.assertEqual(self.fake_slurm.jobs[jid]["state"], "CANCELLED")
        self.assertEqual(self.fake_slurm.queued(), [])

    def test_missing_build_executable_writes_failed_receipt_and_cancels_cells(self):
        self._write_chain({
            "kind": "before_after",
            "job_name": "missing-exe",
            "revisions": {"before": BEFORE_REV, "after": AFTER_REV},
            "rounds": 3,
            "build": {"command": ["/nonexistent-build-binary-for-test"]},
            "cell": {"command": ["echo", "{side}"]},
            "jobs": [1, 8],
        })
        rc, out, err = self._cli()
        self.assertEqual(rc, 0, out + err)
        self.fake_slurm.drain()
        build_id, c1, c8 = self.fake_slurm.order
        self.assertEqual(self.fake_slurm.jobs[build_id]["state"], "FAILED")
        self.assertEqual(self.fake_slurm.jobs[build_id]["returncode"], 127)
        self.assertEqual(self.fake_slurm.jobs[c1]["state"], "CANCELLED")
        self.assertEqual(self.fake_slurm.jobs[c8]["state"], "CANCELLED")
        self.assertEqual(self.fake_slurm.queued(), [])
        receipt = json.loads((self.tmp / "target/campaign-submit" / f"paired-build-{build_id}.json").read_text())
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(receipt["returncode"], 127)
        self.assertIn("error", receipt)

    def test_remote_ssh_route_submits_with_target_python(self):
        self._write_chain({
            "kind": "before_after",
            "job_name": "fft396",
            "revisions": {"before": BEFORE_REV, "after": AFTER_REV},
            "rounds": 3,
            "build": {"command": ["{python}", "scripts/build.py", "{before}", "{after}"]},
            "cell": {"command": ["{python}", "scripts/run.py", "{side}", "{threads}"]},
            "jobs": [1, 8],
        })
        remote_calls = []

        def fake_remote_sbatch(cmd):
            remote_calls.append(cmd)
            return submit.CommandResult(0, f"{500 + len(remote_calls)}\n", "")

        with patch.object(submit, "resolve_target_paths", return_value={
            "hostname": "EVO-X2",
            "entries": [submit.ResolvedPath("python", "/opt/target/bin/python3", "--python")],
            "workdir": "/target/work/my-campaign",
        }):
            out, err = io.StringIO(), io.StringIO()
            rc = submit.main(
                ["--ssh-route", "evo2", "--chain", str(self.chain_path), "--class", "A", "--submit"],
                sbatch_runner=fake_remote_sbatch, stdout=out, stderr=err,
            )
        self.assertEqual(rc, 0, out.getvalue() + err.getvalue())
        self.assertEqual(len(remote_calls), 3)
        for cmd in remote_calls:
            self.assertEqual(cmd[0], "ssh")
            self.assertIn("evo2", cmd)
            joined = " ".join(cmd)
            self.assertIn("/opt/target/bin/python3", joined)
            self.assertIn("--exclusive", joined)
        self.assertIn("--dependency=afterok:501", " ".join(remote_calls[1]))
        self.assertIn("--dependency=afterok:501,afterany:502", " ".join(remote_calls[2]))


class BeforeAfterSavedRunTests(unittest.TestCase):
    def test_saved_run_check_reports_both_before_and_after_revisions(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        tmp = Path(directory)
        spec = submit.JobSpec(
            profile="fixture-host",
            suites=("fixture-suite",),
            vendor="mkl",
            threads=(1,),
            rev=AFTER_REV,
            revisions=(("before", BEFORE_REV), ("after", AFTER_REV)),
        )
        runs = [
            {"run_dir": "/campaign/run-before", "suite_id": "fixture-suite", "arm": "mkl",
             "profile": "fixture-host", "rev": BEFORE_REV,
             "rows": [("warm", "square", "f64", "", "4", "4", "4", "1")]},
            {"run_dir": "/campaign/run-after", "suite_id": "fixture-suite", "arm": "mkl",
             "profile": "fixture-host", "rev": AFTER_REV,
             "rows": [("warm", "square", "f64", "", "4", "4", "4", "1")]},
        ]

        def ssh(cmd):
            self.assertIn("ctk-saved-runs", " ".join(cmd))
            return submit.CommandResult(
                0, json.dumps({"states": [], "runs": runs, "head": None}) + "\n", "")

        resolved = {
            "entries": [submit.ResolvedPath("python", sys.executable, "--python")],
            "workdir": str(tmp),
            "data_dir": str(tmp),
        }
        with self.assertRaises(submit.SubmitError) as ctx:
            submit.check_saved_runs(spec, resolved, ssh_runner=ssh)
        lines = ctx.exception.output
        self.assertIn("/campaign/run-before", lines)
        self.assertIn("/campaign/run-after", lines)


class BeforeAfterRealRehearsalTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(contextlib.chdir(directory))
        self.base = Path(directory)
        self.root = self.base / "campaign"
        self.profile = "evo2-zen5-16c"
        self.suite = "fft-suite"
        self.arm = "mkl"
        (self.root / "benchmarks" / "suites").mkdir(parents=True)
        (self.root / "scripts").mkdir(parents=True)
        (self.root / "scripts" / "run.py").write_text("x = 1\n")
        self.descriptor_text = yaml.safe_dump({
            "measured": {"protocol": "campaign"},
            "engines": {"algo": "algo", "blas-mkl": "mkl"},
            "vendor_providers": ["mkl"],
        })
        (self.root / "benchmarks" / "campaign.yaml").write_text(self.descriptor_text)
        (self.root / "benchmarks" / "suites" / f"{self.suite}.yaml").write_text(
            yaml.safe_dump({
                "schema_version": 1,
                "id": self.suite,
                "runs": [{
                    "threads": [1, 8, 16],
                    "engines": ["algo", "blas-mkl"],
                }],
            })
        )
        self.host = {"hostname": socket.gethostname(), "cpu": "Fixture CPU", "profile": self.profile}
        self.record_path = rehearsal.record_path(
            self.root, self.profile, self.suite, self.arm,
            f"{BEFORE_REV[:12]}..{AFTER_REV[:12]}")
        self.chain_path = self.base / "paired.yaml"
        self.resolved = {
            "entries": [submit.ResolvedPath("python", sys.executable, "--python")],
            "workdir": str(self.root),
            "campaign_root": str(self.root),
            "toolkit_root": str(REPO_ROOT),
            "library_dir": None,
            "upstream_dir": None,
        }
        self.fake_slurm = FakeSlurm()
        self.enterContext(patch.object(submit, "resolve_target_paths", return_value=self.resolved))
        for name in ("verify_target_paths", "check_saved_runs"):
            self.enterContext(patch.object(submit, name, return_value=[]))
        self.enterContext(patch.object(submit, "verify_boundary_protocol", return_value={
            "ok": True, "deferred": False, "path": "benchmarks/scripts/pinned.sh",
            "found": "b1", "required": "b1",
        }))
        self.enterContext(patch.object(submit, "run_remote_link_preflight", return_value={
            "ran": False, "ok": True, "text": "", "arms": [], "missing_count": 0,
        }))
        rc, text, job = self._run_rehearsal_chain()
        self.assertEqual(rc, 0, text)
        self.assertEqual(job["state"], "COMPLETED", job.get("stderr"))

    def _ssh(self, cmd):
        if "ctk-rehearsal" in " ".join(cmd):
            done = subprocess.run(cmd, capture_output=True, text=True)
            return submit.CommandResult(done.returncode, done.stdout, done.stderr)
        raise AssertionError(f"unexpected ssh call: {cmd!r}")

    def _git_repo(self, name):
        repo = self.base / name
        repo.mkdir()
        subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
        self._git_commit(repo, "init")
        return repo, self._git_head(repo)

    def _git_commit(self, repo, message):
        subprocess.run([
            "git", "-C", str(repo), "-c", "user.email=fixture@example.invalid",
            "-c", "user.name=Fixture", "commit", "--allow-empty", "-q", "-m", message,
        ], check=True, capture_output=True)

    def _git_head(self, repo):
        return subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True).stdout.strip()

    def _write_chain(self, *, before=BEFORE_REV, after=AFTER_REV, jobs=(1, 8, 16),
                     vendor="__default__", rehearsal_command=None):
        data = {
            "kind": "before_after",
            "profile": self.profile,
            "suite": self.suite,
            "revisions": {"before": before, "after": after},
            "rounds": 3,
            "build": {"command": ["echo", "build", "{before}", "{after}"]},
            "cell": {"command": ["echo", "{side}", "{rev}", "{threads}"]},
            "jobs": list(jobs),
        }
        if vendor == "__default__":
            vendor = self.arm
        if vendor is not None:
            data["vendor"] = vendor
        if rehearsal_command is not None:
            data["rehearsal"] = {"command": rehearsal_command, "time": "00:10:00"}
        self.chain_path.write_text(yaml.safe_dump(data, sort_keys=False))

    def _cli(self, *extra):
        out, err = io.StringIO(), io.StringIO()
        rc = submit.main(
            ["--local", "--python", sys.executable, "--chain", str(self.chain_path),
             "--class", "A", "--submit", *extra],
            ssh_runner=self._ssh,
            sbatch_runner=self.fake_slurm.sbatch,
            stdout=out,
            stderr=err,
        )
        return rc, out.getvalue() + err.getvalue()

    def _run_rehearsal_chain(self, *, before=BEFORE_REV, after=AFTER_REV, jobs=(1, 8, 16),
                             command=None, vendor="__default__"):
        """Submit the chain with --rehearsal-job and drain the jobs it actually enqueues."""
        self._write_chain(
            before=before, after=after, jobs=jobs, vendor=vendor,
            rehearsal_command=command or [sys.executable, "-c", "pass"])
        rc, text = self._cli("--rehearsal-job")
        job = None
        if rc == 0:
            self.fake_slurm.drain()
            rehearsal_id = self.fake_slurm.order[0]
            self.rehearsal_job_id = rehearsal_id
            job = dict(self.fake_slurm.jobs[rehearsal_id])
            self.fake_slurm = FakeSlurm()
        return rc, text, job

    def test_paired_rehearsal_record_path_and_matching_submission(self):
        self.assertIn(f"{BEFORE_REV[:12]}..{AFTER_REV[:12]}.json", str(self.record_path))
        self._write_chain()
        rc, text = self._cli()
        self.assertEqual(rc, 0, text)
        self.assertIn("[rehearsal] passed", text)
        self.assertEqual(len(self.fake_slurm.order), 4)

    def test_changed_before_or_after_or_unrehearsed_threads_refused(self):
        self._write_chain(before=OTHER_REV)
        rc, text = self._cli()
        self.assertEqual(rc, 1, text)
        self.assertIn("measured revision 'before' changed", text)
        self.assertEqual(self.fake_slurm.calls, [])

        self._write_chain(after=OTHER_REV)
        rc, text = self._cli()
        self.assertEqual(rc, 1, text)
        self.assertIn("measured revision 'after' changed", text)
        self.assertEqual(self.fake_slurm.calls, [])

        self._write_chain(jobs=(1, 8, 16, 32))
        rc, text = self._cli()
        self.assertEqual(rc, 1, text)
        self.assertIn("thread rows changed", text)
        self.assertEqual(self.fake_slurm.calls, [])

    def test_missing_paired_record_hint_names_rehearsal_job_not_single_revision_rehearsal(self):
        self.record_path.unlink()
        self._write_chain()
        rc, text = self._cli()
        self.assertEqual(rc, 1, text)
        self.assertIn("--rehearsal-job", text)
        self.assertIn("rehearsal:", text)
        self.assertIn("upstream", text)
        self.assertNotIn("make_record", text)
        self.assertNotIn("record_run <profile> <suite> --rehearse-only", text)
        self.assertEqual(self.fake_slurm.calls, [])

    def test_paired_rehearsal_job_writes_record_with_hashes_host_time_and_evidence(self):
        record = json.loads(self.record_path.read_text())
        self.assertEqual(record["revisions"], {"before": BEFORE_REV, "after": AFTER_REV})
        self.assertEqual(record["arms"], [self.arm])
        self.assertEqual(record["threads"], [1, 8, 16])
        self.assertEqual(record["host"]["hostname"], socket.gethostname())
        self.assertTrue(record["recorded_at"])
        self.assertEqual(record["toolkit_commit"], run_state.toolkit_commit())
        self.assertTrue(record["suite_sha256"])
        self.assertTrue(record["descriptor_sha256"])
        self.assertTrue(record["scripts_sha256"] is not None)
        self.assertEqual(record["evidence"]["kind"], "paired_rehearsal_job")
        self.assertEqual(record["evidence"]["job_id"], self.rehearsal_job_id)
        self.assertEqual(record["evidence"]["returncode"], 0)
        receipt_path = Path(record["evidence"]["receipt"])
        self.assertTrue(receipt_path.is_absolute())
        receipt = json.loads(receipt_path.read_text())
        self.assertEqual(receipt["role"], "rehearsal")
        self.assertEqual(receipt["status"], "ok")
        self.assertEqual(str(receipt["job_id"]), self.rehearsal_job_id)
        self.assertEqual(receipt["revisions"], record["revisions"])

    def test_hand_written_paired_record_without_rehearsal_evidence_is_refused(self):
        record = json.loads(self.record_path.read_text())
        record.pop("evidence", None)
        self.record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        self._write_chain()
        rc, text = self._cli()
        self.assertEqual(rc, 1, text)
        self.assertIn("evidence of a passed paired rehearsal job", text)
        self.assertEqual(self.fake_slurm.calls, [])

    def test_failed_paired_rehearsal_job_writes_no_record(self):
        self.record_path.unlink()
        rc, text, job = self._run_rehearsal_chain(
            command=[sys.executable, "-c", "import sys; sys.exit(1)"])
        self.assertEqual(rc, 0, text)
        self.assertEqual(job["state"], "FAILED")
        self.assertNotEqual(job["returncode"], 0)
        self.assertFalse(self.record_path.exists())

    def test_suite_changed_after_paired_rehearsal_is_refused(self):
        suite_path = self.root / "benchmarks" / "suites" / f"{self.suite}.yaml"
        suite_path.write_text(yaml.safe_dump({"schema_version": 1, "id": self.suite, "changed": True}))
        self._write_chain()
        rc, text = self._cli()
        self.assertEqual(rc, 1, text)
        self.assertIn("suite changed", text)
        self.assertEqual(self.fake_slurm.calls, [])

    def test_script_changed_after_paired_rehearsal_is_refused(self):
        (self.root / "scripts" / "run.py").write_text("x = 2\n")
        self._write_chain()
        rc, text = self._cli()
        self.assertEqual(rc, 1, text)
        self.assertIn("scripts changed: scripts/run.py", text)
        self.assertEqual(self.fake_slurm.calls, [])

    def test_descriptor_changed_after_paired_rehearsal_is_refused(self):
        (self.root / "benchmarks" / "campaign.yaml").write_text(self.descriptor_text + "# changed\n")
        self._write_chain()
        rc, text = self._cli()
        self.assertEqual(rc, 1, text)
        self.assertIn("descriptor changed", text)
        self.assertEqual(self.fake_slurm.calls, [])

    def test_toolkit_changed_after_paired_rehearsal_is_refused(self):
        repo, _ = self._git_repo("other-toolkit")
        self.resolved["toolkit_root"] = str(repo)
        self._write_chain()
        rc, text = self._cli()
        self.assertEqual(rc, 1, text)
        self.assertIn("toolkit revision changed", text)
        self.assertEqual(self.fake_slurm.calls, [])

    def test_upstream_checkout_head_is_recorded_and_matches_gate(self):
        repo, head = self._git_repo("upstream")
        self.resolved["upstream_dir"] = str(repo)
        self.record_path.unlink()
        rc, text, job = self._run_rehearsal_chain()
        self.assertEqual(rc, 0, text)
        self.assertEqual(job["state"], "COMPLETED", job.get("stderr"))
        record = json.loads(self.record_path.read_text())
        self.assertEqual(record["revisions"],
                         {"before": BEFORE_REV, "after": AFTER_REV, "upstream": head})
        self._write_chain()
        rc, text = self._cli()
        self.assertEqual(rc, 0, text)
        self.assertIn("[rehearsal] passed", text)

        self.fake_slurm = FakeSlurm()
        self._git_commit(repo, "moved upstream")
        rc, text = self._cli()
        self.assertEqual(rc, 1, text)
        self.assertIn("measured revision 'upstream' changed", text)
        self.assertEqual(self.fake_slurm.calls, [])

    def test_unnamed_chain_arm_records_declared_arm(self):
        self.record_path.unlink()
        rc, text, job = self._run_rehearsal_chain(vendor=None)
        self.assertEqual(rc, 0, text)
        self.assertEqual(job["state"], "COMPLETED", job.get("stderr"))
        record = json.loads(self.record_path.read_text())
        self.assertEqual(record["arms"], ["mkl"])
        self.assertFalse(
            (self.root / "target" / "rehearsals" / self.profile / self.suite / "none").exists())
        self._write_chain(vendor=None)
        rc, text = self._cli()
        self.assertEqual(rc, 0, text)
        self.assertIn("[rehearsal] passed", text)

    def test_rehearsal_fails_without_record_when_inputs_change_during_command(self):
        def run_changing(command, expect):
            if self.record_path.exists():
                self.record_path.unlink()
            rc, text, job = self._run_rehearsal_chain(command=command)
            self.assertEqual(rc, 0, text)
            self.assertEqual(job["state"], "FAILED", job.get("stdout", "") + job.get("stderr", ""))
            self.assertIn("changed during the rehearsal", job["stderr"])
            self.assertIn(expect, job["stderr"])
            self.assertFalse(self.record_path.exists())

        script = self.root / "scripts" / "run.py"
        run_changing(
            [sys.executable, "-c",
             f"import pathlib; pathlib.Path({str(script)!r}).write_text('x = 2\\n')"],
            "scripts changed: scripts/run.py")
        script.write_text("x = 1\n")

        descriptor = self.root / "benchmarks" / "campaign.yaml"
        changed_descriptor = self.descriptor_text + "# changed\n"
        run_changing(
            [sys.executable, "-c",
             f"import pathlib; pathlib.Path({str(descriptor)!r}).write_text("
             f"{changed_descriptor!r})"],
            "descriptor changed")
        descriptor.write_text(self.descriptor_text)

        toolkit, _ = self._git_repo("toolkit-during")
        self.resolved["toolkit_root"] = str(toolkit)
        run_changing(
            ["git", "-C", str(toolkit), "-c", "user.email=fixture@example.invalid",
             "-c", "user.name=Fixture", "commit", "--allow-empty", "-q", "-m", "during"],
            "toolkit revision changed")
        self.resolved["toolkit_root"] = str(REPO_ROOT)

        upstream, _ = self._git_repo("upstream-during")
        self.resolved["upstream_dir"] = str(upstream)
        run_changing(
            ["git", "-C", str(upstream), "-c", "user.email=fixture@example.invalid",
             "-c", "user.name=Fixture", "commit", "--allow-empty", "-q", "-m", "during"],
            "upstream revision changed")
        self.resolved["upstream_dir"] = None

    def test_custom_descriptor_is_hashed_and_matches_gate(self):
        custom = self.root / "benchmarks" / "custom.yaml"
        custom.write_text(yaml.safe_dump({
            "measured": {"protocol": "campaign"},
            "engines": {"algo": "algo", "blas-mkl": "mkl"},
            "vendor_providers": ["mkl"],
            "data_dir": "data/custom",
        }))
        self.resolved["campaign_descriptor"] = str(custom)
        self.record_path.unlink()
        rc, text, job = self._run_rehearsal_chain()
        self.assertEqual(rc, 0, text)
        self.assertEqual(job["state"], "COMPLETED", job.get("stderr"))
        record = json.loads(self.record_path.read_text())
        self.assertEqual(record["descriptor_sha256"], rehearsal.sha256_file(custom))
        self.assertNotEqual(
            record["descriptor_sha256"],
            rehearsal.sha256_file(self.root / "benchmarks" / "campaign.yaml"))
        self._write_chain()
        rc, text = self._cli()
        self.assertEqual(rc, 0, text)
        self.assertIn("[rehearsal] passed", text)

    def test_paired_record_without_numeric_job_id_or_matching_receipt_is_refused(self):
        record = json.loads(self.record_path.read_text())
        receipt_path = Path(record["evidence"]["receipt"])
        receipt_text = receipt_path.read_text()

        bad = json.loads(json.dumps(record))
        bad["evidence"]["job_id"] = "local"
        self.record_path.write_text(json.dumps(bad, indent=2, sort_keys=True) + "\n")
        self._write_chain()
        rc, text = self._cli()
        self.assertEqual(rc, 1, text)
        self.assertIn("numeric Slurm job id", text)
        self.assertEqual(self.fake_slurm.calls, [])

        self.record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        receipt_path.unlink()
        rc, text = self._cli()
        self.assertEqual(rc, 1, text)
        self.assertIn("cannot read paired rehearsal job receipt", text)
        self.assertEqual(self.fake_slurm.calls, [])

        receipt = json.loads(receipt_text)
        receipt["status"] = "failed"
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        rc, text = self._cli()
        self.assertEqual(rc, 1, text)
        self.assertIn("receipt status is not 'ok'", text)
        self.assertEqual(self.fake_slurm.calls, [])

        receipt_path.write_text(receipt_text)
        bad = json.loads(json.dumps(record))
        bad["evidence"]["receipt"] = "target/campaign-submit/relative.json"
        self.record_path.write_text(json.dumps(bad, indent=2, sort_keys=True) + "\n")
        rc, text = self._cli()
        self.assertEqual(rc, 1, text)
        self.assertIn("receipt path is not absolute", text)
        self.assertEqual(self.fake_slurm.calls, [])

    def test_rehearsal_job_without_slurm_job_id_writes_no_record(self):
        self.record_path.unlink()
        payload = {
            "role": "rehearsal",
            "name": "rehearsal",
            "before": BEFORE_REV,
            "after": AFTER_REV,
            "command": [sys.executable, "-c", "pass"],
            "env": {},
            "receipt_dir": str(self.root / "target" / "campaign-submit"),
            "campaign_root": str(self.root),
            "profile": self.profile,
            "suites": [self.suite],
            "arms_by_suite": {self.suite: [self.arm]},
            "threads": [1, 8, 16],
        }
        env = {k: v for k, v in os.environ.items() if k != "SLURM_JOB_ID"}
        with patch.dict(os.environ, env, clear=True):
            rc = submit_chain._run_paired_build(submit_chain._encode_payload(payload))
        self.assertNotEqual(rc, 0)
        self.assertFalse(self.record_path.exists())

    def test_make_record_refuses_paired_revisions(self):
        with self.assertRaises(ValueError):
            rehearsal.make_record(
                self.root, profile=self.profile, suite_id=self.suite, arm=self.arm,
                threads=[1], revisions={"before": BEFORE_REV, "after": AFTER_REV},
                toolkit_commit=run_state.toolkit_commit(), host=self.host)

    def test_rehearsal_override_exports_override_to_every_job(self):
        self._write_chain(after=OTHER_REV)
        rc, text = self._cli("--rehearsal-override", "rehearsed on evo before evo2 submit")
        self.assertEqual(rc, 0, text)
        self.assertIn("[rehearsal] override: rehearsed on evo before evo2 submit", text)
        self.assertEqual(len(self.fake_slurm.order), 4)
        for jid in self.fake_slurm.order:
            self.assertTrue(
                any(re.search(r"CAMPAIGN_REHEARSAL_OVERRIDE=", a) for a in self.fake_slurm.jobs[jid]["argv"])
            )


if __name__ == "__main__":
    unittest.main()
