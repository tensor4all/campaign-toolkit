"""Serial Slurm chains: the submitter never enqueues a cell it might need to hold."""
from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import json
import os
import re
import shlex
import shutil
import string
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path

import yaml

from . import outputs, rehearsal
from .submit import (
    SHORT_JOB_MAX_SECONDS,
    SubmitError,
    format_dry_run_report,
    parse_slurm_time,
    preflight_submit,
    run_submit,
    validate_caller_sbatch_args,
    validate_dependencies,
)

_AXES = {"shape", "dtype", "threads"}
_REV_RE = re.compile(r"[0-9a-fA-F]{7,40}")
_NAME_RE = re.compile(r"[\w.+:-]+")
_ENV_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_BEFORE_AFTER_TOP_KEYS = frozenset({
    "kind", "revisions", "rounds", "time", "job_name",
    "profile", "suite", "suites", "vendor", "arm", "arms", "binary",
    "nodes", "ntasks", "cpus_per_task", "gres", "mem",
    "receipt_dir", "rehearsal", "build", "cell", "steps", "jobs",
})
_BUILD_KEYS = frozenset({"command", "time", "name", "env"})
_STEP_KEYS = frozenset({"name", "command", "env", "threads", "rounds"})
_CELL_KEYS = frozenset({"name", "command", "env", "rounds"})
_JOB_KEYS = frozenset({"threads", "name", "time", "env", "command", "steps", "rounds"})
_BUILD_PLACEHOLDERS = frozenset({"before", "after", "python", "profile", "suite", "vendor"})
_STEP_PLACEHOLDERS = frozenset({
    "before", "after", "side", "rev", "round", "rounds", "seq",
    "threads", "job", "step", "python", "profile", "suite", "vendor",
})
_MEASUREMENT_ENV_EXACT = frozenset({
    "PATH", "PYTHONPATH", "PYTHONHOME", "PYTHONOPTIMIZE", "PYTHONNOUSERSITE",
    "LD_LIBRARY_PATH", "LD_PRELOAD", "LIBRARY_PATH", "CPATH",
    "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "PKG_CONFIG_PATH",
    "CC", "CXX", "FC", "AR", "LD", "CFLAGS", "CXXFLAGS", "FFLAGS", "LDFLAGS", "CPPFLAGS",
    "RUSTFLAGS", "RUSTDOCFLAGS", "RUSTC", "RUSTC_WRAPPER", "RUSTUP_TOOLCHAIN",
    "MKLROOT", "AOCL_ROOT", "ROCM_PATH", "CUDA_HOME", "CUDA_PATH", "ONEAPI_ROOT",
    "RAYON_NUM_THREADS", "GOTO_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
    "JULIA_DEPOT_PATH", "JULIA_PROJECT", "JULIA_NUM_THREADS",
    "IDLE_PROFILE_DIRS",
})
_MEASUREMENT_ENV_PREFIXES = (
    "CAMPAIGN_", "PINNED_", "FBENCH_", "BENCH_",
    "CARGO_", "RUST_", "RUSTC_", "RUSTUP_",
    "CMAKE_", "LLVM_", "CLANG_", "GCC_", "INTEL_", "ONEAPI_",
    "MKL_", "AOCL_", "BLIS_", "OPENBLAS_", "OMP_", "GOMP_", "KMP_", "TBB_", "FLAME_",
    "LAPACK_", "BLAS_",
    "CUDA_", "ROCR_", "ROCM_", "HIP_", "HSA_", "GPU_", "NCCL_", "CUBLAS_", "CUDNN_", "MAGMA_",
)


def _measurement_env(environ):
    return {
        k: v for k, v in environ.items()
        if (k in _MEASUREMENT_ENV_EXACT or k.startswith(_MEASUREMENT_ENV_PREFIXES))
        and not k.startswith("CAMPAIGN_SUBMIT_")
    }


def _load(path):
    try:
        data = yaml.safe_load(path.read_text())
        base, fixed, pilot, cells = (data[k] for k in ("record_args", "fixed", "pilot", "cells"))
        if (not isinstance(fixed, dict) or fixed.keys() != {"regime", "family", "order"} or
                not all(isinstance(v, str) for v in fixed.values()) or not fixed["regime"] or not fixed["family"]):
            raise ValueError("fixed must set regime, family and order (empty order is allowed)")
        if (not isinstance(base, list) or len(base) < 2 or
                not all(isinstance(v, str) for v in base) or
                any(v == "--" or v.startswith(("--sha", "--dty", "--th", "--cell", "--regime", "--famil")) for v in base)):
            raise ValueError("record_args must be recorder argv without cell selectors")
        if not isinstance(cells, list) or not cells:
            raise ValueError("cells must be a nonempty list")
        for cell in [pilot, *cells]:
            if (not isinstance(cell, dict) or cell.keys() != _AXES or
                    not all(re.fullmatch(r"[\w.+:-]+", str(cell[k])) for k in _AXES) or
                    not re.fullmatch(r"[1-9][0-9]*", str(cell["threads"]))):
                raise ValueError("each cell needs one shape, dtype and positive thread count")
        return base, fixed, pilot, cells
    except (OSError, yaml.YAMLError, KeyError, TypeError, ValueError) as exc:
        raise SubmitError(f"invalid chain file {path}: {exc}", exit_code=2) from exc


def _read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _ensure_job_output_dirs(receipt_dir, jobs=()):
    """Create the generated job's output directories before its first long step.

    `jobs` names every cell job and its steps, so a rehearsal or build job checks all
    per-cell directories before the cells run. Returns the absolute base, logs and results
    directories exported to the job command.
    """
    base = Path.cwd()
    logs_dir = base / "logs"
    results_dir = base / "results"
    dirs = [Path(receipt_dir), logs_dir, results_dir]
    for job in jobs:
        cell_dir = results_dir / str(job["name"])
        dirs.append(cell_dir)
        dirs.extend(cell_dir / str(step) for step in job.get("steps") or ())
    outputs.ensure_output_dirs(dirs)
    return base, logs_dir, results_dir


def _now_iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def abba_sequence(rounds):
    """Mirrored ABBA pass order for ``rounds`` outer rounds (at least 3).

    Odd rounds run ``(before, after)``; even rounds run ``(after, before)``.
    """
    if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 3:
        raise ValueError(f"ABBA rounds must be an integer >= 3, got {rounds!r}")
    seq = []
    for round_no in range(1, rounds + 1):
        if round_no % 2 == 1:
            seq.append(("before", round_no))
            seq.append(("after", round_no))
        else:
            seq.append(("after", round_no))
            seq.append(("before", round_no))
    return seq


def _validate_positive_int(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer, got {value!r}")
    return value


def _validate_rounds(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value < 3:
        raise ValueError(f"{label} must be an integer >= 3 (ABBA), got {value!r}")
    return value


def _validate_name(value, label):
    if not isinstance(value, str) or not _NAME_RE.fullmatch(value):
        raise ValueError(f"{label} must match [\\w.+:-]+, got {value!r}")
    return value


def _validate_command(value, label):
    if not isinstance(value, list) or not value or not all(isinstance(v, str) and v for v in value):
        raise ValueError(f"{label} must be a nonempty list of nonempty strings")
    return list(value)


def _validate_env_map(value, label):
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    out = {}
    for k, v in value.items():
        if not isinstance(k, str) or not _ENV_KEY_RE.fullmatch(k):
            raise ValueError(f"{label} has invalid variable name {k!r}")
        if isinstance(v, bool) or (v is not None and not isinstance(v, (str, int, float))):
            raise ValueError(f"{label}.{k} must be a string, number or null")
        out[k] = None if v is None else str(v)
    return out


def _validate_placeholders(text, allowed, values, label):
    for _, field_name, format_spec, conversion in string.Formatter().parse(text):
        if field_name is None:
            continue
        if format_spec or conversion or field_name not in allowed:
            raise ValueError(f"{label} uses unsupported placeholder {{{field_name}}}")
        if field_name in values and values[field_name] is None:
            raise ValueError(f"{label} references {{{field_name}}}, which is not set")


def _format_text(text, values, allowed, label):
    _validate_placeholders(text, allowed, values, label)
    return text.format_map(values)


def _validate_job_time(time_spec, label):
    seconds = parse_slurm_time(str(time_spec))
    if seconds > SHORT_JOB_MAX_SECONDS:
        raise SubmitError(
            f"before_after chain job {label!r} time {time_spec!r} exceeds the "
            f"{SHORT_JOB_MAX_SECONDS // 60}-minute limit (01:00:00)",
            exit_code=2,
        )
    return str(time_spec)


def _parse_step(raw, idx, default_rounds, allowed_keys, label):
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be a mapping")
    unknown = set(raw) - allowed_keys
    if unknown:
        raise ValueError(f"{label} has unknown key(s): {', '.join(sorted(unknown))}")
    name = _validate_name(raw.get("name", f"step-{idx}"), f"{label}.name")
    command = _validate_command(raw.get("command"), f"{label}.command")
    env = _validate_env_map(raw.get("env"), f"{label}.env")
    rounds = _validate_rounds(raw.get("rounds", default_rounds), f"{label}.rounds")
    threads = None
    if "threads" in raw and raw["threads"] is not None:
        raw_threads = raw["threads"]
        if not isinstance(raw_threads, list) or not raw_threads:
            raise ValueError(f"{label}.threads must be a nonempty list of positive integers")
        threads = [_validate_positive_int(t, f"{label}.threads") for t in raw_threads]
    return {"name": name, "command": command, "env": env, "threads": threads, "rounds": rounds}


def _as_str_list(value, label):
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(v, str) and v for v in value):
        return list(value)
    raise ValueError(f"{label} must be a string or list of strings")


def _load_before_after(path, data, spec, args):
    try:
        unknown = set(data) - _BEFORE_AFTER_TOP_KEYS
        if unknown:
            raise ValueError(f"unknown top-level key(s): {', '.join(sorted(unknown))}")
        revs = data.get("revisions")
        if not isinstance(revs, dict) or set(revs) != {"before", "after"}:
            raise ValueError("revisions must be a mapping with 'before' and 'after'")
        before = revs["before"]
        after = revs["after"]
        for side, rev in (("before", before), ("after", after)):
            if not isinstance(rev, str) or not _REV_RE.fullmatch(rev):
                raise ValueError(f"revisions.{side} must be 7 to 40 hex digits, got {rev!r}")
        if rehearsal.same_commit(before, after):
            raise ValueError(f"revisions.before and revisions.after must differ, got {before!r}")
        rounds = _validate_rounds(data.get("rounds", 3), "rounds")
        default_time = (
            args.time if args.time is not None
            else (str(data["time"]) if data.get("time") is not None else spec.time)
        )
        _validate_job_time(default_time, "default")

        raw_build = data.get("build")
        if not isinstance(raw_build, dict):
            raise ValueError("build must be a mapping with 'command'")
        unknown_build = set(raw_build) - _BUILD_KEYS
        if unknown_build:
            raise ValueError(f"build has unknown key(s): {', '.join(sorted(unknown_build))}")
        build_time = str(raw_build["time"]) if raw_build.get("time") is not None else default_time
        _validate_job_time(build_time, "build")
        build = {
            "name": _validate_name(raw_build.get("name", "build"), "build.name"),
            "command": _validate_command(raw_build.get("command"), "build.command"),
            "env": _validate_env_map(raw_build.get("env"), "build.env"),
            "time": build_time,
        }

        rehearsal_cfg = None
        if data.get("rehearsal") is not None:
            raw_reh = data["rehearsal"]
            if not isinstance(raw_reh, dict):
                raise ValueError("rehearsal must be a mapping with 'command'")
            unknown_reh = set(raw_reh) - _BUILD_KEYS
            if unknown_reh:
                raise ValueError(f"rehearsal has unknown key(s): {', '.join(sorted(unknown_reh))}")
            reh_time = str(raw_reh["time"]) if raw_reh.get("time") is not None else "00:15:00"
            _validate_job_time(reh_time, "rehearsal")
            rehearsal_cfg = {
                "name": _validate_name(raw_reh.get("name", "rehearsal"), "rehearsal.name"),
                "command": _validate_command(raw_reh.get("command"), "rehearsal.command"),
                "env": _validate_env_map(raw_reh.get("env"), "rehearsal.env"),
                "time": reh_time,
            }

        if data.get("cell") is not None and data.get("steps") is not None:
            raise ValueError("'cell' and 'steps' are mutually exclusive")
        shared_steps = None
        if data.get("cell") is not None:
            shared_steps = [_parse_step(data["cell"], 1, rounds, _CELL_KEYS, "cell")]
        elif data.get("steps") is not None:
            raw_steps = data["steps"]
            if not isinstance(raw_steps, list) or not raw_steps:
                raise ValueError("steps must be a nonempty list")
            shared_steps = [
                _parse_step(item, idx, rounds, _STEP_KEYS, f"steps[{idx - 1}]")
                for idx, item in enumerate(raw_steps, 1)
            ]

        raw_jobs = data.get("jobs")
        if not isinstance(raw_jobs, list) or not raw_jobs:
            raise ValueError("jobs must be a nonempty list")
        jobs = []
        seen_names = {build["name"]}
        if rehearsal_cfg is not None:
            if rehearsal_cfg["name"] in seen_names:
                raise ValueError(f"duplicate job name {rehearsal_cfg['name']!r} (collides with build.name)")
            seen_names.add(rehearsal_cfg["name"])
        for idx, raw_job in enumerate(raw_jobs, 1):
            label = f"jobs[{idx - 1}]"
            if isinstance(raw_job, int) and not isinstance(raw_job, bool):
                raw_job = {"threads": raw_job}
            if not isinstance(raw_job, dict):
                raise ValueError(f"{label} must be a positive thread count or a mapping")
            unknown_job = set(raw_job) - _JOB_KEYS
            if unknown_job:
                raise ValueError(f"{label} has unknown key(s): {', '.join(sorted(unknown_job))}")
            threads = _validate_positive_int(raw_job.get("threads"), f"{label}.threads")
            name = _validate_name(raw_job.get("name", f"{threads}T"), f"{label}.name")
            if name in seen_names:
                raise ValueError(f"duplicate job name {name!r} in jobs")
            seen_names.add(name)
            job_rounds = _validate_rounds(raw_job.get("rounds", rounds), f"{label}.rounds")
            job_time = str(raw_job["time"]) if raw_job.get("time") is not None else default_time
            _validate_job_time(job_time, name)
            job_env = _validate_env_map(raw_job.get("env"), f"{label}.env")

            if raw_job.get("command") is not None and raw_job.get("steps") is not None:
                raise ValueError(f"{label} cannot set both 'command' and 'steps'")
            if raw_job.get("command") is not None:
                job_steps = [{
                    "name": "cell",
                    "command": _validate_command(raw_job["command"], f"{label}.command"),
                    "env": {},
                    "threads": None,
                    "rounds": job_rounds,
                }]
            elif raw_job.get("steps") is not None:
                raw_job_steps = raw_job["steps"]
                if not isinstance(raw_job_steps, list) or not raw_job_steps:
                    raise ValueError(f"{label}.steps must be a nonempty list")
                job_steps = [
                    _parse_step(item, s_idx, job_rounds, _CELL_KEYS, f"{label}.steps[{s_idx - 1}]")
                    for s_idx, item in enumerate(raw_job_steps, 1)
                ]
            elif shared_steps is not None:
                job_steps = [
                    {**step, "rounds": raw_job["rounds"] if "rounds" in raw_job else step["rounds"]}
                    for step in shared_steps
                    if step["threads"] is None or threads in step["threads"]
                ]
            else:
                raise ValueError(f"{label} has no steps (define top-level cell/steps or per-job command/steps)")
            if not job_steps:
                raise ValueError(f"job {name!r} (threads={threads}) has no matching steps")
            step_names = [s["name"] for s in job_steps]
            if len(step_names) != len(set(step_names)):
                raise ValueError(f"job {name!r} has duplicate step names")
            jobs.append({
                "name": name,
                "threads": threads,
                "time": job_time,
                "rounds": job_rounds,
                "env": job_env,
                "steps": job_steps,
            })

        profile = spec.profile or (str(data["profile"]) if data.get("profile") else None)
        yaml_suites = _as_str_list(data.get("suite"), "suite") + _as_str_list(data.get("suites"), "suites")
        suites = tuple(spec.suites) if spec.suites else tuple(dict.fromkeys(yaml_suites))
        vendor = spec.vendor or (str(data["vendor"]) if data.get("vendor") else None)
        yaml_arms = _as_str_list(data.get("arm"), "arm") + _as_str_list(data.get("arms"), "arms")
        arms = tuple(spec.arms) if spec.arms else tuple(dict.fromkeys(yaml_arms))
        binary = spec.binary or (str(data["binary"]) if data.get("binary") else None)
        job_name = spec.job_name or (str(data["job_name"]) if data.get("job_name") else path.stem)
        _validate_name(job_name, "job_name")
        receipt_dir = str(data.get("receipt_dir") or "target/campaign-submit")

        nodes = spec.nodes if spec.nodes is not None else (
            _validate_positive_int(data["nodes"], "nodes") if data.get("nodes") is not None else None)
        ntasks = spec.ntasks if spec.ntasks is not None else (
            _validate_positive_int(data["ntasks"], "ntasks") if data.get("ntasks") is not None else None)
        cpus_per_task = spec.cpus_per_task if spec.cpus_per_task is not None else (
            _validate_positive_int(data["cpus_per_task"], "cpus_per_task")
            if data.get("cpus_per_task") is not None else None)
        gres = spec.gres or (str(data["gres"]) if data.get("gres") else None)
        mem = spec.mem or (str(data["mem"]) if data.get("mem") else None)

        return {
            "before": before,
            "after": after,
            "rounds": rounds,
            "build": build,
            "rehearsal": rehearsal_cfg,
            "jobs": jobs,
            "profile": profile,
            "suites": suites,
            "vendor": vendor,
            "arms": arms,
            "binary": binary,
            "job_name": job_name,
            "receipt_dir": receipt_dir,
            "nodes": nodes,
            "ntasks": ntasks,
            "cpus_per_task": cpus_per_task,
            "gres": gres,
            "mem": mem,
        }
    except SubmitError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise SubmitError(f"invalid before_after chain file {path}: {exc}", exit_code=2) from exc


def _encode_payload(data):
    return base64.urlsafe_b64encode(json.dumps(data, sort_keys=True).encode("utf-8")).decode("ascii")


def _decode_payload(text):
    try:
        data = json.loads(base64.urlsafe_b64decode(str(text).encode("ascii")).decode("utf-8"))
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        raise SubmitError(f"invalid paired worker payload: {exc}", exit_code=2) from exc
    if not isinstance(data, dict):
        raise SubmitError("invalid paired worker payload: expected JSON object", exit_code=2)
    return data


def _prepare_before_after_payloads(cfg, python_bin, campaign_root=None, descriptor_path=None,
                                   upstream_dir=None, toolkit_root=None, arms_by_suite=None):
    """Expand fixed placeholders and validate all step templates up front."""
    suite_val = cfg["suites"][0] if len(cfg["suites"]) == 1 else None
    fixed_vars = {
        "before": cfg["before"],
        "after": cfg["after"],
        "python": python_bin,
        "profile": cfg["profile"],
        "suite": suite_val,
        "vendor": cfg["vendor"],
    }
    try:
        def expand_build(block, label):
            cmd = [
                _format_text(tok, fixed_vars, _BUILD_PLACEHOLDERS, f"{label}.command[{i}]")
                for i, tok in enumerate(block["command"])
            ]
            env = {
                k: None if v is None else _format_text(v, fixed_vars, _BUILD_PLACEHOLDERS, f"{label}.env.{k}")
                for k, v in block["env"].items()
            }
            return {
                "role": label,
                "name": block["name"],
                "before": cfg["before"],
                "after": cfg["after"],
                "command": cmd,
                "env": env,
                "receipt_dir": cfg["receipt_dir"],
                "output_jobs": [
                    {"name": job["name"], "steps": [step["name"] for step in job["steps"]]}
                    for job in cfg["jobs"]
                ],
            }

        build_payload = expand_build(cfg["build"], "build")
        rehearsal_payload = expand_build(cfg["rehearsal"], "rehearsal") if cfg["rehearsal"] else None
        if rehearsal_payload is not None:
            named_arms = list(dict.fromkeys([
                *cfg["arms"],
                *([cfg["vendor"]] if cfg["vendor"] else []),
            ]))
            if isinstance(arms_by_suite, dict):
                resolved_arms = {suite: list(arms_by_suite.get(suite) or [None])
                                 for suite in cfg["suites"]}
            else:
                resolved_arms = {suite: (named_arms or [None]) for suite in cfg["suites"]}
            rehearsal_payload.update({
                "campaign_root": campaign_root,
                "descriptor": descriptor_path,
                "upstream_dir": upstream_dir,
                "toolkit_root": toolkit_root,
                "profile": cfg["profile"],
                "suites": list(cfg["suites"]),
                "arms": named_arms,
                "arms_by_suite": resolved_arms,
                "threads": sorted({job["threads"] for job in cfg["jobs"]}),
            })

        job_payloads = []
        for job in cfg["jobs"]:
            sample_vars = {
                **fixed_vars,
                "side": "before",
                "rev": cfg["before"],
                "round": 1,
                "rounds": job["rounds"],
                "seq": 1,
                "threads": job["threads"],
                "job": job["name"],
                "step": "step",
            }
            for k, v in job["env"].items():
                if v is not None:
                    _validate_placeholders(v, _STEP_PLACEHOLDERS, sample_vars, f"job {job['name']}.env.{k}")
            prepared_steps = []
            for step in job["steps"]:
                step_sample = {**sample_vars, "step": step["name"], "rounds": step["rounds"]}
                for i, tok in enumerate(step["command"]):
                    _validate_placeholders(
                        tok, _STEP_PLACEHOLDERS, step_sample,
                        f"job {job['name']} step {step['name']}.command[{i}]",
                    )
                for k, v in step["env"].items():
                    if v is not None:
                        _validate_placeholders(
                            v, _STEP_PLACEHOLDERS, step_sample,
                            f"job {job['name']} step {step['name']}.env.{k}",
                        )
                prepared_steps.append({
                    "name": step["name"],
                    "rounds": step["rounds"],
                    "command": list(step["command"]),
                    "env": dict(step["env"]),
                })
            job_payloads.append({
                "role": "cell",
                "name": job["name"],
                "threads": job["threads"],
                "before": cfg["before"],
                "after": cfg["after"],
                "rounds": job["rounds"],
                "python": python_bin,
                "profile": cfg["profile"],
                "suite": suite_val,
                "vendor": cfg["vendor"],
                "receipt_dir": cfg["receipt_dir"],
                "env": dict(job["env"]),
                "steps": prepared_steps,
            })
        return build_payload, rehearsal_payload, job_payloads
    except ValueError as exc:
        raise SubmitError(f"invalid before_after chain placeholder: {exc}", exit_code=2) from exc


def _validate_chain_foreign_dependency(spec):
    if spec.dependency:
        clauses = [c.strip().lstrip("?") for c in re.split(r"[,?]", spec.dependency)
                   if c.strip().lstrip("?")]
        for clause in clauses:
            kind, sep, _ = clause.partition(":")
            if not sep or kind != "after":
                raise SubmitError(
                    "managed chains manage afterok/afterany themselves; only "
                    "--dependency after:<job id> for a foreign job (with --after-foreign) is allowed",
                    exit_code=2)
    if spec.dependency or spec.after_foreign:
        return validate_dependencies(spec, ())
    return []


def run_before_after_chain(args, spec, data, ssh_runner, sbatch_runner, out):
    if args.run_pilot or args.pilot_job_id:
        raise SubmitError(
            "before_after chains do not use --run-pilot or --pilot-job-id; "
            "run --dry-run to preview and --submit to enqueue",
            exit_code=2,
        )
    if (spec.script or spec.wrap or spec.sbatch_args or spec.threads or spec.cells or
            spec.rev or spec.error or spec.output or spec.export or
            any(key.startswith("SBATCH_") for key in os.environ)):
        raise SubmitError(
            "before_after chains manage payload, dependencies, threads, cell selectors, "
            "revisions, stderr, output and Slurm options themselves",
            exit_code=2,
        )
    if spec.rehearsal_job and spec.rehearsal_override is not None:
        raise SubmitError("--rehearsal-job and --rehearsal-override are mutually exclusive", exit_code=2)
    if spec.rehearsal_override is not None and not spec.rehearsal_override.strip():
        raise SubmitError("a rehearsal override requires a written reason", exit_code=2)
    validate_caller_sbatch_args(spec)
    foreign_records = _validate_chain_foreign_dependency(spec)

    cfg = _load_before_after(Path(args.chain), data, spec, args)
    # Validate placeholders early before touching any remote host.
    _prepare_before_after_payloads(cfg, spec.python)
    if spec.rehearsal_job and cfg["rehearsal"] is None:
        raise SubmitError(
            "before_after --rehearsal-job requires a 'rehearsal:' block in the chain file: "
            "record_run --rehearse-only records only HEAD (after), not the paired before/after "
            "revisions; a passing `rehearsal:` job writes the paired record itself, "
            "or pass --rehearsal-override \"<reason>\"",
            exit_code=2,
        )

    all_threads = tuple(sorted({job["threads"] for job in cfg["jobs"]}))
    base_spec = replace(
        spec,
        parsable=True,
        exclusive=True,
        profile=cfg["profile"],
        suites=cfg["suites"],
        vendor=cfg["vendor"],
        arms=cfg["arms"],
        binary=cfg["binary"],
        nodes=cfg["nodes"],
        ntasks=cfg["ntasks"],
        cpus_per_task=cfg["cpus_per_task"],
        gres=cfg["gres"],
        mem=cfg["mem"],
        threads=all_threads,
        rev=cfg["after"],
        revisions=(("before", cfg["before"]), ("after", cfg["after"])),
        rehearsal_job=False,
        time=cfg["build"]["time"],
        job_name=cfg["job_name"],
        wrap="exec true",
    )

    use_rehearsal_job = bool(spec.rehearsal_job)
    preflight = preflight_submit(
        base_spec,
        is_submit=bool(args.submit),
        ssh_runner=ssh_runner,
        require_rehearsal=not use_rehearsal_job,
        require_binary=bool(base_spec.binary),
    )

    entries = preflight["entries"]
    py_entry = next((e for e in entries if e.role == "python"), None)
    target_python = py_entry.path if py_entry else base_spec.python
    campaign_root = preflight["resolved"].get("campaign_root") or preflight["resolved"].get("workdir")
    descriptor_path = preflight["resolved"].get("campaign_descriptor")
    named_arms = list(dict.fromkeys([
        *cfg["arms"],
        *([cfg["vendor"]] if cfg["vendor"] else []),
    ]))
    arms_by_suite = None
    if use_rehearsal_job and not named_arms:
        from .submit import rehearsal_declarations
        declared = rehearsal_declarations(base_spec, preflight["resolved"], ssh_runner=ssh_runner)
        arms_by_suite = {}
        for suite in cfg["suites"]:
            info = declared.get(suite) if isinstance(declared.get(suite), dict) else {}
            if "arms" not in info:
                raise SubmitError(
                    f"before_after --rehearsal-job cannot read the suite declaration for {suite!r}; "
                    "name the arm with `vendor`/`arm`/`arms` in the chain or fix the suite on the "
                    "target host", exit_code=1)
            declared_arms = info.get("arms")
            arms_by_suite[suite] = (
                list(declared_arms) if isinstance(declared_arms, list) and declared_arms else [None])
    build_payload, rehearsal_payload, job_payloads = _prepare_before_after_payloads(
        cfg, target_python, campaign_root=campaign_root, descriptor_path=descriptor_path,
        upstream_dir=preflight["resolved"].get("upstream_dir"),
        toolkit_root=preflight["resolved"].get("toolkit_root") or base_spec.toolkit_root,
        arms_by_suite=arms_by_suite)

    def wrap_for(flag, payload):
        return "exec " + shlex.join([target_python, "-m", "campaign_toolkit.submit_chain",
                                     flag, _encode_payload(payload)])

    # Check every job's wrap directives before submitting anything.
    rehearsal_specs = []
    if use_rehearsal_job:
        rehearsal_specs = [replace(
            base_spec,
            dependency=None, after_foreign=(), foreign_reason=None,
            time=cfg["rehearsal"]["time"],
            job_name=f"{cfg['job_name']}-{cfg['rehearsal']['name']}",
            wrap=wrap_for("--run-paired-build", rehearsal_payload),
            rehearsal_job=False, rehearsal_override=None,
        )]

    build_wrap = wrap_for("--run-paired-build", build_payload)
    cell_wraps = [wrap_for("--run-paired-job", payload) for payload in job_payloads]
    from .submit import verify_script_directives
    for candidate_wrap in [*(item.wrap for item in rehearsal_specs), build_wrap, *cell_wraps]:
        verify_script_directives(replace(base_spec, wrap=candidate_wrap), preflight["resolved"],
                                 ssh_runner=ssh_runner)

    foreign_pending = bool(spec.dependency)
    rehearsal_results = []
    rehearsal_ids = []
    submitted_jobs = []
    build_dep = None
    build_res = None
    build_id = "<build>"
    cell_results = []
    try:
        for idx, reh_spec in enumerate(rehearsal_specs, 1):
            reh_dep_parts = []
            if rehearsal_ids:
                reh_dep_parts.append(f"afterok:{rehearsal_ids[-1]}")
            if foreign_pending and spec.dependency:
                reh_dep_parts.append(spec.dependency)
            reh_dep = ",".join(reh_dep_parts) or None
            reh_job = replace(
                reh_spec,
                dependency=reh_dep,
                after_foreign=tuple(spec.after_foreign) if foreign_pending else (),
                foreign_reason=spec.foreign_reason if foreign_pending else None,
            )
            foreign_pending = False
            res = run_submit(
                reh_job,
                submit=bool(args.submit),
                wait=False,
                ssh_runner=ssh_runner,
                sbatch_runner=sbatch_runner,
                require_rehearsal=False,
                require_binary=False,
                preflight=preflight,
                known_chain_ids=tuple(rehearsal_ids),
            )
            if args.submit:
                reh_id = res.get("job_id") or ""
                if not re.fullmatch(r"[1-9][0-9]*", reh_id):
                    raise SubmitError(f"rehearsal job submission returned no job id: {reh_id!r}")
                submitted_jobs.append({"role": "rehearsal", "name": reh_job.job_name, "job_id": reh_id})
            else:
                reh_id = f"<rehearsal-{idx}>" if len(rehearsal_specs) > 1 else "<rehearsal>"
            rehearsal_ids.append(reh_id)
            rehearsal_results.append({
                "name": reh_job.job_name,
                "time": reh_job.time,
                "job_id": res.get("job_id") if args.submit else None,
                "placeholder_id": reh_id,
                "sbatch_argv": res["sbatch_argv"],
                "sbatch_exec_argv": res["sbatch_exec_argv"],
                "sbatch_line": res["sbatch_line"],
            })

        build_dep_parts = []
        if rehearsal_ids:
            build_dep_parts.append("afterok:" + ":".join(rehearsal_ids))
        if foreign_pending and spec.dependency:
            build_dep_parts.append(spec.dependency)
        build_dep = ",".join(build_dep_parts) or None
        build_spec = replace(
            base_spec,
            dependency=build_dep,
            after_foreign=tuple(spec.after_foreign) if foreign_pending else (),
            foreign_reason=spec.foreign_reason if foreign_pending else None,
            rehearsal_job=False,
            time=cfg["build"]["time"],
            job_name=f"{cfg['job_name']}-{cfg['build']['name']}",
            wrap=build_wrap,
        )
        foreign_pending = False
        build_res = run_submit(
            build_spec,
            submit=bool(args.submit),
            wait=False,
            ssh_runner=ssh_runner,
            sbatch_runner=sbatch_runner,
            require_rehearsal=False,
            require_binary=False,
            preflight=preflight,
            known_chain_ids=tuple(rehearsal_ids),
        )
        if args.submit:
            build_id = build_res.get("job_id") or ""
            if not re.fullmatch(r"[1-9][0-9]*", build_id):
                raise SubmitError(f"build job submission returned no job id: {build_id!r}")
            submitted_jobs.append({"role": "build", "name": build_spec.job_name, "job_id": build_id})
        else:
            build_id = "<build>"

        prev_cell_id = None
        for idx, (job_cfg, cell_wrap) in enumerate(zip(cfg["jobs"], cell_wraps), 1):
            dep_parts = [f"afterok:{build_id}"]
            if prev_cell_id is not None:
                dep_parts.append(f"afterany:{prev_cell_id}")
            cell_dep = ",".join(dep_parts)
            known_ids = tuple(item for item in (build_id, prev_cell_id) if item)
            cell_spec = replace(
                base_spec,
                dependency=cell_dep,
                after_foreign=(),
                foreign_reason=None,
                rehearsal_job=False,
                threads=(job_cfg["threads"],),
                time=job_cfg["time"],
                job_name=f"{cfg['job_name']}-{job_cfg['name']}",
                wrap=cell_wrap,
            )
            cell_res = run_submit(
                cell_spec,
                submit=bool(args.submit),
                wait=False,
                ssh_runner=ssh_runner,
                sbatch_runner=sbatch_runner,
                require_rehearsal=False,
                require_binary=False,
                preflight=preflight,
                known_chain_ids=known_ids,
            )
            if args.submit:
                cell_id = cell_res.get("job_id") or ""
                if not re.fullmatch(r"[1-9][0-9]*", cell_id):
                    raise SubmitError(f"cell job {job_cfg['name']!r} submission returned no job id: {cell_id!r}")
                submitted_jobs.append({"role": "cell", "name": job_cfg["name"], "job_id": cell_id})
            else:
                cell_id = f"<cell-{idx}>"
            prev_cell_id = cell_id
            cell_results.append({
                "name": job_cfg["name"],
                "threads": job_cfg["threads"],
                "rounds": job_cfg["rounds"],
                "steps": [step["name"] for step in job_cfg["steps"]],
                "time": job_cfg["time"],
                "dependency": cell_dep,
                "job_id": cell_res.get("job_id") if args.submit else None,
                "placeholder_id": cell_id,
                "sbatch_argv": cell_res["sbatch_argv"],
                "sbatch_exec_argv": cell_res["sbatch_exec_argv"],
                "sbatch_line": cell_res["sbatch_line"],
            })
    except SubmitError as exc:
        message = exc.message
        if submitted_jobs:
            ids = ", ".join(
                f"{item['role']} {item['name']}={item['job_id']}" for item in submitted_jobs)
            message = f"{message}\nAlready submitted jobs are still queued in Slurm: {ids}"
        if args.json:
            partial = {
                "kind": "before_after",
                "dry_run": not bool(args.submit),
                "submitted": bool(args.submit),
                "host": spec.host,
                "revisions": {"before": cfg["before"], "after": cfg["after"]},
                "rounds": cfg["rounds"],
                "rehearsal": preflight["rehearsal_result"],
                "rehearsal_jobs": rehearsal_results,
                "jobs": cell_results,
                "submitted_jobs": submitted_jobs,
                "error": exc.message,
            }
            if build_res is not None:
                partial["build"] = {
                    "name": cfg["build"]["name"],
                    "time": cfg["build"]["time"],
                    "dependency": build_dep,
                    "job_id": build_res.get("job_id") if args.submit else None,
                    "sbatch_argv": build_res["sbatch_argv"],
                    "sbatch_exec_argv": build_res["sbatch_exec_argv"],
                    "sbatch_line": build_res["sbatch_line"],
                }
            print(json.dumps(partial, indent=2), file=out, flush=True)
        raise SubmitError(message, exit_code=exc.exit_code, output=exc.output) from exc

    if args.json:
        summary = {
            "kind": "before_after",
            "dry_run": not bool(args.submit),
            "submitted": bool(args.submit),
            "host": spec.host,
            "job_class": build_res["job_class"],
            "revisions": {"before": cfg["before"], "after": cfg["after"]},
            "rounds": cfg["rounds"],
            "rehearsal": preflight["rehearsal_result"],
            "rehearsal_jobs": rehearsal_results,
            "build": {
                "name": cfg["build"]["name"],
                "time": cfg["build"]["time"],
                "dependency": build_dep,
                "job_id": build_res.get("job_id") if args.submit else None,
                "sbatch_argv": build_res["sbatch_argv"],
                "sbatch_exec_argv": build_res["sbatch_exec_argv"],
                "sbatch_line": build_res["sbatch_line"],
            },
            "jobs": cell_results,
        }
        print(json.dumps(summary, indent=2), file=out, flush=True)
        return 0

    header_lines = []
    header_lines.extend(preflight["saved_lines"])
    header_lines.extend((preflight["rehearsal_result"] or {}).get("lines") or [])
    if rehearsal_results:
        header_lines.append(
            f"[rehearsal] {len(rehearsal_results)} rehearsal job(s) "
            + ("submitted first" if args.submit else "will be submitted first (--rehearsal-job)")
        )
    for item in foreign_records:
        header_lines.append(f"[foreign] after {item['job']}: {item['reason']}")
    # Print target path/protocol/link preflight summary once using the existing formatter.
    pf_summary = format_dry_run_report(
        base_spec,
        preflight["entries"],
        preflight["verified"],
        preflight["link_result"],
        build_res["sbatch_exec_argv"],
        boundary_protocol=preflight["protocol_result"],
        include_dry_footer=False,
    ).splitlines()
    # Drop the single-job [would submit] line; we print each chain job clearly below.
    header_lines.extend(line for line in pf_summary if not line.startswith("[would submit] "))
    header_lines.append(
        f"[chain] before_after before={cfg['before'][:12]} after={cfg['after'][:12]} "
        f"rounds={cfg['rounds']} (ABBA) jobs={len(cell_results)}"
    )
    for item in rehearsal_results:
        header_lines.append(f"[chain] rehearsal {item['name']} ({item['time']}, --exclusive)")
        header_lines.append(f"[would submit] {item['sbatch_line']}")
        if args.submit:
            header_lines.append(f"[submitted] {item['job_id']}")
    build_dep_note = f", dep {build_dep}" if build_dep else ""
    header_lines.append(f"[chain] build {cfg['build']['name']} ({cfg['build']['time']}, --exclusive{build_dep_note})")
    header_lines.append(f"[would submit] {build_res['sbatch_line']}")
    if args.submit:
        header_lines.append(f"[submitted] {build_id}")
    total_cells = len(cell_results)
    for idx, item in enumerate(cell_results, 1):
        steps_text = ",".join(item["steps"])
        header_lines.append(
            f"[chain] cell {idx}/{total_cells} {item['name']} "
            f"({item['threads']}T, ABBA x{item['rounds']}, steps={steps_text}, "
            f"{item['time']}, --exclusive, dep {item['dependency']})"
        )
        header_lines.append(f"[would submit] {item['sbatch_line']}")
        if args.submit:
            header_lines.append(f"[submitted] {item['job_id']}")
    if not args.submit:
        header_lines.append("[dry run] nothing submitted — re-run with --submit to enqueue.")
    print("\n".join(header_lines), file=out, flush=True)
    return 0


def _stable_effective_command(command):
    """Drop the matched record's metadata from the exported rehearsal override.

    The pilot's own rehearsal refreshes the record's path, host and time, which must not
    change the identity a resume compares; the override reason and every other exported
    value stay in the hash.
    """
    prefix = rehearsal.OVERRIDE_ENV + "="
    record_fields = {"record_path", "record_host", "record_time"}

    def stable(token):
        if not token.startswith(prefix):
            return token
        info = rehearsal.decode_override(token[len(prefix):])
        if not isinstance(info, dict):
            return token
        canonical = {key: value for key, value in info.items() if key not in record_fields}
        return prefix + rehearsal.encode_override(canonical)

    out = []
    for token in command:
        if token.startswith("--export="):
            out.append(",".join(stable(part) for part in token.split(",")))
        else:
            out.append(stable(token))
    return out


def _pilot_command(raw):
    command = iter(raw)
    kept = []
    for token in command:
        if token == "--pilot-job-id":
            next(command)
        elif not token.startswith("--pilot-job-id=") and token not in {"--submit", "--dry-run"}:
            kept.append(token)
    return shlex.join(["campaign-submit", *kept, "--run-pilot", "--submit"])


def run_chain(args, spec, raw, ssh_runner, sbatch_runner, out):
    chain_path = Path(args.chain)
    try:
        raw_data = yaml.safe_load(chain_path.read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise SubmitError(f"invalid chain file {chain_path}: {exc}", exit_code=2) from exc
    if isinstance(raw_data, dict) and raw_data.get("kind") is not None:
        chain_kind = raw_data.get("kind")
        if chain_kind == "before_after":
            return run_before_after_chain(args, spec, raw_data, ssh_runner, sbatch_runner, out)
        if chain_kind != "cells":
            raise SubmitError(
                f"invalid chain file {chain_path}: unknown kind {chain_kind!r} "
                "(expected 'cells' or 'before_after')",
                exit_code=2,
            )
    if (spec.host or spec.script or spec.wrap or spec.sbatch_args or
            spec.threads or spec.cells or spec.error or spec.export or args.json or
            any(key.startswith("SBATCH_") for key in os.environ)):
        raise SubmitError("managed chains require --local and manage payload, dependencies, "
                          "cell selectors, stderr and Slurm options themselves", exit_code=2)
    _validate_chain_foreign_dependency(spec)
    foreign_pending = bool(spec.dependency)
    base, fixed, pilot, cells = _load(Path(args.chain))
    identity_args = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    identity_args.add_argument("--vendor")
    vendor = identity_args.parse_known_args(base)[0].vendor
    python = shutil.which(spec.python)
    if not python:
        raise SubmitError(f"chain Python not found: {spec.python}", exit_code=2)
    python = str(Path(python).absolute())
    # Keep receipts under a single campaign-local, shared filesystem location.
    state = Path.cwd() / "target" / "campaign-submit"
    # Slurm exports ALL by default; hash only measurement-relevant inherited variables
    # (not terminal/session vars like TERM, EDITOR, SSH_*) and never persist raw values.
    inherited = _measurement_env(os.environ)
    identity = hashlib.sha256(json.dumps([asdict(spec), base, fixed, python, inherited],
                                         sort_keys=True).encode()).hexdigest()
    previous = args.pilot_job_id

    def refuse_pilot():
        raise SubmitError("chain requires a completed matching pilot with a valid row. Run:\n"
                          + _pilot_command(raw), exit_code=2)

    proof = None
    if not args.run_pilot:
        proof = (_read(state / f"pilot-{previous}.json") if previous and
                 re.fullmatch(r"[1-9][0-9]*", previous) else None)
        if not isinstance(proof, dict) or proof.get("call") != identity or proof.get("job") != previous:
            refuse_pilot()

    if args.submit:
        state.mkdir(parents=True, exist_ok=True)
        attempt = Path(tempfile.mkdtemp(prefix="chain-", dir=state))
    else:
        attempt = state / "dry-run"
    rehearsal_job_id = None
    if args.rehearsal_job and args.run_pilot:
        rehearsal_wrap = "exec " + shlex.join(
            [python, "-m", "campaign_toolkit.record_run", *base, "--rehearse-only"])
        pilot_selector = json.dumps([{**fixed, **pilot}], sort_keys=True)
        rehearsal_job = replace(
            spec, parsable=True,
            dependency=spec.dependency if foreign_pending else None,
            error=str(attempt / "rehearsal.err"),
            after_foreign=tuple(spec.after_foreign) if foreign_pending else (),
            foreign_reason=spec.foreign_reason if foreign_pending else None,
            profile=base[0], suites=(base[1],), vendor=vendor or spec.vendor,
            threads=(int(pilot["threads"]),), cells=(pilot_selector,),
            wrap=rehearsal_wrap, time="00:15:00",
            job_name=(f"{spec.job_name}-rehearsal" if spec.job_name else "rehearsal"),
            rehearsal_job=False, rehearsal_override=None)
        result = run_submit(rehearsal_job, submit=args.submit, wait=False,
                            ssh_runner=ssh_runner, sbatch_runner=sbatch_runner,
                            require_rehearsal=False, check_rehearsal_head=True,
                            known_chain_ids=())
        print(result["text"], file=out, flush=True)
        if not args.submit:
            return 0
        rehearsal_job_id = result.get("job_id") or ""
        if not re.fullmatch(r"[1-9][0-9]*", rehearsal_job_id):
            raise SubmitError(f"rehearsal job submission returned no job id: {rehearsal_job_id!r}")
        foreign_pending = False

    streak = 0
    last = None
    selected = [pilot] if args.run_pilot else cells
    for n, cell in enumerate(selected, 1):
        receipt = attempt / f"cell-{n}.json"
        errors = attempt / f"cell-{n}.err"
        selector = json.dumps([{**fixed, **cell}], sort_keys=True)
        argv = [*base, f"--cell={selector}"]
        if args.run_pilot:
            dependency_parts = []
            if rehearsal_job_id:
                dependency_parts.append(f"afterok:{rehearsal_job_id}")
            if foreign_pending and spec.dependency:
                dependency_parts.append(spec.dependency)
            dependency = ",".join(dependency_parts) or None
        else:
            dependency_parts = [f"{'afterok' if n == 1 else 'afterany'}:{previous}"]
            if foreign_pending and spec.dependency:
                dependency_parts.append(spec.dependency)
            dependency = ",".join(dependency_parts)
        job_after_foreign = tuple(spec.after_foreign) if foreign_pending else ()
        job_foreign_reason = spec.foreign_reason if foreign_pending else None
        job = replace(spec, parsable=True, dependency=dependency, error=str(errors),
                      after_foreign=job_after_foreign, foreign_reason=job_foreign_reason,
                      rehearsal_job=False,
                      profile=base[0], suites=(base[1],),
                      vendor=vendor or spec.vendor, threads=(int(cell["threads"]),), cells=(selector,),
                      wrap="exec " + shlex.join([python, "-m", "campaign_toolkit.submit_chain",
                                                 str(receipt), *argv]))
        foreign_pending = False
        effective = None

        def checked_submit(command):
            nonlocal effective
            dynamic = {f"--wrap={job.wrap}", f"--dependency={dependency}", f"--error={errors}"}
            filtered = []
            for value in _stable_effective_command(command):
                if value in dynamic:
                    continue
                text = str(value)
                if text.startswith("--begin=") or text.startswith("CAMPAIGN_AFTER_FOREIGN="):
                    continue
                if text.startswith("--export="):
                    parts = [p for p in text[len("--export="):].split(",")
                             if not p.startswith("CAMPAIGN_AFTER_FOREIGN=")]
                    text = "--export=" + ",".join(parts)
                filtered.append(text)
            effective = hashlib.sha256(json.dumps(filtered).encode()).hexdigest()
            if proof is not None and proof.get("effective") != effective:
                refuse_pilot()
            return sbatch_runner(command)

        chain_ids = tuple(str(item) for item in (previous, rehearsal_job_id) if item)
        result = run_submit(job, submit=args.submit, wait=True,
                            ssh_runner=ssh_runner, sbatch_runner=checked_submit,
                            require_rehearsal=not bool(rehearsal_job_id),
                            known_chain_ids=chain_ids)
        print(result["text"], file=out, flush=True)
        if not args.submit:
            # The rest of the commands depend on job IDs not yet allocated.
            return 0
        previous = result["job_id"]
        observed = _read(receipt)
        has_receipt = isinstance(observed, dict) and observed.get("job") == previous
        if not has_receipt:
            observed = {}
        row = observed.get("row") is True
        if args.run_pilot:
            if not row or result["returncode"]:
                raise SubmitError(f"pilot {previous} did not end with a valid row; see {errors}")
            _write(state / f"pilot-{previous}.json", {"call": identity, "job": previous, "effective": effective})
            print(f"[pilot] use --pilot-job-id {previous}", file=out)
            return 0
        line = None
        if has_receipt and not row and observed.get("measured") is not True and errors.is_file():
            line = next((s.strip() for s in reversed(errors.read_text(errors="replace").splitlines())
                         if s.strip()), None)
        streak = (streak + 1 if line == last else 1) if line else 0
        last = line
        if streak == 3 and n < len(selected):
            raise SubmitError(f"held {len(selected) - n} remaining cell(s): three consecutive "
                              f"jobs ended without a row: {line}")
    return 0


def _safe_file_token(text):
    return re.sub(r"[^A-Za-z0-9_.+-]", "_", str(text))


def _apply_env(base_env, overrides, values, allowed, label):
    out = dict(base_env)
    for k, v in (overrides or {}).items():
        if v is None:
            out.pop(k, None)
        else:
            out[k] = _format_text(str(v), values, allowed, f"{label}.{k}")
    return out


def _paired_job_id(role):
    job_id = (os.environ.get("SLURM_JOB_ID") or "").strip()
    if not re.fullmatch(r"[1-9][0-9]*", job_id):
        print(f"ERROR: paired {role} job requires a numeric SLURM_JOB_ID, got {job_id!r}",
              file=sys.stderr, flush=True)
        return None
    return job_id


def _paired_receipt_path(payload, name, job_id):
    receipt_dir = Path(payload.get("receipt_dir") or "target/campaign-submit")
    if not receipt_dir.is_absolute():
        receipt_dir = Path.cwd() / receipt_dir
    return (receipt_dir / f"paired-{_safe_file_token(name)}-{_safe_file_token(job_id)}.json").resolve()


def _run_paired_build(payload_b64):
    payload = _decode_payload(payload_b64)
    role = str(payload.get("role") or "build")
    name = str(payload.get("name") or role)
    before = str(payload["before"])
    after = str(payload["after"])
    command = list(payload["command"])
    job_id = _paired_job_id(role)
    if job_id is None:
        return 1
    receipt_path = _paired_receipt_path(payload, name, job_id)
    try:
        _, logs_dir, results_dir = _ensure_job_output_dirs(
            receipt_path.parent, jobs=payload.get("output_jobs") or ())
    except outputs.OutputDirError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1
    child_env = dict(os.environ)
    for k, v in (payload.get("env") or {}).items():
        if v is None:
            child_env.pop(k, None)
        else:
            child_env[k] = str(v)
    child_env["CAMPAIGN_PAIRED_ROLE"] = role
    child_env["CAMPAIGN_PAIRED_BEFORE"] = before
    child_env["CAMPAIGN_PAIRED_AFTER"] = after
    child_env["CAMPAIGN_LOGS_DIR"] = str(logs_dir)
    child_env["CAMPAIGN_RESULTS_DIR"] = str(results_dir)

    root = payload.get("campaign_root") or os.getcwd()
    profile = payload.get("profile")
    suites = list(payload.get("suites") or [])
    arms = list(payload.get("arms") or [])
    arms_by_suite = payload.get("arms_by_suite")
    if not isinstance(arms_by_suite, dict):
        arms_by_suite = {suite: (arms or [None]) for suite in suites}
    threads = [int(t) for t in (payload.get("threads") or [])]
    descriptor = payload.get("descriptor")
    upstream_dir = payload.get("upstream_dir")
    toolkit_root = payload.get("toolkit_root")
    before_snapshot = None
    if role == "rehearsal" and profile and suites:
        from . import rehearsal as rehearsal_mod
        before_snapshot = rehearsal_mod.paired_snapshot(
            root, suites, descriptor_path=descriptor, upstream_dir=upstream_dir,
            toolkit_root=toolkit_root)
    revisions = {"before": before, "after": after}
    if before_snapshot:
        upstream = before_snapshot[suites[0]].get("upstream")
        if upstream:
            revisions["upstream"] = upstream

    started_utc = _now_iso()
    started = time.monotonic()
    receipt = {
        "schema_version": 1,
        "role": role,
        "name": name,
        "job_id": job_id,
        "before": before,
        "after": after,
        "revisions": revisions,
        "command": command,
        "status": "running",
        "started_utc": started_utc,
    }
    _write(receipt_path, receipt)
    try:
        proc = subprocess.run(command, env=child_env)
        returncode = proc.returncode
        error_msg = None
    except OSError as exc:
        returncode = 126 if isinstance(exc, PermissionError) else 127
        error_msg = str(exc)
        print(f"ERROR: failed to execute {command[0]!r}: {exc}", file=sys.stderr, flush=True)
    finished_utc = _now_iso()
    if returncode == 0 and role == "rehearsal":
        if not profile or not suites:
            returncode, error_msg = 1, "paired rehearsal record needs profile and suites in payload"
            print(f"ERROR: {error_msg}", file=sys.stderr, flush=True)
        else:
            try:
                from . import rehearsal as rehearsal_mod
                host = rehearsal_mod.local_host(profile)
                after_snapshot = rehearsal_mod.paired_snapshot(
                    root, suites, descriptor_path=descriptor, upstream_dir=upstream_dir,
                    toolkit_root=toolkit_root)
                changes = rehearsal_mod.snapshot_changes(before_snapshot or {}, after_snapshot)
                if changes:
                    raise ValueError("campaign files changed during the rehearsal: "
                                     + "; ".join(changes))
                evidence = {
                    "kind": "paired_rehearsal_job",
                    "job_id": str(job_id),
                    "name": name,
                    "command": command,
                    "receipt": str(receipt_path),
                    "started_utc": started_utc,
                    "finished_utc": finished_utc,
                    "returncode": 0,
                }
                written = []
                for suite_id in suites:
                    snap = before_snapshot[suite_id]
                    suite_arms = arms_by_suite.get(suite_id)
                    if not isinstance(suite_arms, list) or not suite_arms:
                        suite_arms = [None]
                    for arm in suite_arms:
                        written.append(str(rehearsal_mod.record_paired(
                            root, profile=profile, suite_id=suite_id, arm=arm,
                            threads=threads, before=before, after=after,
                            upstream=snap.get("upstream"),
                            toolkit_commit=snap.get("toolkit_commit"), host=host,
                            recorded_at=finished_utc, evidence=evidence,
                            descriptor_path=descriptor,
                            suite_sha256=snap.get("suite_sha256"),
                            descriptor_sha256=snap.get("descriptor_sha256"),
                            scripts_sha256=snap.get("scripts_sha256"))))
                receipt["rehearsal_records"] = written
            except Exception as exc:
                returncode = 1
                error_msg = f"cannot write paired rehearsal record: {exc}"
                print(f"ERROR: {error_msg}", file=sys.stderr, flush=True)
    elapsed_s = round(time.monotonic() - started, 3)
    receipt.update({
        "status": "ok" if returncode == 0 else "failed",
        "returncode": returncode,
        "finished_utc": finished_utc,
        "elapsed_s": elapsed_s,
    })
    if error_msg is not None:
        receipt["error"] = error_msg
    _write(receipt_path, receipt)
    return returncode


def _run_paired_job(payload_b64):
    payload = _decode_payload(payload_b64)
    name = str(payload["name"])
    threads = int(payload["threads"])
    before = str(payload["before"])
    after = str(payload["after"])
    rounds = int(payload["rounds"])
    steps = list(payload["steps"])
    job_id = _paired_job_id("cell")
    if job_id is None:
        return 1
    receipt_path = _paired_receipt_path(payload, name, job_id)
    try:
        _, logs_dir, results_dir = _ensure_job_output_dirs(
            receipt_path.parent, jobs=[{"name": name, "steps": [str(step["name"]) for step in steps]}])
    except outputs.OutputDirError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1
    cell_dir = results_dir / name
    started_utc = _now_iso()
    started = time.monotonic()
    receipt = {
        "schema_version": 1,
        "role": "cell",
        "name": name,
        "threads": threads,
        "job_id": job_id,
        "before": before,
        "after": after,
        "rounds": rounds,
        "status": "running",
        "started_utc": started_utc,
        "passes": [],
    }
    _write(receipt_path, receipt)

    base_vars = {
        "before": before,
        "after": after,
        "threads": threads,
        "job": name,
        "python": payload.get("python") or sys.executable,
        "profile": payload.get("profile"),
        "suite": payload.get("suite"),
        "vendor": payload.get("vendor"),
    }

    for step in steps:
        step_name = str(step["name"])
        step_rounds = int(step.get("rounds", rounds))
        sequence = abba_sequence(step_rounds)
        total_passes = len(sequence)
        for seq_index, (side, round_no) in enumerate(sequence, 1):
            rev = before if side == "before" else after
            pass_vars = {
                **base_vars,
                "side": side,
                "rev": rev,
                "round": round_no,
                "rounds": step_rounds,
                "seq": seq_index,
                "step": step_name,
            }
            argv = [
                _format_text(tok, pass_vars, _STEP_PLACEHOLDERS, f"step {step_name}.command")
                for tok in step["command"]
            ]
            child_env = _apply_env(os.environ, payload.get("env"), pass_vars, _STEP_PLACEHOLDERS, "job.env")
            child_env = _apply_env(child_env, step.get("env"), pass_vars, _STEP_PLACEHOLDERS, f"step {step_name}.env")
            child_env.update({
                "CAMPAIGN_PAIRED_ROLE": "cell",
                "CAMPAIGN_PAIRED_JOB": name,
                "CAMPAIGN_PAIRED_STEP": step_name,
                "CAMPAIGN_PAIRED_THREADS": str(threads),
                "CAMPAIGN_PAIRED_BEFORE": before,
                "CAMPAIGN_PAIRED_AFTER": after,
                "CAMPAIGN_PAIRED_SIDE": side,
                "CAMPAIGN_PAIRED_REV": rev,
                "CAMPAIGN_PAIRED_ROUND": str(round_no),
                "CAMPAIGN_PAIRED_ROUNDS": str(step_rounds),
                "CAMPAIGN_PAIRED_SEQ": str(seq_index),
                "CAMPAIGN_LOGS_DIR": str(logs_dir),
                "CAMPAIGN_RESULTS_DIR": str(results_dir),
                "CAMPAIGN_CELL_DIR": str(cell_dir),
                "CAMPAIGN_STEP_DIR": str(cell_dir / step_name),
            })
            print(
                f"[paired] job={name} step={step_name} threads={threads}T "
                f"seq={seq_index}/{total_passes} side={side} round={round_no}/{step_rounds} "
                f"rev={rev[:12]}",
                flush=True,
            )
            pass_started_utc = _now_iso()
            pass_started = time.monotonic()
            try:
                proc = subprocess.run(argv, env=child_env)
                returncode = proc.returncode
                error_msg = None
            except OSError as exc:
                returncode = 126 if isinstance(exc, PermissionError) else 127
                error_msg = str(exc)
                print(f"ERROR: failed to execute {argv[0]!r}: {exc}", file=sys.stderr, flush=True)
            pass_elapsed = round(time.monotonic() - pass_started, 3)
            pass_record = {
                "step": step_name,
                "seq": seq_index,
                "side": side,
                "round": round_no,
                "rev": rev,
                "command": argv,
                "returncode": returncode,
                "started_utc": pass_started_utc,
                "finished_utc": _now_iso(),
                "elapsed_s": pass_elapsed,
            }
            if error_msg is not None:
                pass_record["error"] = error_msg
            receipt["passes"].append(pass_record)
            if returncode != 0:
                receipt.update({
                    "status": "failed",
                    "returncode": returncode,
                    "finished_utc": _now_iso(),
                    "elapsed_s": round(time.monotonic() - started, 3),
                })
                if error_msg is not None:
                    receipt["error"] = error_msg
                _write(receipt_path, receipt)
                return returncode
            _write(receipt_path, receipt)

    receipt.update({
        "status": "ok",
        "returncode": 0,
        "finished_utc": _now_iso(),
        "elapsed_s": round(time.monotonic() - started, 3),
    })
    _write(receipt_path, receipt)
    return 0


def _worker(receipt, argv):
    from . import record_run

    path = Path(receipt)
    outcome = {"job": os.environ["SLURM_JOB_ID"], "row": False}
    _write(path, outcome)

    def on_row():
        outcome["row"] = True
        _write(path, outcome)

    def on_post_measure_discard():
        outcome["measured"] = True
        _write(path, outcome)

    return record_run.main(argv, on_row=on_row, on_post_measure_discard=on_post_measure_discard)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] in ("--run-paired-build", "--run-paired-job"):
        try:
            runner = _run_paired_build if sys.argv[1] == "--run-paired-build" else _run_paired_job
            sys.exit(runner(sys.argv[2]))
        except (SubmitError, outputs.OutputDirError) as exc:
            print(f"ERROR: {exc.message if isinstance(exc, SubmitError) else exc}", file=sys.stderr)
            sys.exit(exc.exit_code if isinstance(exc, SubmitError) else 1)
    sys.exit(_worker(sys.argv[1], sys.argv[2:]))
