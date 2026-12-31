"""Serial Slurm chains: the submitter never enqueues a cell it might need to hold."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import sys
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

import yaml

from . import rehearsal
from .submit import SubmitError, run_submit, validate_dependencies

_AXES = {"shape", "dtype", "threads"}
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
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data))
    temporary.replace(path)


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
    if (spec.host or spec.script or spec.wrap or spec.sbatch_args or
            spec.threads or spec.cells or spec.error or spec.export or args.json or
            any(key.startswith("SBATCH_") for key in os.environ)):
        raise SubmitError("managed chains require --local and manage payload, dependencies, "
                          "cell selectors, stderr and Slurm options themselves", exit_code=2)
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
        validate_dependencies(spec, ())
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
    sys.exit(_worker(sys.argv[1], sys.argv[2:]))
