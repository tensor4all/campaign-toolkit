#!/usr/bin/env python3
"""Slurm measurement job submission runner — dry-run by default, explicit ``--submit``.

    python3 scripts/submit.py --campaign my-campaign --class A --dry-run
    campaign-submit --campaign my-campaign --class A --binary bin/benchbin --profile evo2-zen5-16c
    campaign-submit --campaign my-campaign --class A --binary bin/benchbin --profile evo2-zen5-16c --submit

Every plain invocation (and explicit ``--dry-run``) runs the full preflight on
the target execution host and submits nothing:

1. Resolves every path the job uses **in the target execution host's environment**
   (never on the submit host): the Python interpreter, MKL (``MKLROOT`` /
   ``MKL_THREADING_LIB``), the benchmark binary, every ``LD_LIBRARY_PATH`` entry
   (``library``), the hardware profile, optional ``record`` directory under
   ``~/work/<campaign>/``, working directory, batch script, and
   ``link-preflight.yaml``.
2. Verifies each unique resolved path once on the target host via ``ssh`` with
   ``-o BatchMode=yes`` over the configured SSH route (e.g. ``evo2`` or
   ``evo2_vpn`` with an optional identity key). A missing path fails at once
   (non-zero, no partial OK).
3. Reads the target checkout's ``benchmarks/scripts/pinned.sh`` on the target
   host over the same ``BatchMode=yes`` route, parses its
   ``# boundary-protocol: b<N>`` header, and compares it with the toolkit's own
   ``benchmarks/scripts/pinned.sh`` header (e.g. ``b1``). A missing file,
   missing header, or older protocol fails closed with ``record_run``'s message
   before link preflight or ``sbatch`` assembly.
4. Lists the saved runs under the effective campaign's configured results
   directory (``data_dir``, or the effective working directory when no
   descriptor is present) that are ``measured-not-accepted`` for the same suite,
   arm, profile and thread rows (``--suite``, ``--arm``/``--vendor``,
   ``--profile``, ``--threads``; an axis that is not given matches every run),
   and refuses unless ``--remeasure "<reason>"`` is given: their numbers are on
   disk, and ``campaign_toolkit.accept_run`` accepts them without a measurement.
   The same scan refuses, under the same override, a cell that already has a
   measured row in any saved run (accepted or not) for the same suite, cell,
   host (hardware profile), library revision and arm. The cells are ``--cell``
   selectors and ``--threads``; the revision is ``--rev``, else the HEAD of the
   library checkout on the target. An axis that is not known matches every row.
   The rows it skips are listed on stdout.
5. Runs ``campaign_toolkit.link_preflight`` on the target host under the
   resolved environment and prints its output and verdict.
6. Prints the exact ``sbatch`` line(s) that would be submitted (always carrying
   ``--time=``; time limits up to the routing cutoff (``SHORT_JOB_MAX_SECONDS``,
   60 minutes) carry no ``--partition`` for the default ``perf`` partition,
   longer limits include ``--partition=<name>``) and exits 0 without submitting.

Submission requires explicit ``--submit`` and runs the exact same dry-run
preflight first; ``sbatch`` is only invoked after every check passes.
"""
from __future__ import annotations

import argparse
import base64
import dataclasses
import datetime
import inspect
import json
import os
import pathlib
import posixpath
import re
import shlex
import subprocess
import sys
from typing import Any, Callable, Sequence

import yaml

from . import cells as cell_selector
from . import hosts
from . import rehearsal

SHORT_JOB_MAX_SECONDS = 60 * 60  # <= routing cutoff omits --partition (default perf)
DEFAULT_TIME = "00:30:00"
DEFAULT_LONG_PARTITION = "bench"
DEFAULT_MKL_GLOB = "/opt/intel/oneapi/mkl/*"
DEFAULT_LINK_PREFLIGHT_RELPATH = "benchmarks/link-preflight.yaml"
DEFAULT_PINNED_SCRIPT_RELPATH = "benchmarks/scripts/pinned.sh"
DEFAULT_CLASS_BASES = {"A": 10000, "B": 20000, "C": 30000}
DEFAULT_C_BEGIN = "22:00"
DEFAULT_C_END = "08:00"
CLASS_MEANINGS = {
    "A": "blocks a merge or a release",
    "B": "decides what is built next",
    "C": "everything else",
}

_TIME_RE = re.compile(
    r"^(?:(?P<days>\d+)-)?(?P<a>\d+)(?::(?P<b>\d{1,2}))?(?::(?P<c>\d{1,2}))?$"
)
_MISSING_LINK_RE = re.compile(r"^\s*missing:\s*(.+)$", re.M)
_FAIL_ARM_RE = re.compile(r"^\s*FAIL\s+(\S+)", re.M)
_BASH_VAR_RE = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")
_BOUNDARY_PROTOCOL_RE = re.compile(r"^# boundary-protocol: (b(0|[1-9][0-9]*))$")

_ROLE_DISPLAY = {
    "ld_library_path": "library",
    "record_dir": "record",
    "toolkit_root": "toolkit",
    "link_preflight_config": "preflight",
}


def class_table() -> str:
    """The class table printed when a submission names no class."""
    lines = [
        "Class  Meaning                         Added to sbatch",
        "A      blocks a merge or a release    --nice=<10000 + 100 * minutes of the time limit>",
        "B      decides what is built next     --nice=<20000 + 100 * minutes>",
        "C      everything else                --nice=<30000 + 100 * minutes> --begin=22:00 "
        "(no --begin between 22:00 and 08:00)",
    ]
    return "\n".join(lines)


def parse_job_class(value: str | None) -> str:
    """Return the validated class letter, or refuse with the class table."""
    text = str(value or "").strip().upper()
    if text not in CLASS_MEANINGS:
        raise SubmitError(
            "--class A|B|C is required\n" + class_table(),
            exit_code=2,
        )
    return text


def _parse_clock(value: Any, name: str) -> tuple[int, int]:
    m = re.fullmatch(r"([01][0-9]|2[0-3]):([0-5][0-9])", str(value or "").strip())
    if not m:
        raise SubmitError(f"profile slurm.{name} must be HH:MM, got {value!r}", exit_code=2)
    return int(m.group(1)), int(m.group(2))


def slurm_settings(profile_data: dict[str, Any] | None = None) -> dict[str, Any]:
    """Class bases and C begin/end window from the hardware profile (with defaults)."""
    bases = dict(DEFAULT_CLASS_BASES)
    c_begin = DEFAULT_C_BEGIN
    c_end = DEFAULT_C_END
    block = (profile_data or {}).get("slurm") if isinstance(profile_data, dict) else None
    if isinstance(block, dict):
        raw_bases = block.get("class_bases")
        if raw_bases is not None:
            if not isinstance(raw_bases, dict):
                raise SubmitError("profile slurm.class_bases must be a mapping", exit_code=2)
            for key, value in raw_bases.items():
                if str(key) not in bases:
                    raise SubmitError(f"profile slurm.class_bases names unknown class {key!r}", exit_code=2)
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise SubmitError(f"profile slurm.class_bases.{key} must be a non-negative integer",
                                      exit_code=2)
                bases[str(key)] = value
        if block.get("c_begin") is not None:
            c_begin = str(block["c_begin"]).strip()
        if block.get("c_end") is not None:
            c_end = str(block["c_end"]).strip()
    begin_h, begin_m = _parse_clock(c_begin, "c_begin")
    end_h, end_m = _parse_clock(c_end, "c_end")
    return {
        "class_bases": bases,
        "c_begin": f"{begin_h:02d}:{begin_m:02d}",
        "c_end": f"{end_h:02d}:{end_m:02d}",
        "c_begin_minutes": begin_h * 60 + begin_m,
        "c_end_minutes": end_h * 60 + end_m,
    }


def _local_now() -> datetime.datetime:
    return datetime.datetime.now()


def class_nice(job_class: str, time_spec: str, settings: dict[str, Any] | None = None) -> int:
    """Slurm nice value: class base + 100 * minutes of the time limit (rounded up)."""
    settings = settings or slurm_settings()
    minutes = (parse_slurm_time(time_spec) + 59) // 60
    return int(settings["class_bases"][job_class]) + 100 * minutes


def class_begin(job_class: str, settings: dict[str, Any] | None = None,
                now: datetime.datetime | None = None) -> str | None:
    """--begin for class C outside its quiet window, else None."""
    if job_class != "C":
        return None
    settings = settings or slurm_settings()
    current = now or _local_now()
    minutes = current.hour * 60 + current.minute
    start, end = settings["c_begin_minutes"], settings["c_end_minutes"]
    if start <= end:
        in_window = start <= minutes < end
    else:
        in_window = minutes >= start or minutes < end
    return None if in_window else settings["c_begin"]


def class_job_name(job_class: str, base: str | None) -> str:
    """Prefix the class at the start of the job name, without doubling an existing prefix."""
    text = (base or "job").strip() or "job"
    prefix = f"{job_class}-"
    return text if text.startswith(prefix) else f"{prefix}{text}"


def _profile_read_mapping(path):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
    except OSError as exc:
        return None, f"failed to read profile {path!r}: {exc}"
    if str(path).endswith(".toml"):
        try:
            import tomllib
            data = tomllib.loads(text)
        except Exception as exc:
            return None, f"failed to parse TOML profile {path!r}: {exc}"
    else:
        try:
            import yaml
        except Exception as exc:
            return None, f"PyYAML is unavailable while reading profile {path!r}: {exc}"
        try:
            data = yaml.safe_load(text)
        except Exception as exc:
            return None, f"failed to parse YAML profile {path!r}: {exc}"
    if not isinstance(data, dict):
        return None, f"invalid profile {path!r}: expected a mapping"
    return data, None


def resolve_profile_data(profile_arg, workdir, profile_path=None, toolkit_root=None,
                         extra_profile_dirs=None):
    """Resolve one hardware profile (name or path) and apply campaign overrides.

    Shared by target-host path resolution (submit and chains) and reclass.
    Returns (profile_mapping_or_None, error_message_or_None); unreadable or
    malformed profile/override files are errors, never silently defaulted.
    """
    if not profile_arg:
        return None, None
    arg = str(profile_arg).strip()
    if not arg:
        return None, None
    base = str(workdir) if workdir else os.getcwd()
    path_form = ("/" in arg or arg.startswith(("~", "$"))
                 or arg.endswith((".yaml", ".yml", ".toml")))
    campaign_profiles = os.path.normpath(os.path.join(base, "benchmarks", "profiles.yaml"))
    campaign_data = None
    overrides = None
    if os.path.isfile(campaign_profiles):
        campaign_data, err = _profile_read_mapping(campaign_profiles)
        if err:
            return None, err
        raw_overrides = campaign_data.get("overrides")
        if raw_overrides is not None:
            if not isinstance(raw_overrides, dict):
                return None, f"invalid {campaign_profiles}: 'overrides' must be a mapping"
            overrides = raw_overrides
    data = None
    if path_form:
        path = profile_path
        if not path:
            path = os.path.expandvars(os.path.expanduser(arg))
            if not os.path.isabs(path):
                path = os.path.join(base, path)
            path = os.path.normpath(path)
        if not os.path.isfile(path):
            return None, f"profile file not found: {path}"
        data, err = _profile_read_mapping(path)
        if err:
            return None, err
    else:
        if isinstance(campaign_data, dict):
            entries = campaign_data.get("profiles")
            if isinstance(entries, list):
                for entry in entries:
                    if isinstance(entry, dict) and entry.get("name") == arg:
                        data = dict(entry)
                        break
        if data is None:
            dirs = []
            if toolkit_root:
                dirs.append(os.path.join(str(toolkit_root), "campaign_toolkit", "profiles"))
            for directory in extra_profile_dirs or []:
                if directory:
                    dirs.append(str(directory))
            dirs.append(os.path.join(base, "benchmarks", "profiles"))
            found = None
            for directory in dirs:
                candidate = os.path.join(directory, arg + ".yaml")
                if os.path.isfile(candidate):
                    found = candidate
                    break
            if found is None:
                return None, None
            data, err = _profile_read_mapping(found)
            if err:
                return None, err
    if isinstance(overrides, dict):
        name = arg
        if path_form and isinstance(data, dict) and isinstance(data.get("name"), str):
            name = data["name"]
        override = overrides.get(name)
        if override is not None:
            if not isinstance(override, dict):
                return None, (f"invalid override for profile {name!r} in "
                              f"{campaign_profiles}: expected a mapping")
            data = {**data, **override}
    return data, None


class SubmitError(RuntimeError):
    """Raised when dry-run resolution, verification, link preflight, or submission fails."""

    def __init__(self, message: str, *, exit_code: int = 1, output: str = ""):
        super().__init__(message)
        self.message = message
        self.exit_code = exit_code
        self.output = output  # lines for stdout


@dataclasses.dataclass(frozen=True)
class CommandResult:
    """Minimal subprocess result interface used by injectable ssh/sbatch runners."""

    returncode: int
    stdout: str = ""
    stderr: str = ""


Runner = Callable[[list[str]], CommandResult]


@dataclasses.dataclass(frozen=True)
class ResolvedPath:
    """One path resolved in the target execution host's environment."""

    role: str
    path: str
    source: str
    raw: str | None = None


@dataclasses.dataclass
class JobSpec:
    """Configuration for one Slurm measurement job submission."""

    campaign: str | None = None
    host: str | None = None
    host_name: str | None = None
    ssh_bin: str = "ssh"
    ssh_identity: str | None = None
    ssh_options: tuple[str, ...] = ()
    workdir: str | None = None
    toolkit_root: str | None = None
    python: str = "python3"
    mkl_root: str | None = None
    mkl_glob: str = DEFAULT_MKL_GLOB
    check_mkl: bool = True
    binary: str | None = None
    ld_library_path: tuple[str, ...] = ()
    inherit_ld_library_path: bool = False
    profile: str | None = None
    record_dir: str | None = None
    link_preflight_config: str | None = None
    arms: tuple[str, ...] = ()
    vendor: str | None = None
    external_provider_json: str | None = None
    require_link_preflight: bool = False
    time: str = DEFAULT_TIME
    partition: str | None = None
    job_name: str | None = None
    dependency: str | None = None
    nodes: int | None = None
    ntasks: int | None = None
    cpus_per_task: int | None = None
    gres: str | None = None
    mem: str | None = None
    exclusive: bool = False
    output: str | None = None
    error: str | None = None
    parsable: bool = False
    export: str | None = None
    env: tuple[tuple[str, str], ...] = ()
    sbatch_bin: str = "sbatch"
    sbatch_args: tuple[str, ...] = ()
    script: str | None = None
    script_args: tuple[str, ...] = ()
    wrap: str | None = None
    suites: tuple[str, ...] = ()
    threads: tuple[int, ...] = ()
    remeasure: str | None = None
    cells: tuple[str, ...] = ()
    rev: str | None = None
    revisions: tuple[tuple[str, str], ...] = ()
    rehearsal_record: str | None = None
    rehearsal_override: str | None = None
    rehearsal_job: bool = False
    job_class: str | None = None
    after_foreign: tuple[str, ...] = ()
    foreign_reason: str | None = None


# Executed on the TARGET host: the `STATE` files of runs that were measured and not accepted, and
# the measured rows of every saved run. It does not need this package there; PyYAML (which recorded
# the runs) is needed only when a `run.yaml` exists. A file it cannot read fails the scan: a row
# that cannot be checked must not be timed again by accident.
_REMOTE_SAVED_RUNS_SCRIPT = r"""
# ctk-saved-runs
import csv, json, os, subprocess, sys
states, runs, seen = [], [], set()
for top, dirs, files in os.walk(sys.argv[1], followlinks=True):
    real = os.path.realpath(top)
    if real in seen:
        dirs[:] = []
        continue
    seen.add(real)
    dirs[:] = sorted(d for d in dirs if d not in (".git", "target", "extern", "node_modules"))
    if "STATE" in files:
        with open(os.path.join(top, "STATE")) as handle:
            if handle.readline().strip() == "STATE: measured-not-accepted":
                states.append(dict(json.load(handle), run_dir=top))
    if "run.yaml" not in files:
        continue
    import yaml
    with open(os.path.join(top, "run.yaml")) as handle:
        manifest = yaml.load(handle, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    if manifest.get("diagnostic_only"):
        continue
    rows = set()
    for name in manifest.get("result_files") or ():
        path = os.path.join(top, name)
        if not os.path.isfile(path):
            continue
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("status", "ok") == "ok":
                    rows.add(tuple(str(row.get(k) or "") for k in
                                   ("regime", "family", "dtype", "order", "m", "n", "k", "threads")))
    runs.append({"run_dir": top, "suite_id": manifest.get("suite_id"),
                 "arm": (manifest.get("vendor") or manifest.get("collector") or {}).get("name"),
                 "profile": manifest.get("target_profile"),
                 "rev": (manifest.get("library") or {}).get("commit"), "rows": sorted(rows)})
head = None
if len(sys.argv) > 2 and os.path.isdir(sys.argv[2]):
    done = subprocess.run(["git", "-C", sys.argv[2], "rev-parse", "HEAD"], capture_output=True, text=True)
    head = done.stdout.strip() if done.returncode == 0 else None
print(json.dumps({"states": states, "runs": runs, "head": head}))
"""

_ROW_KEYS = ("regime", "family", "dtype", "order", "m", "n", "k", "threads")


def saved_run_matches(spec: JobSpec, record: dict[str, Any]) -> bool:
    """Whether a saved run may be what this job would measure again. An axis the submission does not
    name matches every run, so an omission never lets a repeat through; a hardware profile given as
    a path names no target profile."""
    arms = set(spec.arms) | ({spec.vendor} if spec.vendor else set())
    profile = spec.profile
    if profile and ("/" in profile or profile.endswith((".yaml", ".yml", ".toml"))):
        profile = None
    return ((not spec.suites or record.get("suite_id") in spec.suites)
            and (not arms or record.get("arm") is None or record["arm"] in arms)
            and (not profile or record.get("profile") == profile)
            and (not spec.threads or "threads" not in record
                 or bool(set(spec.threads) & set(record.get("threads") or ()))))


def measured_cells(spec: JobSpec, run: dict[str, Any], rev: str | None) -> list[str]:
    """The labels of the cells this job asks for that `run` already holds a measured row of."""
    recorded = run.get("rev")
    if rev and recorded and not (recorded.startswith(rev) or rev.startswith(recorded)):
        return []
    if not saved_run_matches(spec, run):
        return []
    try:
        wanted = cell_selector.parse_selector(spec.cells) if spec.cells else []
        labels = []
        for values in run["rows"]:
            row = dict(zip(_ROW_KEYS, values))
            if spec.threads and row["threads"] not in {str(t) for t in spec.threads}:
                continue
            if wanted and not any(cell_selector.row_matches(cell, row) for cell in wanted):
                continue
            shape = cell_selector.shape_from_row(row, row["family"])
            labels.append(cell_selector.format_label({**row, "shape": shape}))
    except cell_selector.CellSelectionError as exc:
        raise SubmitError(f"invalid --cell: {exc}", exit_code=2) from exc
    return list(dict.fromkeys(labels))


def _saved_runs_dir(spec: JobSpec, resolved: dict[str, Any]) -> str | None:
    """Effective results directory to scan for saved ``measured-not-accepted`` runs."""
    return (
        resolved.get("data_dir")
        or resolved.get("campaign_root")
        or resolved.get("workdir")
        or resolved.get("cwd")
        or spec.workdir
    )


def check_saved_runs(spec: JobSpec, resolved: dict[str, Any], *, ssh_runner: Runner,
                     details: dict[str, Any] | None = None) -> list[str]:
    """Report lines for the saved runs this job would repeat; refuses without ``--remeasure``."""
    if spec.rev is not None and not re.fullmatch(r"[0-9a-fA-F]{7,40}", spec.rev):
        raise SubmitError(f"invalid --rev {spec.rev!r}: expected 7 to 40 hex digits", exit_code=2)
    scan_dir = _saved_runs_dir(spec, resolved)
    if not scan_dir:
        raise SubmitError(
            f"cannot determine the campaign results directory on {spec.host or 'local host'} "
            "to check for saved runs"
        )
    entries = {entry.role: entry.path for entry in resolved["entries"]}
    argv = [entries.get("python", spec.python), "-c", _REMOTE_SAVED_RUNS_SCRIPT, scan_dir]
    if resolved.get("library_dir"):
        argv.append(resolved["library_dir"])
    result = ssh_runner(_remote_shell_cmd(spec, shlex.join(argv)))
    try:
        if result.returncode:
            raise ValueError(result.stderr.strip() or f"exit {result.returncode}")
        found = json.loads(result.stdout.strip().splitlines()[-1])
        states, runs, head = found["states"], found["runs"], found["head"]
    except (ValueError, IndexError, KeyError, TypeError) as exc:
        raise SubmitError(f"cannot read the saved runs under {scan_dir} on {spec.host or 'local host'}: {exc}") from exc
    if details is not None:
        details["head"] = head
    if spec.revisions:
        revs = [str(value).lower() for _, value in spec.revisions if value]
    else:
        revs = [(spec.rev or head or "").lower() or None]
    matches = [record for record in states if saved_run_matches(spec, record)]
    if spec.cells:
        # A refusal for a different measured cell must not stop an exact cell submission.
        # Keep refusing when there is no row inventory to prove they are disjoint.
        by_dir = {run["run_dir"]: run for run in runs if run["rows"]}
        matches = [record for record in matches if record["run_dir"] not in by_dir
                   or measured_cells(spec, by_dir[record["run_dir"]], None)]
    repeated = []
    seen_repeated = set()
    for run in runs:
        for rev in revs:
            for label in measured_cells(spec, run, rev):
                key = (run["run_dir"], label)
                if key not in seen_repeated:
                    seen_repeated.add(key)
                    repeated.append((run, label))
    if not matches and not repeated:
        return []
    lines = [f"[saved] measured-not-accepted: {m['run_dir']}  (suite {m.get('suite_id')}, arm {m.get('arm')}, "
             f"profile {m.get('profile')}, rows {m.get('threads')}, refused at {m.get('step')})" for m in matches]
    reason = (spec.remeasure or "").strip()
    tag = "[remeasure]" if reason else "[skipped]"
    lines += [f"{tag} {label}  already measured in {run['run_dir']} (suite {run['suite_id']}, "
              f"arm {run['arm']}, host {run['profile']}, rev {str(run['rev'])[:12]})" for run, label in repeated]
    if reason:
        return lines + [f"[saved] measuring again: {reason}"]
    message = "these measurements are complete and saved; nothing is submitted"
    message += f" ({len(repeated)} measured row(s) skipped, listed on stdout)." if repeated else "."
    if matches:
        message += ("\nAccept the measured-not-accepted run(s) on the measuring host with "
                    "`python -m campaign_toolkit.accept_run <run_dir>` (CAMPAIGN_ROOT = the campaign checkout):\n  "
                    + "\n  ".join(m["run_dir"] for m in matches))
    message += ("\nTo submit only unmeasured cells, name them with --cell/--threads (and in the job). "
                "To measure again anyway, pass --remeasure \"<reason>\".")
    raise SubmitError(message, output="\n".join(lines))


# Executed on the TARGET host: reads the rehearsal record(s) and hashes the current files the
# record names, so the comparison rules stay in one place (campaign_toolkit.rehearsal).
_REMOTE_REHEARSAL_SCRIPT = r"""
# ctk-rehearsal
import base64, hashlib, json, os, platform, socket, subprocess, sys
req = json.loads(base64.b64decode(sys.argv[1]).decode("utf-8"))
root = req.get("campaign_root") or req.get("workdir") or os.getcwd()

def sha(path):
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def git(directory):
    if not directory or not os.path.isdir(directory):
        return None
    done = subprocess.run(["git", "-C", directory, "rev-parse", "HEAD"], capture_output=True, text=True)
    value = done.stdout.strip()
    return value if done.returncode == 0 and value else None

def script_hashes(record):
    result = {}
    declared = record.get("scripts_sha256") if isinstance(record, dict) else {}
    if isinstance(declared, dict):
        for key in declared:
            if "__pycache__" in key.replace("\\", "/").split("/") or key.endswith(".pyc"):
                continue
            path = key if os.path.isabs(key) else os.path.join(root, key)
            value = sha(path)
            if value is not None:
                result[key] = value
    for sub in ("scripts", os.path.join("benchmarks", "scripts")):
        base = os.path.join(root, sub)
        if not os.path.isdir(base):
            continue
        for top, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            for name in sorted(files):
                if name.endswith(".pyc"):
                    continue
                path = os.path.join(top, name)
                if not os.path.isfile(path):
                    continue
                key = os.path.relpath(path, root).replace(os.sep, "/")
                if key not in result:
                    result[key] = sha(path)
    return {k: result[k] for k in sorted(result)}

def record_paths():
    explicit = req.get("record_path")
    if explicit:
        path = explicit if os.path.isabs(explicit) else os.path.join(root, explicit)
        return [os.path.normpath(path)]
    paths = []
    base = os.path.join(root, "target", "rehearsals")
    if os.path.isdir(base):
        for top, dirs, files in os.walk(base):
            dirs.sort()
            for name in sorted(files):
                if name.endswith(".json"):
                    paths.append(os.path.join(top, name))
    legacy = os.path.join(root, "target", "rehearsal.json")
    if os.path.isfile(legacy):
        paths.append(legacy)
    return paths

desc_path = req.get("campaign_descriptor") or os.environ.get("CAMPAIGN_DESCRIPTOR") or os.path.join(root, "benchmarks", "campaign.yaml")
if not os.path.isabs(desc_path):
    desc_path = os.path.join(root, desc_path)
desc_hash = sha(desc_path)
rev = req.get("rev")
req_revisions = req.get("revisions")
cur_rev = {}
if isinstance(req_revisions, dict) and req_revisions:
    for k, v in req_revisions.items():
        if isinstance(k, str) and isinstance(v, str) and v:
            cur_rev[k] = v
else:
    library_rev = rev if rev else git(req.get("library_dir"))
    if library_rev:
        cur_rev["library"] = library_rev
upstream_rev = git(req.get("upstream_dir"))
if upstream_rev and "upstream" not in cur_rev:
    cur_rev["upstream"] = upstream_rev
current_host = {
    "hostname": socket.gethostname() or platform.node(),
    "profile": req.get("profile"),
}
toolkit_commit = git(req.get("toolkit_root"))
records = []
paths = [] if req.get("declarations_only") else record_paths()
for path in paths:
    entry = {"path": path}
    try:
        with open(path, encoding="utf-8") as fh:
            record = json.load(fh)
        entry["record"] = record
        suite_file = record.get("suite_file") if isinstance(record, dict) else None
        if not suite_file and isinstance(record, dict):
            suite_file = os.path.join("benchmarks", "suites", str(record.get("suite_id")) + ".yaml")
        suite_path = suite_file
        if suite_file and not os.path.isabs(suite_file):
            suite_path = os.path.join(root, suite_file)
        entry["current"] = {
            "suite_file": suite_file,
            "suite_sha256": sha(suite_path),
            "descriptor_sha256": desc_hash,
            "scripts_sha256": script_hashes(record),
            "toolkit_commit": toolkit_commit,
            "revisions": cur_rev,
            "host": current_host,
        }
        evidence = record.get("evidence") if isinstance(record, dict) else None
        if isinstance(evidence, dict) and evidence.get("kind") == "paired_rehearsal_job":
            receipt_path = evidence.get("receipt")
            if isinstance(receipt_path, str) and receipt_path:
                rp = receipt_path if os.path.isabs(receipt_path) else os.path.join(root, receipt_path)
                try:
                    with open(rp, encoding="utf-8") as fh:
                        entry["receipt"] = json.load(fh)
                except Exception as exc:
                    entry["receipt_error"] = (
                        f"cannot read paired rehearsal job receipt {receipt_path}: {exc}")
    except Exception as exc:
        entry["error"] = f"cannot read rehearsal record {path}: {exc}"
    records.append(entry)
def declared_for(suite_id):
    try:
        import yaml
        with open(desc_path, encoding="utf-8") as fh:
            desc = yaml.safe_load(fh) or {}
        suites_dir = desc.get("suites_dir") or os.path.join("benchmarks", "suites")
        path = os.path.join(root, suites_dir, str(suite_id) + ".yaml")
        with open(path, encoding="utf-8") as fh:
            suite = yaml.safe_load(fh) or {}
    except Exception:
        return {}
    runs = suite.get("runs") or []
    if not runs or not isinstance(runs[0], dict):
        return {}
    run = runs[0]
    engines = run.get("engines") or []
    engine_map = desc.get("engines") or {}
    vendor_providers = set(desc.get("vendor_providers") or [])
    raw_collectors = desc.get("external_collectors") or {}
    collectors = set(raw_collectors) if isinstance(raw_collectors, dict) else set(raw_collectors)
    arms = []
    arm_kinds = {}
    for engine in engines:
        provider = engine_map.get(engine, engine)
        if provider in vendor_providers or provider in collectors:
            if provider not in arms:
                arms.append(provider)
            arm_kinds[provider] = "collector" if provider in collectors else "vendor"
    profile = req.get("profile")
    family_groups = suite.get("family_groups")
    populations = run.get("populations") or []

    def base_threads():
        profile_threads = run.get("profile_threads")
        if isinstance(profile_threads, dict) and profile in profile_threads:
            return [int(t) for t in profile_threads[profile]]
        if isinstance(run.get("threads"), list):
            return [int(t) for t in run["threads"]]
        return None

    def has_scope():
        return any(isinstance(pop, dict) and (pop.get("profiles") is not None
                                              or pop.get("threads") is not None)
                   for pop in populations)

    def threads_for(arm):
        base = base_threads()
        if base is None or "family_groups" not in suite or not has_scope():
            return base
        only = None
        if arm:
            vendor_families = run.get("vendor_families") or {}
            collector_families = run.get("collector_families") or {}
            only = vendor_families.get(arm) or collector_families.get(arm)
        extra = set()
        for pop in populations:
            if not isinstance(pop, dict):
                continue
            if profile is not None and pop.get("profiles") is not None and profile not in pop.get("profiles"):
                continue
            if only is not None:
                families = [f for group in (pop.get("groups") or [])
                            for f in ((family_groups or {}).get(group) or [])]
                if not [f for f in families if f in only]:
                    continue
            pop_threads = pop.get("threads")
            if isinstance(pop_threads, list) and pop_threads:
                extra.update(int(t) for t in pop_threads)
            else:
                extra.update(base)
        if extra - set(base):
            return sorted(set(base) | extra)
        return base

    threads = threads_for(None)
    arm_threads = {arm: threads_for(arm) for arm in arms}
    out = {"arms": arms, "arm_kinds": arm_kinds, "arm_threads": arm_threads}
    if threads is not None:
        out["threads"] = sorted(set(threads))
    return out

out = {"records": records,
       "hostname": current_host["hostname"],
       "declared": {sid: declared_for(sid) for sid in (req.get("suites") or [])}}
if req.get("record_path") and not records and not req.get("declarations_only"):
    out["error"] = f"no rehearsal record at {req.get('record_path')}"
print(json.dumps(out))
"""


def _remote_rehearsal_call(
    spec: JobSpec, resolved: dict[str, Any], *, ssh_runner: Runner, declarations_only: bool = False,
) -> tuple[dict[str, Any], str]:
    entries = {entry.role: entry.path for entry in resolved["entries"]}
    campaign_root = resolved.get("campaign_root") or resolved.get("workdir") or entries.get("workdir")
    if not campaign_root:
        raise SubmitError(
            f"cannot determine the campaign root on {spec.host or 'local host'} to find the rehearsal record"
        )
    request = {
        "campaign_root": campaign_root,
        "workdir": resolved.get("workdir"),
        "campaign_descriptor": resolved.get("campaign_descriptor"),
        "record_path": spec.rehearsal_record,
        "profile": spec.profile,
        "suites": list(spec.suites),
        "arms": list(spec.arms),
        "vendor": spec.vendor,
        "threads": list(spec.threads),
        "rev": spec.rev,
        "toolkit_root": resolved.get("toolkit_root") or spec.toolkit_root,
        "library_dir": resolved.get("library_dir"),
        "upstream_dir": resolved.get("upstream_dir"),
    }
    if spec.revisions:
        request["revisions"] = dict(spec.revisions)
    if declarations_only:
        request["declarations_only"] = True
    encoded = base64.b64encode(json.dumps(request).encode("utf-8")).decode("ascii")
    argv = [entries.get("python", spec.python), "-c", _REMOTE_REHEARSAL_SCRIPT, encoded]
    result = ssh_runner(_remote_shell_cmd(spec, shlex.join(argv)))
    try:
        if result.returncode:
            raise ValueError(result.stderr.strip() or f"exit {result.returncode}")
        remote = json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError, TypeError) as exc:
        raise SubmitError(
            f"cannot read the rehearsal record under {campaign_root} on "
            f"{spec.host or 'local host'}: {exc}"
        ) from exc
    return remote, campaign_root


def rehearsal_declarations(spec: JobSpec, resolved: dict[str, Any], *, ssh_runner: Runner) -> dict[str, Any]:
    """The target campaign's declared arms and thread rows for the requested suites."""
    remote, campaign_root = _remote_rehearsal_call(
        spec, resolved, ssh_runner=ssh_runner, declarations_only=True)
    declared = remote.get("declared")
    if not isinstance(declared, dict):
        raise SubmitError(
            f"cannot read the suite declarations under {campaign_root} on {spec.host or 'local host'}"
        )
    return declared


def check_rehearsal(spec: JobSpec, resolved: dict[str, Any], *, ssh_runner: Runner) -> dict[str, Any]:
    """Require a passed rehearsal record matching the target host and this job."""
    reason = (spec.rehearsal_override or "").strip()
    if spec.rehearsal_override is not None and not reason:
        raise SubmitError("a rehearsal override requires a written reason", exit_code=2)
    remote, campaign_root = _remote_rehearsal_call(spec, resolved, ssh_runner=ssh_runner)
    try:
        from . import run_state
        local_commit = run_state.toolkit_commit()
    except Exception:
        local_commit = None
    verdict = rehearsal.evaluate(spec, remote, local_toolkit_commit=local_commit)
    host = verdict.get("host") or {}
    host_name = host.get("hostname") or "unknown host"
    when = verdict.get("recorded_at") or "unknown time"
    path = verdict.get("record_path") or spec.rehearsal_record or "no record"
    lines = []
    if verdict["ok"]:
        lines.append(f"[rehearsal] passed on {host_name} at {when} ({path})")
    else:
        lines.append(f"[rehearsal] not valid (rehearsal on {host_name} at {when}, {path}):")
        lines.extend(f"[rehearsal]   - {diff}" for diff in verdict["diffs"])
    if reason:
        lines.append(f"[rehearsal] override: {reason}")
    verdict["override_reason"] = reason or None
    verdict["lines"] = lines
    if not verdict["ok"] and not reason:
        if getattr(spec, "revisions", ()):
            wanted = ", ".join(f"{name}={value}" for name, value in spec.revisions)
            hint = (
                "Run the chain on the target host with --rehearsal-job and a `rehearsal:` block "
                f"naming the measured revisions ({wanted}); the passing rehearsal job also records "
                "the upstream checkout's HEAD when the campaign has one. "
                "The passing rehearsal job writes the paired record itself. "
                "record_run --rehearse-only records only `library` and cannot satisfy a paired "
                "record. Alternatively pass --rehearsal-override \"<reason>\"."
            )
        else:
            hint = ("Rehearse again on the target host with "
                    "`record_run <profile> <suite> --rehearse-only`, "
                    "or pass --rehearsal-override \"<reason>\".")
        message = ("the rehearsal record is not valid for this submission:\n"
                   + "\n".join(f"  - {diff}" for diff in verdict["diffs"])
                   + "\n" + hint)
        raise SubmitError(message, exit_code=1)
    return verdict


# The profile resolver is shared between the target-host probe and local reclass.
_PROFILE_RESOLUTION_SOURCE = "\n".join(
    inspect.getsource(fn) for fn in (_profile_read_mapping, resolve_profile_data)
)

# Executed on the TARGET host (inside `bash -lc`), never on the submit host.
# Reads a single base64-encoded JSON spec from argv[1] and prints a JSON result.
_REMOTE_RESOLVE_SCRIPT = _PROFILE_RESOLUTION_SOURCE + r"""
import base64, glob, json, os, platform, re, shutil, socket, sys

VAR_RE = re.compile(r"\$(?:\{(\w+)\}|(\w+))")


def version_key(path):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", path)]


def newest(pattern):
    matches = [m for m in glob.glob(pattern) if "/latest" not in m]
    return sorted(matches, key=version_key)[-1].rstrip("/") if matches else None


def expand_value(raw, env_map):
    text = str(raw)
    home = env_map.get("HOME", "")
    if text == "~":
        text = home
    elif text.startswith("~/"):
        text = home + text[1:]
    missing = []

    def sub(m):
        name = m.group(1) or m.group(2)
        val = env_map.get(name)
        if not val:
            missing.append(name)
            return m.group(0)
        return val

    expanded = VAR_RE.sub(sub, text)
    return expanded, missing


def resolve_path(raw, base_dir, env_map):
    expanded, missing = expand_value(raw, env_map)
    if missing:
        return None, missing
    if not os.path.isabs(expanded):
        expanded = os.path.join(base_dir, expanded)
    return os.path.normpath(expanded), []


def split_ld_entries(value):
    return [part for part in str(value).split(":") if part]


def load_yaml_file(path):
    if not path or not os.path.isfile(path):
        return None, None
    try:
        import yaml  # type: ignore
    except Exception as exc:
        return None, f"PyYAML is unavailable in target probe interpreter {sys.executable!r} while reading {path!r}: {exc}"
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except Exception as exc:
        return None, f"failed to parse YAML {path!r}: {exc}"
    if not isinstance(data, dict):
        return None, f"invalid YAML in {path!r}: expected a mapping"
    return data, None


req = json.loads(base64.b64decode(sys.argv[1]).decode("utf-8"))
env_map = dict(os.environ)
resolved = []
errors = []

# Apply explicit --env assignments in target host environment.
# Defer entries referencing variables that may be resolved below (e.g. $MKLROOT, $MKL_THREADING_LIB).
resolved_env_overrides = {}
deferred_env = []
for item in req.get("env") or []:
    k, v = item[0], item[1]
    exp_v, missing = expand_value(v, env_map)
    if missing:
        deferred_env.append((k, v))
        continue
    env_map[k] = exp_v
    resolved_env_overrides[k] = exp_v

cwd = os.getcwd()
workdir = cwd
if req.get("workdir"):
    wd_raw = req["workdir"]
    wd_src = req.get("workdir_source") or f"--workdir {wd_raw!r}"
    wd, missing = resolve_path(wd_raw, cwd, env_map)
    if missing:
        errors.append({
            "role": "workdir",
            "raw": wd_raw,
            "source": wd_src,
            "message": f"unset target environment variable(s) {', '.join(missing)} in {wd_src}",
        })
    else:
        workdir = wd
        resolved.append({"role": "workdir", "path": workdir, "source": wd_src, "raw": wd_raw})

toolkit_root = None
if req.get("toolkit_root"):
    tr, missing = resolve_path(req["toolkit_root"], workdir, env_map)
    if missing:
        errors.append({
            "role": "toolkit_root",
            "raw": req["toolkit_root"],
            "source": f"--toolkit-root {req['toolkit_root']!r}",
            "message": f"unset target environment variable(s) {', '.join(missing)} in --toolkit-root {req['toolkit_root']!r}",
        })
    else:
        toolkit_root = tr
        resolved.append({"role": "toolkit_root", "path": toolkit_root, "source": f"--toolkit-root {req['toolkit_root']!r}", "raw": req["toolkit_root"]})

# 1. Python interpreter
py_raw = req.get("python") or "python3"
if "/" in py_raw or py_raw.startswith(("~", "$")):
    py_path, missing = resolve_path(py_raw, workdir, env_map)
    if missing:
        errors.append({
            "role": "python",
            "raw": py_raw,
            "source": f"--python {py_raw!r}",
            "message": f"unset target environment variable(s) {', '.join(missing)} in --python {py_raw!r}",
        })
    else:
        resolved.append({"role": "python", "path": py_path, "source": f"--python {py_raw!r}", "raw": py_raw})
else:
    found_py = shutil.which(py_raw, path=env_map.get("PATH"))
    if found_py:
        resolved.append({"role": "python", "path": os.path.normpath(found_py), "source": f"--python {py_raw!r} (target PATH)", "raw": py_raw})
    else:
        errors.append({
            "role": "python",
            "raw": py_raw,
            "source": f"--python {py_raw!r} (target PATH)",
            "message": f"python interpreter {py_raw!r} not found on target PATH",
        })

# Discover or resolve link-preflight config early so MKL default_glob / loader_paths can inform resolution.
lp_path = None
lp_explicit = bool(req.get("link_preflight_config"))
if lp_explicit:
    lp_raw = req["link_preflight_config"]
    lp_path, missing = resolve_path(lp_raw, workdir, env_map)
    if missing:
        errors.append({
            "role": "link_preflight_config",
            "raw": lp_raw,
            "source": f"--link-preflight-config {lp_raw!r}",
            "message": f"unset target environment variable(s) {', '.join(missing)} in --link-preflight-config {lp_raw!r}",
        })
    else:
        resolved.append({
            "role": "link_preflight_config",
            "path": lp_path,
            "source": f"--link-preflight-config {lp_raw!r}",
            "raw": lp_raw,
        })
else:
    default_lp = os.path.normpath(os.path.join(workdir, "benchmarks", "link-preflight.yaml"))
    if os.path.exists(default_lp):
        lp_path = default_lp
        resolved.append({
            "role": "link_preflight_config",
            "path": lp_path,
            "source": "target default benchmarks/link-preflight.yaml",
            "raw": "benchmarks/link-preflight.yaml",
        })

lp_data = None
if lp_path and os.path.isfile(lp_path):
    lp_src = (
        f"--link-preflight-config {req['link_preflight_config']!r}"
        if lp_explicit
        else "target default benchmarks/link-preflight.yaml"
    )
    lp_raw_ref = req["link_preflight_config"] if lp_explicit else "benchmarks/link-preflight.yaml"
    lp_data, lp_err = load_yaml_file(lp_path)
    if lp_err:
        errors.append({
            "role": "link_preflight_config",
            "raw": lp_raw_ref,
            "source": lp_src,
            "message": lp_err,
        })
    elif not isinstance(lp_data.get("arms"), dict) or not lp_data.get("arms"):
        errors.append({
            "role": "link_preflight_config",
            "raw": lp_raw_ref,
            "source": lp_src,
            "message": f"invalid link-preflight config {lp_path!r}: `arms` must be a non-empty mapping",
        })
        lp_data = None
selected_arms = {}
if lp_data and isinstance(lp_data.get("arms"), dict):
    all_arms = lp_data["arms"]
    req_arms = req.get("arms") or []
    req_vendor = req.get("vendor")
    if req_arms:
        for name in req_arms:
            if name in all_arms and isinstance(all_arms[name], dict):
                selected_arms[name] = all_arms[name]
    elif req_vendor:
        for name, arm in all_arms.items():
            if not isinstance(arm, dict):
                continue
            when = arm.get("when") or {}
            if not when or when.get("vendor") == req_vendor:
                selected_arms[name] = arm
    else:
        for name, arm in all_arms.items():
            if isinstance(arm, dict):
                selected_arms[name] = arm

# 2. MKL (when requested or applicable)
mkl_explicit = req.get("mkl_root")
check_mkl = bool(req.get("check_mkl", True))
req_vendor = req.get("vendor")
req_arms = list(req.get("arms") or [])
mkl_arm_selected = any(
    isinstance((arm.get("env") or {}).get("MKLROOT"), dict) for arm in selected_arms.values()
)
should_resolve_mkl = bool(mkl_explicit) or (
    check_mkl
    and (
        mkl_arm_selected
        or req_vendor == "mkl"
        or "mkl" in req_arms
        or (not req_vendor and not req_arms and (env_map.get("MKLROOT") or req.get("mkl_glob")))
    )
)

mkl_resolved_path = None
if should_resolve_mkl:
    if mkl_explicit:
        mp, missing = resolve_path(mkl_explicit, workdir, env_map)
        if missing:
            errors.append({
                "role": "mkl",
                "raw": mkl_explicit,
                "source": f"--mkl-root {mkl_explicit!r}",
                "message": f"unset target environment variable(s) {', '.join(missing)} in --mkl-root {mkl_explicit!r}",
            })
        else:
            mkl_resolved_path = mp
            resolved.append({"role": "mkl", "path": mp, "source": f"--mkl-root {mkl_explicit!r}", "raw": mkl_explicit})
    elif env_map.get("MKLROOT"):
        mp, missing = resolve_path(env_map["MKLROOT"], workdir, env_map)
        if not missing and mp:
            mkl_resolved_path = mp
            resolved.append({"role": "mkl", "path": mp, "source": "target env MKLROOT", "raw": "$MKLROOT"})
    else:
        pattern = None
        source = None
        for arm_name, arm in selected_arms.items():
            spec = (arm.get("env") or {}).get("MKLROOT")
            if isinstance(spec, dict) and spec.get("default_glob"):
                pattern = spec["default_glob"]
                source = f"target link-preflight arm {arm_name!r} MKLROOT default_glob {pattern!r}"
                break
        if not pattern:
            pattern = req.get("mkl_glob") or "/opt/intel/oneapi/mkl/*"
            source = f"target MKL glob {pattern!r}"
        match = newest(pattern)
        if match:
            mkl_resolved_path = os.path.normpath(match)
            resolved.append({"role": "mkl", "path": mkl_resolved_path, "source": source, "raw": pattern})
        elif mkl_arm_selected or req_vendor == "mkl" or "mkl" in req_arms:
            errors.append({
                "role": "mkl",
                "raw": pattern,
                "source": source,
                "message": f"MKLROOT is unset on target host and nothing matched {pattern!r} (resolved from {source})",
            })

if mkl_resolved_path and ((mkl_explicit and "MKLROOT" not in resolved_env_overrides) or not env_map.get("MKLROOT")):
    env_map["MKLROOT"] = mkl_resolved_path

# If a selected link-preflight arm declares MKL_THREADING_LIB, resolve it in target env too.
for arm_name, arm in selected_arms.items():
    spec = (arm.get("env") or {}).get("MKL_THREADING_LIB")
    if not isinstance(spec, dict):
        continue
    val = env_map.get("MKL_THREADING_LIB")
    if val:
        tp, missing = resolve_path(val, workdir, env_map)
        if not missing and tp:
            resolved.append({"role": "mkl", "path": tp, "source": "target env MKL_THREADING_LIB", "raw": "$MKL_THREADING_LIB"})
    elif spec.get("default_glob"):
        match = newest(spec["default_glob"])
        if match:
            env_map["MKL_THREADING_LIB"] = os.path.normpath(match)
            resolved.append({
                "role": "mkl",
                "path": os.path.normpath(match),
                "source": f"target link-preflight arm {arm_name!r} MKL_THREADING_LIB default_glob {spec['default_glob']!r}",
                "raw": spec["default_glob"],
            })
    break

# Resolve any deferred --env entries now that MKLROOT / MKL_THREADING_LIB are resolved.
for k, v in deferred_env:
    exp_v, missing = expand_value(v, env_map)
    if missing:
        errors.append({
            "role": "env",
            "raw": f"{k}={v}",
            "source": f"--env {k}={v!r}",
            "message": f"unset target environment variable(s) {', '.join(missing)} in --env {k}={v!r}",
        })
        continue
    env_map[k] = exp_v
    resolved_env_overrides[k] = exp_v

# 3. Benchmark binary
if req.get("binary"):
    bin_raw = req["binary"]
    if "/" in bin_raw or bin_raw.startswith(("~", "$")):
        bp, missing = resolve_path(bin_raw, workdir, env_map)
        if missing:
            errors.append({
                "role": "binary",
                "raw": bin_raw,
                "source": f"--binary {bin_raw!r}",
                "message": f"unset target environment variable(s) {', '.join(missing)} in --binary {bin_raw!r}",
            })
        else:
            resolved.append({"role": "binary", "path": bp, "source": f"--binary {bin_raw!r}", "raw": bin_raw})
    else:
        cand = os.path.normpath(os.path.join(workdir, bin_raw))
        if os.path.exists(cand):
            resolved.append({"role": "binary", "path": cand, "source": f"--binary {bin_raw!r} (relative to target workdir)", "raw": bin_raw})
        else:
            found_bin = shutil.which(bin_raw, path=env_map.get("PATH"))
            if found_bin:
                resolved.append({"role": "binary", "path": os.path.normpath(found_bin), "source": f"--binary {bin_raw!r} (target PATH)", "raw": bin_raw})
            else:
                resolved.append({"role": "binary", "path": cand, "source": f"--binary {bin_raw!r} (relative to target workdir)", "raw": bin_raw})

# 4. LD_LIBRARY_PATH entries
ld_items = []
for raw_entry in req.get("ld_library_path") or []:
    for part in split_ld_entries(raw_entry):
        ld_items.append((part, f"--ld-library-path {raw_entry!r}"))
if "LD_LIBRARY_PATH" in resolved_env_overrides:
    for part in split_ld_entries(resolved_env_overrides["LD_LIBRARY_PATH"]):
        ld_items.append((part, "--env LD_LIBRARY_PATH"))
for arm_name, arm in selected_arms.items():
    for entry in arm.get("loader_paths") or []:
        ld_items.append((entry, f"target link-preflight arm {arm_name!r} loader_paths"))
if req.get("inherit_ld_library_path") and os.environ.get("LD_LIBRARY_PATH"):
    for part in split_ld_entries(os.environ["LD_LIBRARY_PATH"]):
        ld_items.append((part, "target env LD_LIBRARY_PATH"))

resolved_ld_dirs = []
for raw_entry, src in ld_items:
    dirname_mode = raw_entry.startswith("dirname:")
    text = raw_entry[len("dirname:"):] if dirname_mode else raw_entry
    lp_dir, missing = resolve_path(text, workdir, env_map)
    if missing:
        errors.append({
            "role": "ld_library_path",
            "raw": raw_entry,
            "source": src,
            "message": f"unset target environment variable(s) {', '.join(missing)} in {raw_entry!r} (resolved from {src})",
        })
        continue
    if dirname_mode:
        lp_dir = os.path.dirname(lp_dir)
    if lp_dir not in resolved_ld_dirs:
        resolved_ld_dirs.append(lp_dir)
    resolved.append({"role": "ld_library_path", "path": lp_dir, "source": src, "raw": raw_entry})

# 5. Profile
if req.get("profile"):
    prof_raw = req["profile"]
    if "/" in prof_raw or prof_raw.startswith(("~", "$")) or prof_raw.endswith((".yaml", ".yml", ".toml")):
        pp, missing = resolve_path(prof_raw, workdir, env_map)
        if missing:
            errors.append({
                "role": "profile",
                "raw": prof_raw,
                "source": f"--profile {prof_raw!r}",
                "message": f"unset target environment variable(s) {', '.join(missing)} in --profile {prof_raw!r}",
            })
        else:
            resolved.append({"role": "profile", "path": pp, "source": f"--profile {prof_raw!r}", "raw": prof_raw})
    else:
        found_profile = None
        found_source = None
        local_profiles_yaml = os.path.normpath(os.path.join(workdir, "benchmarks", "profiles.yaml"))
        local_prof_data, local_prof_err = load_yaml_file(local_profiles_yaml)
        if local_prof_err:
            errors.append({
                "role": "profile",
                "raw": prof_raw,
                "source": f"--profile {prof_raw!r} (target benchmarks/profiles.yaml)",
                "message": local_prof_err,
            })
        if local_prof_data and isinstance(local_prof_data.get("profiles"), list):
            for entry in local_prof_data["profiles"]:
                if isinstance(entry, dict) and entry.get("name") == prof_raw:
                    found_profile = local_profiles_yaml
                    found_source = f"--profile {prof_raw!r} (inline in target benchmarks/profiles.yaml)"
                    break
        if found_profile is None and toolkit_root:
            cand = os.path.normpath(os.path.join(toolkit_root, "campaign_toolkit", "profiles", f"{prof_raw}.yaml"))
            if os.path.exists(cand):
                found_profile = cand
                found_source = f"--profile {prof_raw!r} (target toolkit profiles)"
        if found_profile is None:
            try:
                if toolkit_root and toolkit_root not in sys.path:
                    sys.path.insert(0, toolkit_root)
                from campaign_toolkit import descriptor as _desc  # type: ignore
                cand = os.path.normpath(os.path.join(str(_desc.profiles_dir()), f"{prof_raw}.yaml"))
                if os.path.exists(cand):
                    found_profile = cand
                    found_source = f"--profile {prof_raw!r} (target campaign_toolkit profiles)"
            except Exception:
                pass
        if found_profile is not None:
            resolved.append({"role": "profile", "path": found_profile, "source": found_source, "raw": prof_raw})
        else:
            expected = (
                os.path.normpath(os.path.join(toolkit_root, "campaign_toolkit", "profiles", f"{prof_raw}.yaml"))
                if toolkit_root
                else os.path.normpath(os.path.join(workdir, "benchmarks", "profiles", f"{prof_raw}.yaml"))
            )
            resolved.append({
                "role": "profile",
                "path": expected,
                "source": f"--profile {prof_raw!r} (target profile lookup)",
                "raw": prof_raw,
            })

# 5b. Read the resolved hardware profile so submission settings (Slurm class bases and
# the C begin window) come from the profile rather than hard-coded host constants.
profile_data = None
if req.get("profile"):
    prof_entry = next((item for item in resolved if item.get("role") == "profile"), None)
    prof_path = prof_entry["path"] if prof_entry else None
    extra_profile_dirs = [os.path.dirname(prof_path)] if prof_path else []
    profile_data, prof_err = resolve_profile_data(
        req["profile"], workdir, profile_path=prof_path,
        toolkit_root=toolkit_root, extra_profile_dirs=extra_profile_dirs)
    if prof_err:
        errors.append({
            "role": "profile",
            "raw": req["profile"],
            "source": f"--profile {req['profile']!r}",
            "message": prof_err,
        })

# 6. Record directory (optional)
if req.get("record_dir"):
    rec_raw = req["record_dir"]
    rp, missing = resolve_path(rec_raw, workdir, env_map)
    if missing:
        errors.append({
            "role": "record_dir",
            "raw": rec_raw,
            "source": f"--record-dir {rec_raw!r}",
            "message": f"unset target environment variable(s) {', '.join(missing)} in --record-dir {rec_raw!r}",
        })
    else:
        resolved.append({"role": "record_dir", "path": rp, "source": f"--record-dir {rec_raw!r}", "raw": rec_raw})

# 7. Batch script
if req.get("script"):
    sc_raw = req["script"]
    sp, missing = resolve_path(sc_raw, workdir, env_map)
    if missing:
        errors.append({
            "role": "script",
            "raw": sc_raw,
            "source": f"--script {sc_raw!r}",
            "message": f"unset target environment variable(s) {', '.join(missing)} in --script {sc_raw!r}",
        })
    else:
        resolved.append({"role": "script", "path": sp, "source": f"--script {sc_raw!r}", "raw": sc_raw})

# 8. Target campaign descriptor: results directory (`data_dir`) and checkout for benchmarks/scripts/pinned.sh
camp_root = workdir
if env_map.get("CAMPAIGN_ROOT"):
    cr, cr_missing = resolve_path(env_map["CAMPAIGN_ROOT"], workdir, env_map)
    if cr_missing:
        errors.append({
            "role": "campaign_root",
            "raw": env_map["CAMPAIGN_ROOT"],
            "source": "target env CAMPAIGN_ROOT",
            "message": f"unset target environment variable(s) {', '.join(cr_missing)} in CAMPAIGN_ROOT",
        })
    elif cr:
        camp_root = cr
protocol_checkout = camp_root
data_dir = None
camp_rel = env_map.get("CAMPAIGN_DESCRIPTOR", os.path.join("benchmarks", "campaign.yaml"))
camp_path, camp_missing = resolve_path(camp_rel, camp_root, env_map)
if camp_missing:
    errors.append({
        "role": "campaign_descriptor",
        "raw": camp_rel,
        "source": f"target campaign descriptor {camp_rel!r}",
        "message": f"unset target environment variable(s) {', '.join(camp_missing)} in campaign descriptor {camp_rel!r}",
    })
elif "CAMPAIGN_DESCRIPTOR" in env_map and not (camp_path and os.path.isfile(camp_path)):
    errors.append({
        "role": "campaign_descriptor",
        "raw": camp_rel,
        "source": f"target campaign descriptor {camp_rel!r}",
        "message": f"campaign descriptor file does not exist: {camp_path!r}",
    })
elif camp_path and os.path.isfile(camp_path):
    camp_data, camp_err = load_yaml_file(camp_path)
    if camp_err:
        errors.append({
            "role": "campaign_descriptor",
            "raw": camp_rel,
            "source": f"target campaign descriptor {camp_rel!r}",
            "message": camp_err,
        })
    elif isinstance(camp_data, dict):
        raw_data_dir = camp_data.get("data_dir")
        if isinstance(raw_data_dir, str) and raw_data_dir.strip():
            data_dir = os.path.normpath(os.path.join(camp_root, raw_data_dir))
        measured_cfg = camp_data.get("measured")
        if isinstance(measured_cfg, dict):
            proto_where = measured_cfg.get("protocol", "measured")
            extern_dir = measured_cfg.get("extern_dir")
            if proto_where != "campaign" and extern_dir:
                ext_checkout, ext_missing = resolve_path(extern_dir, camp_root, env_map)
                if ext_missing:
                    errors.append({
                        "role": "protocol_checkout",
                        "raw": str(extern_dir),
                        "source": f"target campaign descriptor {camp_rel!r} measured.extern_dir",
                        "message": (
                            f"unset target environment variable(s) {', '.join(ext_missing)} "
                            f"in measured.extern_dir {extern_dir!r}"
                        ),
                    })
                elif ext_checkout:
                    protocol_checkout = ext_checkout
pinned_script_path = os.path.normpath(os.path.join(protocol_checkout, "benchmarks", "scripts", "pinned.sh"))

# The library checkout whose HEAD is the revision a job measures by default.
library_dir = None
upstream_dir = None
if camp_path and os.path.isfile(camp_path):
    camp_data, camp_err = load_yaml_file(camp_path)
    measured_cfg = camp_data.get("measured") if isinstance(camp_data, dict) else None
    if isinstance(measured_cfg, dict) and measured_cfg.get("extern_dir"):
        library_dir, _ = resolve_path(measured_cfg["extern_dir"], camp_root, env_map)
    upstream_cfg = camp_data.get("upstream") if isinstance(camp_data, dict) else None
    if isinstance(upstream_cfg, dict) and upstream_cfg.get("extern_dir"):
        upstream_dir, _ = resolve_path(upstream_cfg["extern_dir"], camp_root, env_map)

out = {
    "hostname": socket.gethostname() or platform.node(),
    "cwd": cwd,
    "workdir": workdir if req.get("workdir") else None,
    "campaign_root": camp_root,
    "campaign_descriptor": camp_path,
    "data_dir": data_dir,
    "protocol_checkout": protocol_checkout,
    "library_dir": library_dir,
    "upstream_dir": upstream_dir,
    "pinned_script": pinned_script_path,
    "toolkit_root": toolkit_root,
    "profile_data": profile_data,
    "mkl_root": mkl_resolved_path,
    "ld_library_path": resolved_ld_dirs,
    "link_preflight_config": lp_path,
    "selected_arms": list(selected_arms.keys()),
    "env_overrides": resolved_env_overrides,
    "resolved": resolved,
    "errors": errors,
}
print(json.dumps(out))
"""


def default_runner(cmd: list[str]) -> CommandResult:
    """Default subprocess executor for ssh and sbatch commands."""
    proc = subprocess.run(cmd, text=True, capture_output=True)
    return CommandResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)


def parse_slurm_time(spec: str) -> int:
    """Parse a Slurm ``--time`` duration string into total seconds.

    Accepts Slurm's standard forms:
      - ``minutes``
      - ``minutes:seconds``
      - ``hours:minutes:seconds``
      - ``days-hours``
      - ``days-hours:minutes``
      - ``days-hours:minutes:seconds``
    """
    text = (spec or "").strip()
    if not text:
        raise SubmitError("--time is required (e.g. 00:30:00 or 01:00:00)", exit_code=2)
    m = _TIME_RE.fullmatch(text)
    if not m:
        raise SubmitError(
            f"invalid Slurm --time duration {spec!r} "
            "(expected M, M:SS, H:MM:SS, D-H, D-H:MM, or D-H:MM:SS)",
            exit_code=2,
        )
    days = int(m.group("days")) if m.group("days") is not None else None
    a = int(m.group("a"))
    b = int(m.group("b")) if m.group("b") is not None else None
    c = int(m.group("c")) if m.group("c") is not None else None
    if days is not None:
        hours = a
        minutes = b if b is not None else 0
        seconds = c if c is not None else 0
        if minutes >= 60 or seconds >= 60:
            raise SubmitError(f"invalid Slurm --time duration {spec!r}: minutes/seconds must be < 60", exit_code=2)
        total = ((days * 24 + hours) * 60 + minutes) * 60 + seconds
    elif c is not None:
        hours, minutes, seconds = a, b, c
        if minutes >= 60 or seconds >= 60:
            raise SubmitError(f"invalid Slurm --time duration {spec!r}: minutes/seconds must be < 60", exit_code=2)
        total = (hours * 60 + minutes) * 60 + seconds
    elif b is not None:
        minutes, seconds = a, b
        if seconds >= 60:
            raise SubmitError(f"invalid Slurm --time duration {spec!r}: seconds must be < 60", exit_code=2)
        total = minutes * 60 + seconds
    else:
        total = a * 60
    if total <= 0:
        raise SubmitError(f"invalid Slurm --time duration {spec!r}: must be positive", exit_code=2)
    return total


def partition_for_time(time_spec: str, configured_partition: str | None = None) -> str | None:
    """Return the ``--partition`` value for ``time_spec``, or ``None`` at or below the cutoff.

    Owner/cluster policy: a time limit of ``SHORT_JOB_MAX_SECONDS`` (60 minutes)
    or less carries no ``--partition`` flag (using the default ``perf``
    partition). Longer limits carry ``configured_partition`` (defaulting to
    ``bench``).
    """
    seconds = parse_slurm_time(time_spec)
    if seconds <= SHORT_JOB_MAX_SECONDS:
        return None
    part = (configured_partition or "").strip()
    return part or DEFAULT_LONG_PARTITION


def _has_batch_mode(options: Sequence[str]) -> bool:
    for i, opt in enumerate(options):
        if "BatchMode=" in opt:
            return True
        if opt == "-o" and i + 1 < len(options) and "BatchMode=" in options[i + 1]:
            return True
    return False


def _ssh_prefix(spec: JobSpec) -> list[str]:
    if not spec.host:
        return []
    opts = list(spec.ssh_options)
    prefix = [spec.ssh_bin]
    if not _has_batch_mode(opts):
        prefix += ["-o", "BatchMode=yes"]
    if spec.ssh_identity:
        prefix += ["-i", spec.ssh_identity]
    prefix.extend(opts)
    prefix.append(spec.host)
    return prefix


def _bash_expand_expr(raw: str) -> str:
    """Turn a target path template into a bash expression expanding only leading ``~`` and ``$VAR``."""
    parts: list[str] = []
    text = raw
    if text == "~":
        return '"${HOME:-}"'
    if text.startswith("~/"):
        parts.append('"${HOME:-}"')
        text = text[1:]
    pos = 0
    for m in _BASH_VAR_RE.finditer(text):
        if m.start() > pos:
            parts.append(shlex.quote(text[pos:m.start()]))
        var = m.group(1) or m.group(2)
        parts.append(f'"${{{var}:-}}"')
        pos = m.end()
    if pos < len(text):
        parts.append(shlex.quote(text[pos:]))
    return "".join(parts) if parts else "''"


def _remote_shell_cmd(spec: JobSpec, script: str) -> list[str]:
    if spec.host:
        return [*_ssh_prefix(spec), f"bash -lc {shlex.quote(script)}"]
    return ["bash", "-lc", script]


def build_test_e_cmd(spec: JobSpec, path: str) -> list[str]:
    """Build the ``test -e`` command for ``path`` over the configured SSH route (or locally)."""
    if spec.host:
        return [*_ssh_prefix(spec), "test", "-e", shlex.quote(path)]
    return ["test", "-e", path]


def build_read_file_cmd(spec: JobSpec, path: str) -> list[str]:
    """Build the command to read a file on the target host (or locally)."""
    if spec.host:
        return [*_ssh_prefix(spec), "cat", "--", shlex.quote(path)]
    return ["cat", "--", path]


def build_read_pinned_cmd(spec: JobSpec, path: str) -> list[str]:
    """Build the command to read ``benchmarks/scripts/pinned.sh`` on the target host."""
    return build_read_file_cmd(spec, path)


_SBATCH_DIRECTIVE_RE = re.compile(r"^#(?:SBATCH|SLURM)[ \t]*(.*)$")
_SBATCH_BOOL_SHORT_FLAGS = frozenset("HOQsvVhW")


def _is_dependency_sbatch_arg(arg: str) -> bool:
    """Return True if ``arg`` is a Slurm ``-d`` / ``--dependency`` option token."""
    if arg.startswith("--"):
        opt = arg.split("=", 1)[0]
        return opt.startswith("--dep") and "--dependency".startswith(opt)
    if arg.startswith("-") and len(arg) >= 2:
        for ch in arg[1:]:
            if ch == "d":
                return True
            if ch not in _SBATCH_BOOL_SHORT_FLAGS:
                return False
    return False


def _matches_long_option(opt: str, full: str) -> bool:
    """Whether ``opt`` is a getopt_long unique-prefix spelling of ``full``."""
    return opt.startswith("--") and len(opt) > 2 and full.startswith(opt)


def _check_restricted_options(tokens: Sequence[str], subject: str) -> None:
    """Refuse a caller-supplied --nice (including abbreviations/two-token) and --comment=first."""
    i = 0
    while i < len(tokens):
        token = str(tokens[i])
        opt = None
        value = None
        has_eq = False
        if token.startswith("--"):
            opt = token.split("=", 1)[0]
            has_eq = "=" in token
            value = token.split("=", 1)[1] if has_eq else None
        if opt is not None and _matches_long_option(opt, "--nice"):
            if not has_eq:
                raise SubmitError(
                    f"{subject} uses {token} without '=N'; the two-token --nice form is refused "
                    "(the class supplies the nice value)",
                    exit_code=2,
                )
            try:
                nice = int(str(value).strip())
            except ValueError:
                nice = None
            if nice is None or nice < 10000:
                raise SubmitError(
                    f"{subject} sets {token} (--nice={value}); a caller --nice below 10000 is refused "
                    "(the class supplies the nice value)",
                    exit_code=2,
                )
        elif opt is not None and _matches_long_option(opt, "--comment"):
            if not has_eq:
                if i + 1 < len(tokens) and not str(tokens[i + 1]).startswith("-"):
                    value = str(tokens[i + 1])
                    i += 1
                else:
                    value = ""
            if str(value or "").strip().strip("\"'") == "first":
                raise SubmitError(
                    f"{subject} sets --comment=first (from {token}); --comment=first is refused",
                    exit_code=2,
                )
        i += 1


def _check_reserved_sbatch_args(tokens: Sequence[str], subject: str) -> None:
    """Refuse raw sbatch --job-name/--time that would override the class prefix or nice value."""
    for raw in tokens:
        token = str(raw)
        if token.startswith("--"):
            opt = token.split("=", 1)[0]
            if _matches_long_option(opt, "--job-name"):
                raise SubmitError(
                    f"{subject} sets {token}; --job-name is supplied from the class prefix "
                    "(use the --job-name option instead)",
                    exit_code=2,
                )
            if _matches_long_option(opt, "--time"):
                raise SubmitError(
                    f"{subject} sets {token}; --time is used to compute the class nice value "
                    "(use the --time option instead)",
                    exit_code=2,
                )
        elif token.startswith("-") and len(token) >= 2:
            for ch in token[1:]:
                if ch in ("J", "t"):
                    raise SubmitError(
                        f"{subject} sets {token}; --job-name/-J and --time/-t are supplied from "
                        "the class rules (use the --job-name and --time options instead)",
                        exit_code=2,
                    )
                if ch not in _SBATCH_BOOL_SHORT_FLAGS:
                    break


def validate_caller_sbatch_args(spec: JobSpec) -> None:
    """Validate raw caller sbatch arguments before touching a target host."""
    tokens = list(spec.sbatch_args)
    _check_restricted_options(tokens, "sbatch argument")
    _check_reserved_sbatch_args(tokens, "sbatch argument")


def dependency_job_ids(dependency: str | None) -> list[str]:
    """Every job id named by a Slurm dependency expression, in order.

    Handles comma (AND) and question-mark (OR) separators and strips an optional
    ``+N`` task-count suffix (``after:141+5`` names job 141).
    """
    ids: list[str] = []
    for clause in re.split(r"[,?]", dependency or ""):
        clause = clause.strip().lstrip("?")
        if not clause:
            continue
        parts = clause.split(":")
        if len(parts) < 2:
            continue
        for part in parts[1:]:
            part = part.strip()
            if part:
                base = part.split("+", 1)[0].strip()
                if base:
                    ids.append(base)
    return ids


def validate_dependencies(spec: JobSpec, known_chain_ids: Sequence[str] = ()) -> list[dict[str, str]]:
    """Refuse dependencies on jobs outside the same chain unless --after-foreign allows them."""
    allowed = [str(item).strip() for item in spec.after_foreign if str(item).strip()]
    reason = (spec.foreign_reason or "").strip()
    if allowed and not reason:
        raise SubmitError("--after-foreign requires a written --reason", exit_code=2)
    known = {str(item) for item in known_chain_ids if str(item)}
    allowed_set = set(allowed)
    dependency_ids = dependency_job_ids(spec.dependency)
    dependency_set = set(dependency_ids)
    for foreign_id in allowed:
        if foreign_id not in dependency_set:
            raise SubmitError(
                f"--after-foreign {foreign_id} matches no dependency; "
                f"add --dependency after:{foreign_id}",
                exit_code=2,
            )
    records: list[dict[str, str]] = []
    for job_id in dependency_ids:
        if job_id in known:
            continue
        if job_id not in allowed_set:
            raise SubmitError(
                f"dependency on job {job_id} does not belong to the same chain; "
                f"pass --after-foreign {job_id} --reason \"<text>\" to allow it",
                exit_code=2,
            )
        records.append({"job": job_id, "reason": reason})
    # Deduplicate by job id while preserving order.
    unique: list[dict[str, str]] = []
    seen = set()
    for item in records:
        if item["job"] not in seen:
            seen.add(item["job"])
            unique.append(item)
    return unique


def find_script_dependency_directive(text: str, *, script_path: str = "<script>") -> tuple[int, str] | None:
    """Inspect a batch script's leading ``#SBATCH``/``#SLURM`` lines for dependency directives.

    Follows Slurm's ``sbatch`` scanning rule (stops at the first non-blank,
    non-comment line). Fails closed on unparseable directive quoting.
    Returns ``(lineno, stripped_line)`` if a dependency directive is found, else ``None``.
    """
    for lineno, raw_line in enumerate(text.splitlines(), 1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        if not stripped.startswith("#"):
            break
        m = _SBATCH_DIRECTIVE_RE.match(raw_line)
        if not m:
            continue
        rest = (m.group(1) or "").strip()
        if not rest:
            continue
        try:
            tokens = shlex.split(rest, comments=True)
        except ValueError as exc:
            raise SubmitError(
                f"batch script {script_path} line {lineno} has an unparseable #SBATCH directive "
                f"({stripped}): {exc}",
                exit_code=2,
            ) from exc
        _check_restricted_options(tokens, f"batch script {script_path} line {lineno}")
        for token in tokens:
            if token == "--":
                break
            if _is_dependency_sbatch_arg(token):
                return lineno, stripped
    return None


_SELF_LOCATION_PATTERNS = (
    re.compile(r"\bBASH_SOURCE\b"),
    re.compile(r"\b(?:dirname|readlink|realpath|cd)\b[^;|&]*(?:\$0(?![0-9])|\$\{0\})"),
    re.compile(r"\$\{0%"),
    re.compile(r"\$(?:0(?![0-9])|\{0\})[\"']?\)?/"),
)


def _strip_shell_comment(line: str) -> str:
    """Drop an unquoted shell comment, leaving ``#`` inside quotes untouched."""
    quote = None
    i = 0
    while i < len(line):
        ch = line[i]
        if quote == "'":
            if ch == "'":
                quote = None
        elif quote == '"':
            if ch == "\\":
                i += 1
            elif ch == '"':
                quote = None
        else:
            if ch == "\\":
                i += 1
            elif ch in "'\"":
                quote = ch
            elif ch == "#" and (i == 0 or line[i - 1].isspace() or line[i - 1] in ";|&()<>"):
                return line[:i]
        i += 1
    return line


def find_script_self_location(text: str) -> tuple[int, str] | None:
    """Return ``(lineno, stripped_line)`` for active code locating itself via ``$0``/``BASH_SOURCE``."""
    for lineno, raw_line in enumerate(text.splitlines(), 1):
        code = _strip_shell_comment(raw_line)
        if not code.strip():
            continue
        if any(pattern.search(code) for pattern in _SELF_LOCATION_PATTERNS):
            return lineno, raw_line.strip()
    return None


def _refuse_self_location(located: tuple[int, str], subject: str) -> None:
    lineno, line = located
    raise SubmitError(
        f'{subject} line {lineno} locates itself through $0/BASH_SOURCE ({line}); '
        'Slurm runs a spool copy: start the script with cd "$SLURM_SUBMIT_DIR" '
        "and use paths from there",
        exit_code=2,
    )


def verify_script_directives(
    spec: JobSpec,
    resolved: dict[str, Any],
    *,
    ssh_runner: Runner = default_runner,
) -> None:
    """Read the batch script on the target host and refuse forbidden directives or self-location."""
    if not spec.script:
        if spec.wrap:
            found = find_script_dependency_directive(spec.wrap, script_path="--wrap payload")
            if found is not None:
                lineno, line = found
                raise SubmitError(
                    f"--wrap payload line {lineno} sets a Slurm dependency ({line}); "
                    "use --chain for afterok/afterany; pass other dependencies via --dependency",
                    exit_code=2,
                )
            located = find_script_self_location(spec.wrap)
            if located is not None:
                _refuse_self_location(located, "--wrap payload")
        return
    entries: list[ResolvedPath] = resolved.get("entries") or []
    script_entry = next((e for e in entries if e.role == "script"), None)
    script_path = script_entry.path if script_entry else spec.script
    target_label = spec.host or "local host"
    cmd = build_read_file_cmd(spec, script_path)
    res = ssh_runner(cmd)
    if spec.host and res.returncode == 255:
        detail = (res.stderr or res.stdout or "ssh connection failed").strip()
        raise SubmitError(
            f"ssh verification failed on {target_label} while reading batch script "
            f"{script_path!r}: {detail}",
            exit_code=1,
        )
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or f"exit {res.returncode}").strip()
        raise SubmitError(
            f"failed to read batch script {script_path!r} on {target_label} "
            f"to inspect #SBATCH directives: {detail}",
            exit_code=1,
        )
    found = find_script_dependency_directive(res.stdout, script_path=script_path)
    if found is not None:
        lineno, line = found
        raise SubmitError(
            f"batch script {script_path} line {lineno} sets a Slurm dependency ({line}); "
            "use --chain for afterok/afterany; pass other dependencies via --dependency",
            exit_code=2,
        )
    located = find_script_self_location(res.stdout)
    if located is not None:
        _refuse_self_location(located, f"batch script {script_path}")


def parse_boundary_protocol(text: str) -> tuple[str, int] | None:
    """Parse the first ``# boundary-protocol: b<N>`` header line, returning ``('bN', N)`` or ``None``."""
    for line in text.split("\n"):
        line = line.removesuffix("\r")
        if line.strip() and not line.lstrip().startswith("#"):
            break
        m = _BOUNDARY_PROTOCOL_RE.fullmatch(line)
        if m:
            return m.group(1), int(m.group(2))
    return None


def toolkit_boundary_protocol(toolkit_root: pathlib.Path | None = None) -> tuple[str, int]:
    """Read the required ``# boundary-protocol: b<N>`` header from the toolkit's own ``pinned.sh``."""
    root = pathlib.Path(toolkit_root) if toolkit_root is not None else pathlib.Path(__file__).resolve().parent.parent
    pinned = root / DEFAULT_PINNED_SCRIPT_RELPATH
    if not pinned.is_file():
        if toolkit_root is not None:
            raise SubmitError(
                f"toolkit boundary-protocol script not found: {pinned}",
                exit_code=1,
            )
        from . import frequency

        parsed = parse_boundary_protocol(f"# boundary-protocol: {frequency.BOUNDARY_PROTOCOL}")
        if parsed is None:
            raise SubmitError(
                f"invalid toolkit BOUNDARY_PROTOCOL constant {frequency.BOUNDARY_PROTOCOL!r}",
                exit_code=1,
            )
        return parsed
    try:
        content = pinned.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise SubmitError(
            f"failed to read toolkit boundary-protocol script {pinned}: {exc}",
            exit_code=1,
        ) from exc
    parsed = parse_boundary_protocol(content)
    if parsed is None:
        raise SubmitError(
            f"toolkit script {pinned} is missing a '# boundary-protocol: b<N>' header",
            exit_code=1,
        )
    return parsed


def display_role(role: str) -> str:
    """Short column label for a resolved path role."""
    return _ROLE_DISPLAY.get(role, role)


def resolve_target_paths(
    spec: JobSpec,
    *,
    ssh_runner: Runner = default_runner,
) -> dict[str, Any]:
    """Resolve all job paths inside the target execution host's environment."""
    effective_workdir = spec.workdir
    workdir_source = f"--workdir {spec.workdir!r}" if spec.workdir else None
    if effective_workdir is None and spec.campaign:
        host_entry = None
        try:
            host_entry = hosts.resolve_host(spec.host_name) if spec.host_name else hosts.find_host(spec.host)
        except hosts.HostError:
            host_entry = None
        if host_entry is not None:
            effective_workdir = hosts.work_dir(host_entry, spec.campaign)
            shown = hosts.display_work_dir(host_entry, spec.campaign)
        else:
            effective_workdir = f"$HOME/work/{spec.campaign}"
            shown = f"~/work/{spec.campaign}"
        workdir_source = f"--campaign {spec.campaign!r} ({shown})"

    payload = {
        "workdir": effective_workdir,
        "workdir_source": workdir_source,
        "toolkit_root": spec.toolkit_root,
        "python": spec.python,
        "mkl_root": spec.mkl_root,
        "mkl_glob": spec.mkl_glob,
        "check_mkl": spec.check_mkl,
        "binary": spec.binary,
        "ld_library_path": list(spec.ld_library_path),
        "inherit_ld_library_path": spec.inherit_ld_library_path,
        "profile": spec.profile,
        "record_dir": spec.record_dir,
        "link_preflight_config": spec.link_preflight_config,
        "arms": list(spec.arms),
        "vendor": spec.vendor,
        "env": [[k, v] for k, v in spec.env],
        "script": spec.script,
    }
    req_b64 = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
    code_b64 = base64.b64encode(_REMOTE_RESOLVE_SCRIPT.encode("utf-8")).decode("ascii")
    py_expr = _bash_expand_expr(spec.python or "python3")
    wd_expr = _bash_expand_expr(effective_workdir) if effective_workdir else "''"
    remote_cmd = (
        f"__ctk_req_py={py_expr}; "
        f"__ctk_wd={wd_expr}; "
        '__ctk_py=""; '
        'if [ -n "$__ctk_req_py" ]; then '
        'case "$__ctk_req_py" in '
        '*/*) '
        'if [ "${__ctk_req_py#/}" = "$__ctk_req_py" ] && [ -n "$__ctk_wd" ]; then '
        '__ctk_cand="$__ctk_wd/$__ctk_req_py"; '
        'else __ctk_cand="$__ctk_req_py"; fi; '
        'if [ -x "$__ctk_cand" ] && [ ! -d "$__ctk_cand" ]; then __ctk_py="$__ctk_cand"; fi ;; '
        '*) __ctk_py=$(command -v "$__ctk_req_py" 2>/dev/null || true) ;; '
        "esac; fi; "
        'if [ -z "$__ctk_py" ]; then __ctk_py=$(command -v python3 || command -v python || true); fi; '
        'if [ -z "$__ctk_py" ]; then '
        'echo "ERROR: no python3 or python found on target PATH for path resolution" >&2; exit 127; '
        "fi; "
        f'"$__ctk_py" -c \'import base64,sys; exec(base64.b64decode(sys.argv.pop(1)).decode("utf-8"))\' '
        f"{shlex.quote(code_b64)} {shlex.quote(req_b64)}"
    )
    cmd = _remote_shell_cmd(spec, remote_cmd)
    res = ssh_runner(cmd)
    target_label = spec.host or "local host"
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or f"exit {res.returncode}").strip()
        raise SubmitError(
            f"failed to resolve job paths on {target_label}: {detail}",
            exit_code=1,
        )
    try:
        data = json.loads(res.stdout)
    except json.JSONDecodeError as exc:
        raise SubmitError(
            f"invalid JSON from target path resolution on {target_label}: {exc}",
            exit_code=1,
        ) from exc
    if not isinstance(data, dict):
        raise SubmitError(
            f"unexpected path resolution payload from {target_label}: expected JSON object",
            exit_code=1,
        )
    errors = data.get("errors") or []
    if errors:
        first = errors[0]
        msg = first.get("message") or f"failed to resolve {first.get('role')} ({first.get('source')})"
        raise SubmitError(f"path resolution failed on {target_label}: {msg}", exit_code=1)
    entries = [
        ResolvedPath(
            role=str(item["role"]),
            path=str(item["path"]),
            source=str(item["source"]),
            raw=item.get("raw"),
        )
        for item in (data.get("resolved") or [])
    ]
    data["entries"] = entries
    return data


def verify_target_paths(
    spec: JobSpec,
    entries: Sequence[ResolvedPath],
    *,
    ssh_runner: Runner = default_runner,
) -> list[str]:
    """Verify every unique resolved path once on the target host via ``test -e``.

    Raises ``SubmitError`` at once on the first missing path (no partial OK),
    naming both the path and every resolution source that produced it.
    """
    grouped: dict[str, list[ResolvedPath]] = {}
    for entry in entries:
        grouped.setdefault(entry.path, []).append(entry)

    target_label = spec.host or "local host"
    verified: list[str] = []
    for path, items in grouped.items():
        cmd = build_test_e_cmd(spec, path)
        res = ssh_runner(cmd)
        if res.returncode == 0:
            verified.append(path)
            continue
        roles = ", ".join(dict.fromkeys(display_role(item.role) for item in items))
        sources = "; ".join(dict.fromkeys(item.source for item in items))
        if spec.host and res.returncode == 255:
            detail = (res.stderr or res.stdout or "ssh connection failed").strip()
            raise SubmitError(
                f"ssh verification failed on {target_label} while checking {roles} path {path!r} "
                f"(resolved from {sources}): {detail}",
                exit_code=1,
            )
        first_role = display_role(items[0].role)
        raise SubmitError(
            f"[resolve] {first_role:<8} {path}  MISSING (from {sources})\n"
            f"missing {roles} path on {target_label}: {path} (resolved from {sources})",
            exit_code=1,
        )
    return verified


def _resolve_pinned_target(spec: JobSpec, resolved: dict[str, Any]) -> tuple[str, str]:
    checkout = (
        resolved.get("protocol_checkout")
        or resolved.get("workdir")
        or resolved.get("cwd")
        or spec.workdir
    )
    pinned_path = resolved.get("pinned_script")
    if not pinned_path:
        if checkout:
            pinned_path = posixpath.normpath(posixpath.join(checkout, DEFAULT_PINNED_SCRIPT_RELPATH))
        else:
            pinned_path = DEFAULT_PINNED_SCRIPT_RELPATH
    if not checkout:
        checkout = posixpath.dirname(posixpath.dirname(posixpath.dirname(pinned_path))) or "."
    return str(checkout), str(pinned_path)


def verify_boundary_protocol(
    spec: JobSpec,
    resolved: dict[str, Any],
    *,
    ssh_runner: Runner = default_runner,
    toolkit_root: pathlib.Path | None = None,
    defer_state: bool = False,
) -> dict[str, Any]:
    """Read the target checkout's ``benchmarks/scripts/pinned.sh`` on the target host and verify its header.

    Compares the target script's ``# boundary-protocol: b<N>`` header against the
    toolkit's own ``benchmarks/scripts/pinned.sh`` header. For a submission
    (``defer_state=False``) it fails closed on missing files, missing headers, or
    older protocol versions with ``record_run``'s message, naming both versions
    and the checkout path. A dry run passes ``defer_state=True``: the expected
    pre-record state may still be stale (the recording step owns the check), so
    a protocol mismatch is returned as a deferred result instead of failing the
    dry run before ``sbatch``. An unreachable target or failed read still fails.
    """
    req_label, req_num = toolkit_boundary_protocol(toolkit_root=toolkit_root)
    checkout, pinned_path = _resolve_pinned_target(spec, resolved)
    target_label = spec.host or "local host"
    base_msg = (
        f"{pinned_path}: requires boundary protocol {req_label}; "
        "update this script in its owning repository before measuring"
    )

    def defer(found: str, detail: str | None = None) -> dict[str, Any]:
        msg = f"{base_msg} (found {found}, required {req_label}; checkout {checkout})"
        if detail:
            msg += f"; read failed on {target_label}: {detail}"
        return {
            "ok": False,
            "deferred": True,
            "checkout": checkout,
            "path": pinned_path,
            "found": found,
            "required": req_label,
            "message": msg,
        }

    cmd = build_read_pinned_cmd(spec, pinned_path)
    res = ssh_runner(cmd)
    if spec.host and res.returncode == 255:
        detail = (res.stderr or res.stdout or "ssh connection failed").strip()
        raise SubmitError(
            f"ssh verification failed on {target_label} while reading boundary-protocol script "
            f"{pinned_path!r} (checkout {checkout}): {detail}",
            exit_code=1,
        )
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or f"exit {res.returncode}").strip()
        raise SubmitError(
            f"{base_msg} (found missing, required {req_label}; checkout {checkout}; "
            f"read failed on {target_label}: {detail})",
            exit_code=1,
        )

    parsed = parse_boundary_protocol(res.stdout)
    if parsed is None:
        if defer_state:
            return defer("missing")
        raise SubmitError(
            f"{base_msg} (found missing, required {req_label}; checkout {checkout})",
            exit_code=1,
        )
    found_label, found_num = parsed
    if found_num < req_num:
        if defer_state:
            return defer(found_label)
        raise SubmitError(
            f"{base_msg} (found {found_label}, required {req_label}; checkout {checkout})",
            exit_code=1,
        )
    return {
        "ok": True,
        "deferred": False,
        "checkout": checkout,
        "path": pinned_path,
        "found": found_label,
        "required": req_label,
    }


def _extract_link_failures(text: str) -> list[str]:
    missing = [m.group(1).strip() for m in _MISSING_LINK_RE.finditer(text)]
    if missing:
        return list(dict.fromkeys(missing))
    arms = [m.group(1).strip() for m in _FAIL_ARM_RE.finditer(text)]
    if arms:
        return [f"arm {a}" for a in dict.fromkeys(arms)]
    return []


def _job_export_env(spec: JobSpec, resolved: dict[str, Any] | None) -> dict[str, str]:
    """Build the canonical environment overrides shared by link preflight and ``sbatch --export``."""
    toolkit_root = (resolved or {}).get("toolkit_root") if resolved else spec.toolkit_root
    mkl_root = (resolved or {}).get("mkl_root") if resolved else spec.mkl_root
    ld_dirs = list((resolved or {}).get("ld_library_path") or []) if resolved else list(spec.ld_library_path)
    env_overrides = dict((resolved or {}).get("env_overrides") or {}) if resolved else dict(spec.env)

    export_kv: dict[str, str] = {}
    if toolkit_root:
        if "PYTHONPATH" in env_overrides and env_overrides["PYTHONPATH"]:
            py_parts = list(dict.fromkeys([toolkit_root, *[p for p in env_overrides["PYTHONPATH"].split(":") if p]]))
            export_kv["PYTHONPATH"] = ":".join(py_parts)
        else:
            export_kv["PYTHONPATH"] = toolkit_root
    if mkl_root and "MKLROOT" not in env_overrides:
        export_kv["MKLROOT"] = mkl_root
    if ld_dirs:
        export_kv["LD_LIBRARY_PATH"] = ":".join(dict.fromkeys(ld_dirs))
    for k, v in env_overrides.items():
        if k == "LD_LIBRARY_PATH" and ld_dirs:
            continue
        if k == "PYTHONPATH" and toolkit_root:
            continue
        export_kv[k] = v
    verdict = (resolved or {}).get("rehearsal") if resolved else None
    reason = ((verdict or {}).get("override_reason") or "").strip()
    if reason:
        record = (verdict or {}).get("record") or {}
        host = record.get("host") or {}
        export_kv[rehearsal.OVERRIDE_ENV] = rehearsal.encode_override({
            "reason": reason,
            "record_path": (verdict or {}).get("record_path"),
            "record_host": host.get("hostname"),
            "record_time": record.get("recorded_at"),
        })
    if spec.job_class:
        export_kv["CAMPAIGN_JOB_CLASS"] = parse_job_class(spec.job_class)
    allowed = {str(item).strip() for item in spec.after_foreign if str(item).strip()}
    foreign_reason = (spec.foreign_reason or "").strip()
    foreign_records = [
        {"job": job_id, "reason": foreign_reason}
        for job_id in dict.fromkeys(dependency_job_ids(spec.dependency))
        if job_id in allowed and foreign_reason
    ]
    if foreign_records:
        export_kv["CAMPAIGN_AFTER_FOREIGN"] = base64.b64encode(
            json.dumps(foreign_records).encode("utf-8")).decode("ascii")
    return export_kv


def verify_binary_dependencies(
    spec: JobSpec, resolved: dict[str, Any], *, ssh_runner: Runner,
) -> None:
    """Check the actual benchmark, not just the optional build-probe executables."""
    entries = {entry.role: entry.path for entry in resolved["entries"]}
    binary = entries.get("binary")
    if not binary:
        raise SubmitError(
            f"no benchmark binary configured for dependency/link preflight on {spec.host or 'local host'} "
            "(pass --binary or set binary in the repository config)",
            exit_code=2,
        )
    statements = []
    if resolved.get("workdir"):
        statements.append(f"cd {shlex.quote(resolved['workdir'])}")
    statements.extend(f"export {k}={shlex.quote(v)}" for k, v in _job_export_env(spec, resolved).items())
    quoted = shlex.quote(binary)
    version_probe = f"timeout --kill-after=2s 10s {quoted} --version </dev/null"
    info_probe = f"timeout --kill-after=2s 10s {quoted} info </dev/null"
    # A benchmark that predates `--version` (it implements only its own subcommands)
    # rejects it the way an unknown flag is rejected: exit 2 plus a usage/unrecognized-
    # argument marker. That pair is the only case that falls back to `info`. A supported
    # `--version` that fails (any other status, or exit 2 without such a marker), a
    # missing binary (127), a permission error (126) and a timeout (124/137) stay fatal.
    probe = (
        "probe_status=0; "
        f"probe_out=$({version_probe} 2>&1) || probe_status=$?; "
        'if [ "$probe_status" -ne 0 ]; then '
        'if [ "$probe_status" -eq 2 ] && printf \'%s\' "$probe_out" '
        "| grep -Eqi 'unrecognized|unexpected|unknown|usage|invalid'; then "
        f"info_out=$({info_probe} 2>&1) || "
        '{ printf \'%s\\n\' "$probe_out" "$info_out" >&2; exit 1; }; '
        'else printf \'%s\\n\' "$probe_out" >&2; exit 1; fi; fi'
    )
    statements.extend([
        f"links=$(LC_ALL=C ldd {quoted} 2>&1) || {{ printf '%s\\n' \"$links\" >&2; exit 1; }}",
        "if [[ $links =~ '=>'[[:space:]]+'not found' ]]; then printf '%s\\n' \"$links\" >&2; exit 1; fi",
        shlex.join([entries.get("python", spec.python), "-c", "import sys; print(sys.version)"]),
        "{ " + probe + "; }",
    ])
    result = ssh_runner(_remote_shell_cmd(spec, " && ".join(statements)))
    if result.returncode:
        detail = "\n".join(part.strip() for part in (result.stderr, result.stdout) if part.strip())
        raise SubmitError(
            f"benchmark dependency/version check failed for {binary} on {spec.host or 'local host'}: "
            f"{detail or f'exit {result.returncode}'}"
        )


def run_remote_link_preflight(
    spec: JobSpec,
    resolved: dict[str, Any],
    *,
    ssh_runner: Runner = default_runner,
) -> dict[str, Any]:
    """Run ``campaign_toolkit.link_preflight`` on the target host using resolved paths."""
    lp_config = resolved.get("link_preflight_config")
    target_label = spec.host or "local host"
    if not lp_config:
        if spec.require_link_preflight or spec.arms or spec.vendor:
            raise SubmitError(
                f"link preflight required on {target_label}, but no {DEFAULT_LINK_PREFLIGHT_RELPATH} "
                "was found (pass --link-preflight-config PATH)",
                exit_code=1,
            )
        return {"ran": False, "ok": True, "text": "", "arms": [], "missing_count": 0}

    entries: list[ResolvedPath] = resolved.get("entries") or []
    py_entry = next((e for e in entries if e.role == "python"), None)
    python_bin = py_entry.path if py_entry else spec.python
    workdir = resolved.get("workdir")

    export_kv = _job_export_env(spec, resolved)
    export_parts = [f"export {k}={shlex.quote(v)}" for k, v in export_kv.items()]

    argv = [python_bin, "-m", "campaign_toolkit.link_preflight", "--config", lp_config]
    arms = list(spec.arms)
    if not arms and spec.vendor:
        resolved_arms = resolved.get("selected_arms")
        arms = list(resolved_arms) if resolved_arms else [spec.vendor]
    for arm in arms:
        argv += ["--arm", arm]
    if spec.profile:
        argv += ["--profile", spec.profile]

    stmts: list[str] = []
    if workdir:
        stmts.append(f"cd {shlex.quote(workdir)}")
    stmts.extend(export_parts)
    stmts.append(shlex.join(argv))
    remote_script = " && ".join(stmts)
    cmd = _remote_shell_cmd(spec, remote_script)
    res = ssh_runner(cmd)
    combined = "\n".join(part for part in (res.stdout.strip(), res.stderr.strip()) if part)
    if res.returncode != 0:
        failures = _extract_link_failures(combined)
        missing_n = len(failures) if failures else 1
        summary = "; ".join(failures) if failures else (
            combined.splitlines()[-1].strip() if combined else f"exit {res.returncode}"
        )
        detail_block = f"\n{combined}" if combined else ""
        raise SubmitError(
            f"[link] preflight FAIL ({missing_n} missing): {summary}{detail_block}",
            exit_code=1,
        )
    return {"ran": True, "ok": True, "text": combined, "arms": arms, "config": lp_config, "missing_count": 0}


def build_sbatch_argv(
    spec: JobSpec,
    resolved: dict[str, Any] | None = None,
    *,
    now: datetime.datetime | None = None,
) -> list[str]:
    """Assemble the exact ``sbatch`` argv that will be printed (dry-run) or submitted."""
    if not spec.script and not spec.wrap:
        raise SubmitError("either a batch script (--script / positional script) or --wrap is required", exit_code=2)
    if spec.script and spec.wrap:
        raise SubmitError("--script and --wrap are mutually exclusive", exit_code=2)

    job_class = parse_job_class(spec.job_class)
    settings = slurm_settings((resolved or {}).get("profile_data"))
    nice = class_nice(job_class, spec.time, settings)
    begin = class_begin(job_class, settings, now=now)
    partition = partition_for_time(spec.time, spec.partition)

    entries: list[ResolvedPath] = (resolved or {}).get("entries") or []
    workdir = (resolved or {}).get("workdir") if resolved else spec.workdir
    script_entry = next((e for e in entries if e.role == "script"), None)
    script_path = script_entry.path if script_entry else spec.script

    base_name = spec.job_name
    if not base_name:
        base_name = posixpath.basename(script_path) if script_path else "job"
    argv: list[str] = [spec.sbatch_bin]
    if spec.parsable:
        argv.append("--parsable")
    if partition is not None:
        argv.append(f"--partition={partition}")
    argv.append(f"--time={spec.time}")
    argv.append(f"--nice={nice}")
    if begin is not None:
        argv.append(f"--begin={begin}")
    argv.append(f"--job-name={class_job_name(job_class, base_name)}")
    if spec.dependency:
        argv.append(f"--dependency={spec.dependency}")
    if workdir:
        argv.append(f"--chdir={workdir}")
    if spec.nodes is not None:
        argv.append(f"--nodes={spec.nodes}")
    if spec.ntasks is not None:
        argv.append(f"--ntasks={spec.ntasks}")
    if spec.cpus_per_task is not None:
        argv.append(f"--cpus-per-task={spec.cpus_per_task}")
    if spec.gres:
        argv.append(f"--gres={spec.gres}")
    if spec.mem:
        argv.append(f"--mem={spec.mem}")
    if spec.exclusive:
        argv.append("--exclusive")
    if spec.output:
        argv.append(f"--output={spec.output}")
    if spec.error:
        argv.append(f"--error={spec.error}")

    export_kv = _job_export_env(spec, resolved)

    for k, v in export_kv.items():
        if "," in v:
            raise SubmitError(
                f"exported environment variable {k} contains a comma ({v!r}), "
                "which Slurm --export cannot represent safely",
                exit_code=2,
            )

    if spec.export:
        export_str = spec.export
        if export_kv:
            extra = ",".join(f"{k}={v}" for k, v in export_kv.items())
            export_str = f"{export_str},{extra}"
        argv.append(f"--export={export_str}")
    elif export_kv:
        extra = ",".join(f"{k}={v}" for k, v in export_kv.items())
        argv.append(f"--export=ALL,{extra}")

    argv.extend(spec.sbatch_args)

    if spec.wrap:
        argv.append(f"--wrap={spec.wrap}")
    else:
        assert script_path is not None
        argv.append(script_path)
        argv.extend(spec.script_args)
    return argv


def format_sbatch_line(argv: Sequence[str]) -> str:
    """Format an ``sbatch`` argv into the exact shell command line."""
    return shlex.join(argv)


def _sbatch_exec_argv(sbatch_argv: Sequence[str], export_kv: dict[str, str]) -> list[str]:
    """Wrap ``sbatch_argv`` with ``env K=V ...`` so ``sbatch`` itself runs with canonical overrides.

    Slurm's ``--export=ALL,K=V`` gives variables already present in the submitting
    shell precedence over the ``K=V`` entries listed after ``ALL``. Setting the
    canonical overrides in ``sbatch``'s own execution environment guarantees the
    submitted job receives the resolved values (preserving parity with link
    preflight and ``inherit_ld_library_path=False``) even when the submitting
    shell carries conflicting inherited values.
    """
    if not export_kv:
        return list(sbatch_argv)
    return ["env", *(f"{k}={v}" for k, v in export_kv.items()), *sbatch_argv]


def format_dry_run_report(
    spec: JobSpec,
    entries: Sequence[ResolvedPath],
    verified_paths: Sequence[str],
    link_result: dict[str, Any],
    sbatch_argv: Sequence[str],
    *,
    boundary_protocol: dict[str, Any] | None = None,
    include_dry_footer: bool = True,
) -> str:
    """Format the dry-run report matching the owner acceptance output shape."""
    width = max((len(e.path) for e in entries), default=0)
    lines: list[str] = []
    for entry in entries:
        role_label = display_role(entry.role)
        lines.append(f"[resolve] {role_label:<9} {entry.path:<{width}}  ok")

    target_tag = f"ssh {spec.host}" if spec.host else "local"
    count = len(verified_paths)
    noun = "path" if count == 1 else "paths"
    lines.append(f"[{target_tag}] existence: all {count} {noun} present")

    if boundary_protocol is not None:
        if boundary_protocol.get("deferred"):
            lines.append(
                f"[protocol] {boundary_protocol['path']}  "
                f"{boundary_protocol['found']} (required {boundary_protocol['required']})  "
                "deferred to record time"
            )
        else:
            lines.append(
                f"[protocol] {boundary_protocol['path']}  "
                f"{boundary_protocol['found']} (required {boundary_protocol['required']})  ok"
            )

    if link_result.get("ran"):
        lp_text = (link_result.get("text") or "").strip()
        if lp_text:
            for lp_line in lp_text.splitlines():
                lines.append(f"[link] {lp_line}")
        lines.append(f"[link] preflight PASS ({link_result.get('missing_count', 0)} missing)")
    else:
        lines.append("[link] preflight skipped (no link-preflight.yaml declared)")

    lines.append(f"[would submit] {format_sbatch_line(sbatch_argv)}")
    if include_dry_footer:
        lines.append("[dry run] nothing submitted — re-run with --submit to enqueue.")
    return "\n".join(lines)


def _rehearsal_job_specs(spec: JobSpec, declared: dict[str, Any] | None = None) -> list[JobSpec]:
    """One short `record_run --rehearse-only` job per requested suite and arm."""
    if not spec.profile or not spec.suites:
        raise SubmitError("--rehearsal-job requires --profile and --suite", exit_code=2)
    declared = declared if isinstance(declared, dict) else {}
    named_arms = list(dict.fromkeys([
        *spec.arms,
        *([spec.vendor] if spec.vendor else []),
    ]))
    specs = []
    suites = list(dict.fromkeys(spec.suites))
    for suite in suites:
        info = declared.get(suite) if isinstance(declared.get(suite), dict) else {}
        if named_arms:
            arms = named_arms
        elif "arms" in info:
            declared_arms = info.get("arms")
            arms = list(declared_arms) if isinstance(declared_arms, list) and declared_arms else [None]
        else:
            raise SubmitError(
                f"--rehearsal-job cannot read the suite declaration for {suite!r}; "
                "name the arm with --arm or fix the suite on the target host", exit_code=1)
        arm_kinds = info.get("arm_kinds") if isinstance(info.get("arm_kinds"), dict) else {}
        for arm in arms:
            argv = [spec.profile, suite]
            if arm:
                kind = arm_kinds.get(arm)
                if kind == "collector":
                    if not spec.external_provider_json:
                        raise SubmitError(
                            f"--rehearsal-job cannot rehearse collector arm {arm!r} without "
                            "--external-provider-json (the recorder needs the collector's provider identity)",
                            exit_code=2)
                    argv += ["--collector", arm]
                elif kind == "vendor":
                    argv += ["--vendor", arm]
                else:
                    raise SubmitError(
                        f"--rehearsal-job cannot determine the kind of arm {arm!r} in suite {suite!r}; "
                        "refusing to guess between --vendor and --collector", exit_code=2)
            if spec.external_provider_json:
                argv += ["--external-provider-json", spec.external_provider_json]
            wrap = "exec " + shlex.join([spec.python, "-m", "campaign_toolkit.record_run", *argv,
                                         "--rehearse-only"])
            name = spec.job_name or ""
            if len(suites) > 1:
                name = f"{name or 'job'}-{suite}"
            if len(arms) > 1 and arm:
                name = f"{name or 'job'}-{arm}"
            specs.append(dataclasses.replace(
                spec, dependency=None, after_foreign=(), foreign_reason=None,
                wrap=wrap, script=None, script_args=(), parsable=True,
                time="00:15:00", job_name=(f"{name}-rehearsal" if name else "rehearsal"),
                rehearsal_job=False, rehearsal_override=None,
            ))
    return specs


def _check_target_hostname(spec: JobSpec, resolved: dict[str, Any]) -> None:
    """Check the target hostname against the bench host table once per preflight.

    A route-only specification (``--ssh-route`` or config ``ssh_route``) is matched
    against the table's routes with ``find_host``; a route that names no table host
    cannot be checked.
    """
    try:
        host_entry = hosts.resolve_host(spec.host_name) if spec.host_name else hosts.find_host(spec.host)
    except hosts.HostError:
        host_entry = None
    if host_entry is None:
        return
    try:
        hosts.check_hostname(host_entry, resolved.get("hostname"))
    except hosts.HostError as exc:
        raise SubmitError(f"target host check failed: {exc}", exit_code=1) from exc


def preflight_submit(
    spec: JobSpec,
    *,
    is_submit: bool,
    ssh_runner: Runner = default_runner,
    require_rehearsal: bool = True,
    check_rehearsal_head: bool = False,
    require_binary: bool = True,
) -> dict[str, Any]:
    """Run target-host preflight checks once for a job or managed chain."""
    resolved = resolve_target_paths(spec, ssh_runner=ssh_runner)
    _check_target_hostname(spec, resolved)
    entries: list[ResolvedPath] = resolved["entries"]
    verified = verify_target_paths(spec, entries, ssh_runner=ssh_runner)
    verify_script_directives(spec, resolved, ssh_runner=ssh_runner)
    protocol_result = verify_boundary_protocol(
        spec, resolved, ssh_runner=ssh_runner, defer_state=not is_submit,
    )
    saved_details: dict[str, Any] = {}
    saved_lines = check_saved_runs(spec, resolved, ssh_runner=ssh_runner, details=saved_details)
    if spec.rev and (spec.rehearsal_job or check_rehearsal_head):
        head = saved_details.get("head")
        if not head:
            raise SubmitError(
                f"--rehearsal-job cannot rehearse --rev {spec.rev}: cannot read HEAD of the target "
                "library checkout", exit_code=1)
        if not rehearsal.same_commit(spec.rev, head):
            raise SubmitError(
                f"--rehearsal-job cannot rehearse --rev {spec.rev}: the target library checkout is at "
                f"{head}; record_run rehearses the checkout's HEAD", exit_code=1)
    rehearsal_result = None
    if require_rehearsal and not spec.rehearsal_job:
        rehearsal_result = check_rehearsal(spec, resolved, ssh_runner=ssh_runner)
        resolved["rehearsal"] = rehearsal_result
    elif (spec.rehearsal_override or "").strip():
        resolved["rehearsal"] = {"override_reason": spec.rehearsal_override.strip(),
                                  "record": None, "record_path": None}
    if require_binary or any(e.role == "binary" for e in entries) or spec.binary:
        verify_binary_dependencies(spec, resolved, ssh_runner=ssh_runner)
    link_result = run_remote_link_preflight(spec, resolved, ssh_runner=ssh_runner)
    return {
        "resolved": resolved,
        "entries": entries,
        "verified": verified,
        "protocol_result": protocol_result,
        "saved_details": saved_details,
        "saved_lines": saved_lines,
        "rehearsal_result": rehearsal_result,
        "link_result": link_result,
    }


def run_submit(
    spec: JobSpec,
    *,
    submit: bool = False,
    dry_run: bool | None = None,
    ssh_runner: Runner = default_runner,
    sbatch_runner: Runner = default_runner,
    wait: bool = False,
    require_rehearsal: bool = True,
    check_rehearsal_head: bool = False,
    require_binary: bool = True,
    preflight: dict[str, Any] | None = None,
    known_chain_ids: Sequence[str] = (),
    now: datetime.datetime | None = None,
) -> dict[str, Any]:
    """Run the mandatory target-host dry-run preflight, and submit only when ``submit=True``.

    By default (plain call, ``submit=False``), this performs a dry run and never
    invokes ``sbatch_runner``. Passing ``dry_run=True`` is equivalent to
    ``submit=False``; passing ``dry_run=False`` without ``submit`` is accepted
    only for explicit callers (and ``dry_run=True`` with ``submit=True`` is
    refused).
    """
    if dry_run is True and submit:
        raise SubmitError("--dry-run and --submit are mutually exclusive", exit_code=2)
    is_submit = submit if dry_run is None else (not dry_run)

    # Validate time, class, caller options and payload up front before touching remote hosts.
    parse_slurm_time(spec.time)
    job_class = parse_job_class(spec.job_class)
    validate_caller_sbatch_args(spec)
    foreign_records = validate_dependencies(spec, known_chain_ids)
    if not spec.script and not spec.wrap:
        raise SubmitError("either a batch script (--script / positional script) or --wrap is required", exit_code=2)
    if spec.script and spec.wrap:
        raise SubmitError("--script and --wrap are mutually exclusive", exit_code=2)
    if spec.rehearsal_override is not None and not spec.rehearsal_override.strip():
        raise SubmitError("a rehearsal override requires a written reason", exit_code=2)

    # Production submission only proceeds after the full dry-run preflight passes.
    if preflight is None:
        pf = preflight_submit(
            spec,
            is_submit=is_submit,
            ssh_runner=ssh_runner,
            require_rehearsal=require_rehearsal,
            check_rehearsal_head=check_rehearsal_head,
            require_binary=require_binary,
        )
    else:
        pf = preflight
        verify_script_directives(spec, pf["resolved"], ssh_runner=ssh_runner)
    resolved = pf["resolved"]
    entries = pf["entries"]
    verified = pf["verified"]
    protocol_result = pf["protocol_result"]
    saved_lines = pf["saved_lines"]
    rehearsal_result = pf["rehearsal_result"]
    link_result = pf["link_result"]
    pending_rehearsal_line = None
    if spec.rehearsal_job:
        rehearsal_specs = _rehearsal_job_specs(
            spec, rehearsal_declarations(spec, resolved, ssh_runner=ssh_runner))
        if is_submit:
            rehearsal_ids = []
            for rehearsal_spec in rehearsal_specs:
                submitted = run_submit(
                    rehearsal_spec, submit=True, ssh_runner=ssh_runner, sbatch_runner=sbatch_runner,
                    wait=False, require_rehearsal=False,
                )
                rehearsal_job_id = submitted.get("job_id") or ""
                if not re.fullmatch(r"[1-9][0-9]*", rehearsal_job_id):
                    raise SubmitError(f"rehearsal job submission returned no job id: {rehearsal_job_id!r}")
                rehearsal_ids.append(rehearsal_job_id)
            dependency = "afterok:" + ":".join(rehearsal_ids)
            spec = dataclasses.replace(
                spec, dependency=f"{spec.dependency},{dependency}" if spec.dependency else dependency,
                rehearsal_job=False,
            )
            if len(rehearsal_ids) == 1:
                pending_rehearsal_line = (
                    f"[rehearsal] job {rehearsal_ids[0]} submitted; "
                    f"this job depends afterok:{rehearsal_ids[0]}"
                )
            else:
                pending_rehearsal_line = (
                    f"[rehearsal] jobs {', '.join(rehearsal_ids)} submitted; "
                    f"this job depends {dependency}"
                )
            require_rehearsal = False
        else:
            pending_rehearsal_line = "[rehearsal] a rehearsal job will be submitted first (--rehearsal-job)"
            require_rehearsal = False
    rehearsal_lines = list((rehearsal_result or {}).get("lines") or [])
    if pending_rehearsal_line:
        rehearsal_lines.insert(0, pending_rehearsal_line)
    export_kv = _job_export_env(spec, resolved)
    sbatch_argv = build_sbatch_argv(spec, resolved=resolved, now=now)
    if wait:
        sbatch_argv[1:1] = ["--wait", "--kill-on-invalid-dep=yes"]
    elif spec.dependency:
        for index, arg in enumerate(sbatch_argv):
            if arg.startswith("--time="):
                sbatch_argv.insert(index + 1, "--kill-on-invalid-dep=yes")
                break
        else:
            sbatch_argv.insert(1, "--kill-on-invalid-dep=yes")
    sbatch_exec_argv = _sbatch_exec_argv(sbatch_argv, export_kv)
    sbatch_line = format_sbatch_line(sbatch_exec_argv)
    report = format_dry_run_report(
        spec,
        entries,
        verified,
        link_result,
        sbatch_exec_argv,
        boundary_protocol=protocol_result,
        include_dry_footer=not is_submit,
    )
    foreign_lines = [f"[foreign] after {item['job']}: {item['reason']}" for item in foreign_records]
    report = "\n".join([*saved_lines, *rehearsal_lines, *foreign_lines, report])

    if not is_submit:
        return {
            "dry_run": True,
            "submitted": False,
            "host": spec.host,
            "resolved": [dataclasses.asdict(e) for e in entries],
            "verified_paths": verified,
            "boundary_protocol": protocol_result,
            "link_preflight": link_result,
            "rehearsal": rehearsal_result,
            "job_class": job_class,
            "foreign_dependencies": foreign_records,
            "sbatch_argv": sbatch_argv,
            "sbatch_exec_argv": sbatch_exec_argv,
            "sbatch_line": sbatch_line,
            "text": report,
        }

    resolved_workdir = resolved.get("workdir")
    if spec.host:
        sbatch_exec_line = format_sbatch_line(sbatch_exec_argv)
        remote_cmd = (
            f"cd {shlex.quote(resolved_workdir)} && {sbatch_exec_line}" if resolved_workdir else sbatch_exec_line
        )
        cmd = _remote_shell_cmd(spec, remote_cmd)
    else:
        cmd = sbatch_exec_argv
    res = sbatch_runner(cmd)
    job_id = res.stdout.strip()
    if (wait and not re.fullmatch(r"[1-9][0-9]*", job_id)) or (not wait and res.returncode != 0):
        detail = (res.stderr or res.stdout or f"exit {res.returncode}").strip()
        raise SubmitError(f"sbatch submission failed: {detail}", exit_code=res.returncode or 1)
    submit_line = f"[submitted] {job_id}" if job_id else f"[submitted] {sbatch_line}"
    return {
        "dry_run": False,
        "submitted": True,
        "host": spec.host,
        "resolved": [dataclasses.asdict(e) for e in entries],
        "verified_paths": verified,
        "boundary_protocol": protocol_result,
        "link_preflight": link_result,
        "rehearsal": rehearsal_result,
        "job_class": job_class,
        "foreign_dependencies": foreign_records,
        "sbatch_argv": sbatch_argv,
        "sbatch_exec_argv": sbatch_exec_argv,
        "sbatch_line": sbatch_line,
        "job_id": job_id,
        "returncode": res.returncode,
        "stdout": res.stdout,
        "stderr": res.stderr,
        "text": f"{report}\n{submit_line}",
    }


def _parse_env_pairs(items: Sequence[str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for raw in items:
        if "=" not in raw:
            raise SubmitError(f"invalid --env {raw!r}: expected KEY=VALUE", exit_code=2)
        k, _, v = raw.partition("=")
        k = k.strip()
        if not k or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
            raise SubmitError(f"invalid --env key {k!r}", exit_code=2)
        out.append((k, v))
    return out


def load_config_file(path: str | pathlib.Path) -> dict[str, Any]:
    """Load an optional YAML job submission configuration."""
    p = pathlib.Path(path)
    if not p.is_file():
        raise SubmitError(f"submission config not found: {p}", exit_code=2)
    try:
        data = yaml.safe_load(p.read_text())
    except yaml.YAMLError as exc:
        raise SubmitError(f"invalid YAML in {p}: {exc}", exit_code=2) from exc
    if not isinstance(data, dict):
        raise SubmitError(f"submission config {p} must be a YAML mapping", exit_code=2)
    return data


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(v) for v in value]
    raise SubmitError(f"expected string or list in submission config, got {type(value).__name__}", exit_code=2)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="campaign-submit",
        description="Slurm measurement job preflight and submission runner (dry-run by default; pass --submit to enqueue).",
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true",
                      help="run target-host preflight and print the sbatch line without submitting (default)")
    mode.add_argument("--submit", action="store_true",
                      help="submit via sbatch after the full target-host dry-run preflight passes")
    ap.add_argument("--campaign", default=None,
                    help="campaign directory name under ~/work/<campaign>/ on the measuring host")
    ap.add_argument("--config", default=None,
                    help="optional YAML job/route config (CLI flags override config values)")
    ap.add_argument("--host", dest="host", default=None,
                    help="bench host short name from campaign_toolkit/hosts.yaml (default: evo2); "
                         "pass --local for local execution")
    ap.add_argument("--ssh-route", dest="ssh_route", default=None,
                    help="target SSH route override (e.g. evo2_vpn); overrides the host table route")
    ap.add_argument("--local", action="store_true",
                    help="run locally without SSH (overrides --host and repository config route)")
    ap.add_argument("--ssh-bin", default=None, help="ssh executable (default: ssh)")
    ap.add_argument("--ssh-identity", default=None,
                    help="optional SSH identity key path (-i PATH; env: CAMPAIGN_SUBMIT_SSH_KEY)")
    ap.add_argument("--ssh-option", action="append", default=[],
                    help="extra option passed to ssh (repeatable; -o BatchMode=yes is always enabled)")
    ap.add_argument("--workdir", "--chdir", dest="workdir", default=None,
                    help="job working directory on the target host (default: ~/work/<campaign>/ when --campaign is set)")
    ap.add_argument("--toolkit-root", default=None,
                    help="campaign-toolkit checkout on the target host (resolved in target env)")
    ap.add_argument("--python", default=None,
                    help="Python interpreter on the target host (default: python3)")
    ap.add_argument("--mkl-root", default=None,
                    help="MKL root on the target host (resolved in target env)")
    ap.add_argument("--mkl-glob", default=None,
                    help=f"target-host glob for MKL auto-resolution (default: {DEFAULT_MKL_GLOB})")
    ap.add_argument("--no-mkl", action="store_true",
                    help="skip MKL path resolution when the job does not use MKL")
    ap.add_argument("--binary", default=None,
                    help="benchmark binary on the target host (resolved in target env)")
    ap.add_argument("--ld-library-path", action="append", default=[],
                    help="LD_LIBRARY_PATH entry (or colon-separated list) on the target host (repeatable)")
    ap.add_argument("--inherit-ld-library-path", action="store_true",
                    help="also verify entries from the target host's inherited LD_LIBRARY_PATH")
    ap.add_argument("--profile", default=None,
                    help="hardware profile name or YAML/TOML path on the target host")
    ap.add_argument("--record-dir", default=None,
                    help="optional record/output directory under ~/work/<campaign>/ on the target host")
    ap.add_argument("--link-preflight-config", default=None,
                    help=f"link-preflight.yaml path on the target host (default: <workdir>/{DEFAULT_LINK_PREFLIGHT_RELPATH})")
    ap.add_argument("--arm", action="append", default=[],
                    help="link-preflight arm to check (repeatable)")
    ap.add_argument("--vendor", default=None,
                    help="vendor arm (e.g. mkl, aocl) used to select link-preflight arm")
    ap.add_argument("--external-provider-json", default=None, metavar="PATH",
                    help="target-host JSON list of external provider identities for any arm that "
                         "measures an external baseline (required for collector arms)")
    ap.add_argument("--require-link-preflight", action="store_true",
                    help="fail dry-run if no link-preflight.yaml is found on the target host")
    ap.add_argument("-t", "--time", default=None,
                    help=f"Slurm walltime limit (default: {DEFAULT_TIME}); <= {SHORT_JOB_MAX_SECONDS // 60}m omits --partition")
    ap.add_argument("-p", "--partition", default=None,
                    help=f"Slurm partition for jobs > {SHORT_JOB_MAX_SECONDS // 60}m (default: {DEFAULT_LONG_PARTITION}); omitted for <= {SHORT_JOB_MAX_SECONDS // 60}m")
    ap.add_argument("-J", "--job-name", default=None, help="Slurm --job-name")
    ap.add_argument("--class", dest="job_class", default=None, metavar="A|B|C",
                    help="job class A, B or C (required; sets the class prefix, nice value and C --begin)")
    ap.add_argument("--dependency", default=None, help="Slurm --dependency (use --chain for afterok/afterany)")
    ap.add_argument("--after-foreign", action="append", default=[], metavar="JOBID",
                    help="allow a dependency on this foreign job id (repeatable; requires --reason)")
    ap.add_argument("--reason", dest="foreign_reason", default=None, metavar="TEXT",
                    help="written reason for --after-foreign, stored with the submission/run")
    ap.add_argument("-N", "--nodes", type=int, default=None, help="Slurm --nodes")
    ap.add_argument("-n", "--ntasks", type=int, default=None, help="Slurm --ntasks")
    ap.add_argument("-c", "--cpus-per-task", type=int, default=None, help="Slurm --cpus-per-task")
    ap.add_argument("--gres", default=None, help="Slurm --gres (e.g. gpu:1)")
    ap.add_argument("--mem", default=None, help="Slurm --mem")
    ap.add_argument("--exclusive", action="store_true", default=None, help="Slurm --exclusive")
    ap.add_argument("-o", "--output", default=None, help="Slurm --output")
    ap.add_argument("-e", "--error", default=None, help="Slurm --error")
    ap.add_argument("--parsable", action="store_true", default=None, help="include --parsable in sbatch")
    ap.add_argument("--no-parsable", action="store_true", help="omit --parsable from sbatch")
    ap.add_argument("--export", default=None, help="Slurm --export base specification")
    ap.add_argument("--env", action="append", default=[],
                    help="KEY=VALUE environment variable exported to the job (repeatable)")
    ap.add_argument("--sbatch-bin", default=None, help="sbatch executable (default: sbatch)")
    ap.add_argument("--sbatch-arg", action="append", default=[],
                    help="additional raw sbatch argument (repeatable)")
    ap.add_argument("--script", default=None,
                    help="batch script path on the target host (mutually exclusive with --wrap)")
    ap.add_argument("--wrap", default=None,
                    help="command string for sbatch --wrap (mutually exclusive with --script)")
    ap.add_argument("--suite", action="append", default=[],
                    help="suite the job records (repeatable); used to find saved runs it would repeat")
    ap.add_argument("--threads", action="append", default=[],
                    help="thread rows the job records, comma separated (repeatable); same use")
    ap.add_argument("--remeasure", default=None, metavar="REASON",
                    help="measure again although matching measured rows are saved")
    ap.add_argument("--cell", action="append", default=[], metavar="SPEC",
                    help="exact cell the job records, as in record_run --cells (repeatable); same use")
    ap.add_argument("--rev", default=None,
                    help="library revision the job measures (default: HEAD of the target's library checkout)")
    ap.add_argument("--rehearsal-record", "--rehearsal", dest="rehearsal_record", default=None, metavar="PATH",
                    help="rehearsal record on the target host (default: search target/rehearsals/)")
    ap.add_argument("--rehearsal-override", "--override-rehearsal",
                    "--rehearsal-override-reason", "--override-rehearsal-reason",
                    dest="rehearsal_override", default=None, metavar="REASON",
                    help="submit despite a missing or stale rehearsal record, storing REASON with the run")
    ap.add_argument("--rehearsal-job", "--rehearse-job", dest="rehearsal_job", action="store_true",
                    help="submit a short record_run --rehearse-only job first; the first real job depends afterok on it")
    ap.add_argument("--json", action="store_true", help="print structured JSON result")
    ap.add_argument("positional", nargs="*",
                    help="optional batch script and/or arguments passed to the batch script (use -- before script args)")
    return ap


def spec_from_args(args: argparse.Namespace) -> JobSpec:
    """Merge optional YAML config with CLI flags into a ``JobSpec``.

    With no ``--config``, a repository's committed ``benchmarks/submit.yaml`` in the
    current directory is the default job/route config, so the measuring target is
    resolved from the repository rather than the calling host.
    """
    config_path = args.config
    if config_path is None:
        default_config = pathlib.Path.cwd() / "benchmarks" / "submit.yaml"
        if default_config.is_file():
            config_path = str(default_config)
    cfg = load_config_file(config_path) if config_path else {}

    def pick(cli_val: Any, key: str, default: Any = None) -> Any:
        if cli_val is not None:
            return cli_val
        if key in cfg and cfg[key] is not None:
            return cfg[key]
        return default

    job_class = parse_job_class(pick(args.job_class, "class"))
    after_foreign = _as_str_list(cfg.get("after_foreign")) + list(args.after_foreign)
    foreign_reason = pick(args.foreign_reason, "reason")

    env_list: list[tuple[str, str]] = []
    cfg_env = cfg.get("env")
    if isinstance(cfg_env, dict):
        env_list.extend(_parse_env_pairs([f"{k}={v}" for k, v in cfg_env.items()]))
    elif isinstance(cfg_env, list):
        env_list.extend(_parse_env_pairs([str(x) for x in cfg_env]))
    elif cfg_env is not None:
        raise SubmitError("config 'env' must be a mapping or list of KEY=VALUE strings", exit_code=2)
    env_list.extend(_parse_env_pairs(args.env))

    positional = list(args.positional or [])
    script = pick(args.script, "script")
    wrap = pick(args.wrap, "wrap")
    script_args = _as_str_list(cfg.get("script_args"))
    if positional:
        if script is None and wrap is None:
            script = positional[0]
            script_args = positional[1:]
        else:
            script_args = list(positional)

    ld_paths = _as_str_list(cfg.get("ld_library_path")) + list(args.ld_library_path)
    arms = _as_str_list(cfg.get("arms")) + list(args.arm)
    ssh_options = _as_str_list(cfg.get("ssh_options")) + list(args.ssh_option)
    sbatch_args = _as_str_list(cfg.get("sbatch_args")) + list(args.sbatch_arg)

    suites = _as_str_list(cfg.get("suite")) + _as_str_list(cfg.get("suites")) + list(args.suite)
    rows = args.threads or _as_str_list(cfg.get("threads"))
    try:
        threads = tuple(int(t) for item in rows for t in str(item).split(","))
    except ValueError as exc:
        raise SubmitError(f"invalid --threads {rows!r}: expected thread counts", exit_code=2) from exc

    campaign = pick(args.campaign, "campaign")
    host_entry = None
    host_name = None
    if args.local:
        host = None
    else:
        cli_route = args.ssh_route if args.ssh_route is not None and str(args.ssh_route).strip() else None
        cfg_route_raw = cfg.get("ssh_route")
        cfg_route = str(cfg_route_raw) if cfg_route_raw is not None and str(cfg_route_raw).strip() else None
        cfg_host = cfg.get("host")
        legacy_route = None
        cfg_host_entry = None
        if cfg_host is not None:
            try:
                cfg_host_entry = hosts.resolve_host(cfg_host)
            except hosts.HostError:
                cfg_host_entry = hosts.find_host(cfg_host)
                if cfg_host_entry is None:
                    legacy_route = str(cfg_host)
        if args.host is not None:
            try:
                host_entry = hosts.resolve_host(args.host)
            except hosts.HostError as exc:
                raise SubmitError(
                    f"{exc}; for an SSH route (for example evo2_vpn) pass --ssh-route <route>",
                    exit_code=2,
                ) from exc
        elif cli_route is not None:
            host_entry = hosts.find_host(cli_route) or cfg_host_entry
        elif cfg_route is not None:
            host_entry = hosts.find_host(cfg_route) or cfg_host_entry
        elif cfg_host is not None:
            host_entry = cfg_host_entry
        else:
            host_entry = hosts.default_host()
        # Route precedence: CLI --ssh-route > CLI --host > config ssh_route > config host > default.
        if cli_route is not None:
            host = cli_route
        elif args.host is not None:
            host = hosts.ssh_route(host_entry)
        elif cfg_route is not None:
            host = cfg_route
        elif host_entry is not None:
            host = hosts.ssh_route(host_entry)
        else:
            host = legacy_route
        if not host or not str(host).strip():
            raise SubmitError(
                "missing target SSH route (set ssh_route in benchmarks/submit.yaml or --config, "
                "pass --ssh-route, or use --local)",
                exit_code=2,
            )
        if host_entry is not None:
            host_name = host_entry.name

    ssh_identity = pick(
        args.ssh_identity,
        "ssh_identity",
        os.environ.get("CAMPAIGN_SUBMIT_SSH_KEY") or None,
    )
    exclusive = bool(args.exclusive) if args.exclusive is not None else bool(cfg.get("exclusive", False))
    if args.no_parsable:
        parsable = False
    elif args.parsable is not None:
        parsable = bool(args.parsable)
    else:
        parsable = bool(cfg.get("parsable", False))
    check_mkl = False if args.no_mkl else bool(cfg.get("check_mkl", True))

    profile = pick(args.profile, "profile")

    return JobSpec(
        campaign=campaign,
        host=host,
        host_name=host_name,
        ssh_bin=str(pick(args.ssh_bin, "ssh_bin", "ssh")),
        ssh_identity=ssh_identity,
        ssh_options=tuple(ssh_options),
        workdir=pick(args.workdir, "workdir"),
        toolkit_root=pick(args.toolkit_root, "toolkit_root"),
        python=str(pick(args.python, "python", "python3")),
        mkl_root=pick(args.mkl_root, "mkl_root"),
        mkl_glob=str(pick(args.mkl_glob, "mkl_glob", DEFAULT_MKL_GLOB)),
        check_mkl=check_mkl,
        binary=pick(args.binary, "binary"),
        ld_library_path=tuple(ld_paths),
        inherit_ld_library_path=bool(args.inherit_ld_library_path or cfg.get("inherit_ld_library_path", False)),
        profile=profile,
        record_dir=pick(args.record_dir, "record_dir"),
        link_preflight_config=pick(args.link_preflight_config, "link_preflight_config"),
        arms=tuple(arms),
        vendor=pick(args.vendor, "vendor"),
        external_provider_json=pick(args.external_provider_json, "external_provider_json"),
        require_link_preflight=bool(args.require_link_preflight or cfg.get("require_link_preflight", False)),
        time=str(pick(args.time, "time", DEFAULT_TIME)),
        partition=pick(args.partition, "partition"),
        job_name=pick(args.job_name, "job_name"),
        job_class=job_class,
        dependency=pick(args.dependency, "dependency"),
        after_foreign=tuple(after_foreign),
        foreign_reason=foreign_reason,
        nodes=pick(args.nodes, "nodes"),
        ntasks=pick(args.ntasks, "ntasks"),
        cpus_per_task=pick(args.cpus_per_task, "cpus_per_task"),
        gres=pick(args.gres, "gres"),
        mem=pick(args.mem, "mem"),
        exclusive=exclusive,
        output=pick(args.output, "output"),
        error=pick(args.error, "error"),
        parsable=parsable,
        export=pick(args.export, "export"),
        env=tuple(env_list),
        sbatch_bin=str(pick(args.sbatch_bin, "sbatch_bin", "sbatch")),
        sbatch_args=tuple(sbatch_args),
        script=script,
        script_args=tuple(script_args),
        wrap=wrap,
        suites=tuple(suites),
        threads=threads,
        remeasure=args.remeasure,
        cells=tuple(_as_str_list(cfg.get("cells")) + list(args.cell)),
        rev=pick(args.rev, "rev"),
        rehearsal_record=pick(args.rehearsal_record, "rehearsal_record"),
        rehearsal_override=(
            args.rehearsal_override if args.rehearsal_override is not None
            else cfg.get("rehearsal_override", cfg.get("override_rehearsal"))
        ),
        rehearsal_job=bool(args.rehearsal_job or cfg.get("rehearsal_job", False)),
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    ssh_runner: Runner = default_runner,
    sbatch_runner: Runner = default_runner,
    stdout: Any = None,
    stderr: Any = None,
) -> int:
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr
    ap = build_parser()
    ap.add_argument("--chain", metavar="FILE", help="managed recorder chain (local Slurm submit host)")
    pilot = ap.add_mutually_exclusive_group()
    pilot.add_argument("--run-pilot", action="store_true", help="run only the chain file's pilot")
    pilot.add_argument("--pilot-job-id", help="completed pilot required for a chain")
    raw = list(sys.argv[1:] if argv is None else argv)
    args = ap.parse_args(raw)
    try:
        spec = spec_from_args(args)
        if "SBATCH_DEPENDENCY" in os.environ or "SBATCH_DEPENDENCY" in dict(spec.env):
            raise SubmitError("unset SBATCH_DEPENDENCY; use --chain for afterok/afterany", exit_code=2)
        if args.chain:
            from .submit_chain import run_chain

            try:
                return run_chain(args, spec, raw, ssh_runner, sbatch_runner, out_stream)
            except OSError as exc:
                raise SubmitError(f"chain state: {exc}") from exc
        if args.run_pilot or args.pilot_job_id:
            raise SubmitError("pilot options require --chain", exit_code=2)
        has_managed_dep = bool(
            re.search(r"(?:^|[,?])\s*(?:afterok|afterany)(?=[:\s,?]|$)", spec.dependency or ""))
        if (has_managed_dep and not spec.after_foreign) or any(
                _is_dependency_sbatch_arg(arg) for arg in spec.sbatch_args):
            raise SubmitError("use --chain for afterok/afterany; pass other dependencies via --dependency",
                              exit_code=2)
        result = run_submit(
            spec,
            submit=bool(args.submit),
            ssh_runner=ssh_runner,
            sbatch_runner=sbatch_runner,
        )
    except SubmitError as exc:
        if exc.output:
            print(exc.output, file=out_stream)
        print(f"ERROR: {exc.message}", file=err_stream)
        return exc.exit_code
    if args.json:
        print(json.dumps(result, indent=2), file=out_stream)
    else:
        print(result["text"], file=out_stream)
    return 0


if __name__ == "__main__":
    from .submit import main as cli_main

    sys.exit(cli_main())
