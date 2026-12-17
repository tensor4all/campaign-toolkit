#!/usr/bin/env python3
"""Slurm job-side noise-reduction harness for dedicated measurement hosts.

Three invariants live here in one place so every campaign shares the same behaviour:

1. Cell outputs stay in RAM during measurement: outputs (CSVs, logs, raw traces,
   frequency sidecars, manifests) are staged under `<ram_root>/<job_id>/` (where
   `<ram_root>` comes from `--ram-root`, `CAMPAIGN_BENCH_RAM_ROOT`, or the host
   profile's `quiet_cell.ram_root` — never hard-coded in toolkit code), with
   `TMPDIR` inside the same job directory so helper temp files never hit disk.
   Outputs are copied back to `data/results/...` only after the cell exits 0,
   passes the RAM budget check, and user-unit restoration is verified; the
   `<ram_root>/<job_id>` directory is always removed on exit and its absence is
   checked. The `<ram_root>` mount itself is never chmod'd/chown'd, nothing is
   written outside `<ram_root>/<job_id>`, and an unconfigured/missing/unwritable
   `<ram_root>` or exceeding the byte budget fails closed in `check_ram_budget`
   — never silently falling back to disk.
2. On jobs that include a 16T row (or when explicitly requested), user systemd
   units (`kache.service` and `docker.service` by default, or the profile's
   `quiet_cell.user_units`) are stopped via `systemctl --user stop` before
   measurement and unconditionally restored via `systemctl --user start`
   afterwards on every exit path — normal exit, failed cell, killed cell
   (child `SIGKILL`, wrapper `SIGTERM`/`SIGINT`), exit 74/75 refusal, exception,
   or Slurm timeout with sufficient teardown time. Killing the wrapper with
   SIGKILL cannot run restoration. System units `containerd` and `tailscaled`
   are explicitly forbidden and never touched. After `start`, each unit is verified with
   `systemctl --user is-active <unit>`, and a failed cell, killed cell, exit 74,
   any nonzero exit without an accept/discard record, or unverified restoration
   fails closed (never copying staged outputs as a silent "measured" result).
   `kache.service` is a daemon with its own run lock: a daemon started outside the unit
   (the rustc wrapper starts one on its first use, so any other build on the host does it)
   makes the unit's own daemon exit and leaves systemd in `activating` or `inactive`, so
   the restore clears that lock holder and starts the unit again within the restore wait
   before recording a verdict (a kache that never comes back is still a failed restore).
   Restored state can also be checked at any time via
   `python3 -m campaign_toolkit.quiet_cell verify --profile <name> --job-id <id>`
   (or directly via `systemctl --user is-active kache.service docker.service`
   and `test ! -e <ram_root>/<job_id>`).
3. Unobserved 16T metadata and per-cell frequency recording are left untouched:
   this module never suppresses `threads.observer.caveat` or `threads.frequency`.
"""
from __future__ import annotations

import argparse
import errno
import json
import math
import os
import pathlib
import re
import shutil
import signal
import stat
import subprocess
import sys
import time

import yaml

from . import descriptor

DEFAULT_MAX_BYTES = 8 * 1024**3  # 8 GiB tmpfs budget ceiling
DEFAULT_QUIET_UNITS = ("kache.service", "docker.service")
FORBIDDEN_SYSTEM_UNITS = frozenset({
    "containerd",
    "containerd.service",
    "tailscaled",
    "tailscaled.service",
})
REFUSAL_EXIT_CODES = frozenset({74, 75})
TRANSIENT_ACTIVE_STATES = frozenset({"activating", "reloading", "refreshing"})
DEFAULT_RESTORE_WAIT_SECONDS = 10.0
DEFAULT_RESTORE_POLL_SECONDS = 0.25
QUIET_SIDECAR_NAME = "quiet.json"
JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_MOUNT_ESCAPE_RE = re.compile(r"\\([0-7]{3})")
DEFAULT_MOUNTS_FILE = "/proc/mounts"


class QuietCellError(RuntimeError):
    """Base error for quiet-cell harness failures."""


class RamBudgetError(QuietCellError):
    """Raised when the configured RAM root is missing/unconfigured or the budget is exceeded."""


def load_profile(
    profile: str | pathlib.Path | dict | None = None,
    *,
    env: dict[str, str] | None = None,
) -> dict | None:
    """Resolve a hardware profile mapping from a dict, YAML path, or shared profile name."""
    if isinstance(profile, dict):
        return profile
    source_env = os.environ if env is None else env
    if profile is not None:
        text = str(profile).strip()
        if not text:
            raise QuietCellError("profile specification must not be empty")
    else:
        raw_env = source_env.get("CAMPAIGN_QUIET_PROFILE")
        text = str(raw_env).strip() if raw_env is not None else ""
        if not text:
            return None
    candidate = pathlib.Path(text)
    if os.sep in text or text.endswith((".yaml", ".yml")) or candidate.is_file():
        if not candidate.is_file():
            raise QuietCellError(f"profile file not found: {candidate}")
        data = yaml.safe_load(candidate.read_text())
        if not isinstance(data, dict):
            raise QuietCellError(f"profile file {candidate} does not hold a mapping")
        return data
    try:
        return descriptor.shared_profile(text)
    except descriptor.DescriptorError as exc:
        raise QuietCellError(str(exc)) from exc


def profile_quiet_config(profile: dict | None) -> dict:
    """Return the optional `quiet_cell` mapping from a loaded hardware profile."""
    if profile is None:
        return {}
    if not isinstance(profile, dict):
        raise QuietCellError(f"profile must be a mapping, got {type(profile).__name__}")
    cfg = profile.get("quiet_cell")
    if cfg is None:
        return {}
    if not isinstance(cfg, dict):
        raise QuietCellError(f"profile quiet_cell must be a mapping, got {type(cfg).__name__}")
    return dict(cfg)


def resolve_job_id(job_id: str | None = None, env: dict[str, str] | None = None) -> str:
    """Resolve and validate the job identifier from `--job-id` or `SLURM_JOB_ID`.

    Refuses missing, empty, or path-traversal job IDs so staging can never escape
    `<ram_root>/<job_id>`.
    """
    source_env = os.environ if env is None else env
    raw = job_id if job_id is not None else (
        source_env.get("CAMPAIGN_BENCH_RAM_JOB_ID") or source_env.get("SLURM_JOB_ID")
    )
    value = (raw or "").strip()
    if not value:
        raise QuietCellError(
            "job id is required for RAM staging: set SLURM_JOB_ID or pass --job-id"
        )
    if value in (".", "..") or "/" in value or "\\" in value or not JOB_ID_RE.fullmatch(value):
        raise QuietCellError(
            f"invalid job id {value!r}: must match {JOB_ID_RE.pattern} with no path separators"
        )
    return value


def resolve_ram_root(
    ram_root: str | pathlib.Path | None = None,
    *,
    profile: str | pathlib.Path | dict | None = None,
    env: dict[str, str] | None = None,
) -> pathlib.Path:
    """Resolve the tmpfs root directory from `--ram-root`, `CAMPAIGN_BENCH_RAM_ROOT`, or profile.

    Never falls back to a hard-coded host path: if neither the caller, environment,
    nor hardware profile declares `quiet_cell.ram_root`, this fails closed.
    """
    source_env = os.environ if env is None else env
    if ram_root is not None:
        raw = str(ram_root).strip()
        if not raw:
            raise RamBudgetError(
                "RAM stage root must not be empty; refusing to fall back to disk"
            )
    else:
        raw = (source_env.get("CAMPAIGN_BENCH_RAM_ROOT") or "").strip()
        if not raw:
            prof = load_profile(profile, env=source_env)
            cfg = profile_quiet_config(prof)
            raw = str(cfg.get("ram_root") or "").strip()
    if not raw:
        raise RamBudgetError(
            "RAM stage root is not configured: pass --ram-root, set CAMPAIGN_BENCH_RAM_ROOT, "
            "or select a profile declaring quiet_cell.ram_root; refusing to fall back to disk"
        )
    return pathlib.Path(raw)


def resolve_max_bytes(
    max_bytes: int | None = None,
    *,
    profile: str | pathlib.Path | dict | None = None,
    env: dict[str, str] | None = None,
) -> int:
    """Resolve the RAM stage byte ceiling (explicit -> env -> profile -> 8 GiB)."""
    if max_bytes is not None:
        if isinstance(max_bytes, bool):
            raise RamBudgetError(
                f"invalid max_bytes={max_bytes!r}: expected positive integer"
            )
        limit = int(max_bytes)
    else:
        source_env = os.environ if env is None else env
        raw = (source_env.get("CAMPAIGN_BENCH_RAM_MAX_BYTES") or "").strip()
        if raw:
            try:
                limit = int(raw)
            except ValueError as exc:
                raise RamBudgetError(
                    f"invalid CAMPAIGN_BENCH_RAM_MAX_BYTES={raw!r}: expected positive integer"
                ) from exc
        else:
            prof = load_profile(profile, env=source_env)
            cfg = profile_quiet_config(prof)
            if cfg.get("max_bytes") is not None:
                raw_limit = cfg["max_bytes"]
                if isinstance(raw_limit, bool):
                    raise RamBudgetError(
                        f"invalid profile quiet_cell.max_bytes={raw_limit!r}: expected positive integer"
                    )
                try:
                    limit = int(raw_limit)
                except (TypeError, ValueError) as exc:
                    raise RamBudgetError(
                        f"invalid profile quiet_cell.max_bytes={raw_limit!r}: expected positive integer"
                    ) from exc
            else:
                limit = DEFAULT_MAX_BYTES
    if limit <= 0:
        raise RamBudgetError(f"RAM budget max_bytes must be positive, got {limit}")
    return limit


def resolve_units(
    units=None,
    *,
    profile: str | pathlib.Path | dict | None = None,
    env: dict[str, str] | None = None,
) -> tuple[str, ...]:
    """Resolve and validate user systemd units (explicit -> profile -> default)."""
    if units:
        return validate_units(units)
    prof = load_profile(profile, env=env)
    cfg = profile_quiet_config(prof)
    if cfg.get("user_units"):
        return validate_units(cfg["user_units"])
    return validate_units(DEFAULT_QUIET_UNITS)


def resolve_stage_root(
    job_id: str | None = None,
    *,
    ram_root: str | pathlib.Path | None = None,
    profile: str | pathlib.Path | dict | None = None,
    env: dict[str, str] | None = None,
) -> pathlib.Path:
    """Resolve `<ram_root>/<job_id>` and verify it is a direct child of `<ram_root>`."""
    root = resolve_ram_root(ram_root, profile=profile, env=env)
    resolved_id = resolve_job_id(job_id, env=env)
    stage_root = root / resolved_id
    if stage_root.parent != root or stage_root.name != resolved_id:
        raise QuietCellError(
            f"resolved stage root {stage_root} is not a direct child of {root}"
        )
    return stage_root


def normalize_exit_code(returncode: int) -> int:
    """Convert Python subprocess negative signal codes (`-N`) to shell `128 + N`."""
    return (128 - returncode) if returncode < 0 else int(returncode)


def classify_cell_exit(returncode: int) -> tuple[int, str]:
    """Classify a cell process return code into `(shell_exit_code, outcome)`."""
    code = normalize_exit_code(returncode)
    if code == 0:
        return 0, "accepted"
    if code > 128:
        return code, "killed"
    if code in REFUSAL_EXIT_CODES:
        return code, "refused"
    return code, "failed"


def dir_size_bytes(path: str | pathlib.Path) -> int:
    """Total size in bytes of all regular files under `path` (without following symlinks)."""
    root = pathlib.Path(path)
    try:
        root_st = os.lstat(root)
    except FileNotFoundError:
        return 0
    if stat.S_ISLNK(root_st.st_mode):
        return 0
    if stat.S_ISREG(root_st.st_mode):
        return root_st.st_size
    total = 0

    def _on_walk_error(exc: OSError) -> None:
        if exc.errno != errno.ENOENT:
            raise exc

    for dirpath, _dirnames, filenames in os.walk(root, followlinks=False, onerror=_on_walk_error):
        base = pathlib.Path(dirpath)
        for name in filenames:
            entry = base / name
            try:
                st = os.lstat(entry)
            except FileNotFoundError:
                continue
            if stat.S_ISREG(st.st_mode):
                total += st.st_size
    return total


def _unescape_mount_field(raw: str) -> str:
    return _MOUNT_ESCAPE_RE.sub(lambda match: chr(int(match.group(1), 8)), raw)


def filesystem_type(
    path: str | pathlib.Path,
    *,
    mounts_file: str | pathlib.Path | None = None,
) -> str:
    """Resolve the mounted filesystem type (e.g. `tmpfs`, `ext4`) for `path` via `/proc/mounts`.

    Fails closed with `RamBudgetError` whenever the path cannot be resolved, the mount
    table cannot be read, or no mount entry covers `path`.
    """
    mounts = DEFAULT_MOUNTS_FILE if mounts_file is None else mounts_file
    path_text = str(path).strip()
    if not path_text:
        raise RamBudgetError("RAM stage path must not be empty; refusing to fall back to disk")
    try:
        target = pathlib.Path(path_text).resolve(strict=True)
    except OSError as exc:
        raise RamBudgetError(
            f"cannot resolve RAM stage path {path}: {exc}; refusing to fall back to disk"
        ) from exc
    try:
        text = pathlib.Path(mounts).read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise RamBudgetError(
            f"cannot determine filesystem type of {path} from {mounts}: {exc}; "
            f"refusing to fall back to disk"
        ) from exc

    best_key: tuple[int, int] | None = None
    best_fstype: str | None = None
    for idx, line in enumerate(text.splitlines()):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if len(parts) < 3:
            continue
        mountpoint = pathlib.Path(_unescape_mount_field(parts[1]))
        fstype = parts[2]
        if target == mountpoint or target.is_relative_to(mountpoint):
            key = (len(mountpoint.parts), idx)
            if best_key is None or key > best_key:
                best_key = key
                best_fstype = fstype

    if not best_fstype:
        raise RamBudgetError(
            f"cannot determine filesystem type of {path}: no matching mount in {mounts}; "
            f"refusing to fall back to disk"
        )
    return best_fstype


def format_bytes(num_bytes: int) -> str:
    """Human-readable binary byte size (e.g. `8 GiB`, `1.2 MiB`, `0 B`)."""
    value = float(num_bytes)
    for unit, scale in (("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024)):
        if num_bytes >= scale:
            scaled = value / scale
            if num_bytes % scale == 0:
                return f"{int(scaled)} {unit}"
            return f"{scaled:.1f} {unit}"
    return f"{num_bytes} B"


def check_ram_budget(
    ram_root: str | pathlib.Path,
    stage_dir: str | pathlib.Path | None = None,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    required_free_bytes: int = 0,
    statvfs=os.statvfs,
    fs_type=filesystem_type,
) -> dict:
    """Single fail-closed gate for RAM root tmpfs verification, availability, and the byte ceiling.

    Never falls back to disk: a missing/unwritable RAM root, a non-tmpfs directory,
    an unresolvable filesystem type, an exhausted tmpfs, or staged outputs exceeding
    `max_bytes` raises `RamBudgetError`.
    """
    if isinstance(max_bytes, bool) or max_bytes <= 0:
        raise RamBudgetError(f"RAM budget max_bytes must be positive, got {max_bytes}")
    if isinstance(required_free_bytes, bool) or required_free_bytes < 0:
        raise RamBudgetError(
            f"RAM budget required_free_bytes must be non-negative, got {required_free_bytes}"
        )
    root_text = str(ram_root).strip()
    if not root_text:
        raise RamBudgetError("RAM stage root must not be empty; refusing to fall back to disk")
    root = pathlib.Path(root_text)
    if not root.exists() or not root.is_dir():
        raise RamBudgetError(
            f"RAM stage root {root} does not exist or is not a directory; "
            f"refusing to fall back to disk"
        )
    try:
        detected_fs = fs_type(root)
    except RamBudgetError:
        raise
    except OSError as exc:
        raise RamBudgetError(
            f"cannot determine filesystem type of {root}: {exc}; refusing to fall back to disk"
        ) from exc
    detected_fs = detected_fs.strip() if isinstance(detected_fs, str) else ""
    if not detected_fs:
        raise RamBudgetError(
            f"cannot determine filesystem type of {root}; refusing to fall back to disk"
        )
    if detected_fs != "tmpfs":
        raise RamBudgetError(
            f"RAM stage root {root} is on filesystem {detected_fs!r}, not tmpfs; "
            f"refusing to fall back to disk"
        )
    if not os.access(root, os.W_OK | os.X_OK):
        raise RamBudgetError(
            f"RAM stage root {root} is not writable; refusing to fall back to disk"
        )
    try:
        st = statvfs(root)
    except OSError as exc:
        raise RamBudgetError(
            f"cannot inspect filesystem capacity of {root}: {exc}; refusing to fall back to disk"
        ) from exc
    fs_total = int(st.f_blocks) * int(st.f_frsize)
    fs_free = int(st.f_bavail) * int(st.f_frsize)
    stage_bytes = 0
    if stage_dir is not None:
        stage_text = str(stage_dir).strip()
        if not stage_text:
            raise RamBudgetError("stage_dir must not be empty; refusing to fall back to disk")
        stage_path = pathlib.Path(stage_text)
        resolved_root = root.resolve()
        try:
            stage_st = os.lstat(stage_path)
        except FileNotFoundError:
            resolved_stage = stage_path.resolve(strict=False)
            if resolved_stage != resolved_root and not resolved_stage.is_relative_to(resolved_root):
                raise RamBudgetError(
                    f"RAM stage {stage_dir} resolves outside RAM root {root}; "
                    f"refusing to fall back to disk"
                )
            ancestor = resolved_stage.parent
            while ancestor != resolved_root and ancestor.is_relative_to(resolved_root):
                if ancestor.exists():
                    try:
                        anc_fs = fs_type(ancestor)
                    except RamBudgetError:
                        raise
                    except OSError as exc:
                        raise RamBudgetError(
                            f"cannot determine filesystem type of RAM stage ancestor {ancestor}: {exc}; "
                            f"refusing to fall back to disk"
                        ) from exc
                    anc_fs = anc_fs.strip() if isinstance(anc_fs, str) else ""
                    if not anc_fs:
                        raise RamBudgetError(
                            f"cannot determine filesystem type of RAM stage ancestor {ancestor}; "
                            f"refusing to fall back to disk"
                        )
                    if anc_fs != "tmpfs":
                        raise RamBudgetError(
                            f"RAM stage {stage_dir} sits under {ancestor} on filesystem {anc_fs!r}, "
                            f"not tmpfs; refusing to fall back to disk"
                        )
                    break
                ancestor = ancestor.parent
            stage_bytes = 0
        except OSError as exc:
            raise RamBudgetError(
                f"cannot inspect RAM stage {stage_dir}: {exc}; refusing to fall back to disk"
            ) from exc
        else:
            if stat.S_ISLNK(stage_st.st_mode):
                raise RamBudgetError(
                    f"RAM stage {stage_dir} must not be a symlink; refusing to fall back to disk"
                )
            resolved_stage = stage_path.resolve()
            if resolved_stage != resolved_root and not resolved_stage.is_relative_to(resolved_root):
                raise RamBudgetError(
                    f"RAM stage {stage_dir} resolves outside RAM root {root}; "
                    f"refusing to fall back to disk"
                )
            if resolved_stage != resolved_root:
                try:
                    stage_fs = fs_type(resolved_stage)
                except RamBudgetError:
                    raise
                except OSError as exc:
                    raise RamBudgetError(
                        f"cannot determine filesystem type of RAM stage {stage_dir}: {exc}; "
                        f"refusing to fall back to disk"
                    ) from exc
                stage_fs = stage_fs.strip() if isinstance(stage_fs, str) else ""
                if not stage_fs:
                    raise RamBudgetError(
                        f"cannot determine filesystem type of RAM stage {stage_dir}; "
                        f"refusing to fall back to disk"
                    )
                if stage_fs != "tmpfs":
                    raise RamBudgetError(
                        f"RAM stage {stage_dir} is on filesystem {stage_fs!r}, not tmpfs; "
                        f"refusing to fall back to disk"
                    )
            try:
                stage_bytes = dir_size_bytes(stage_path)
            except OSError as exc:
                raise RamBudgetError(
                    f"cannot measure RAM stage size of {stage_dir}: {exc}; "
                    f"refusing to fall back to disk"
                ) from exc

    if stage_bytes > max_bytes:
        raise RamBudgetError(
            f"RAM stage {stage_dir} used {stage_bytes} B ({format_bytes(stage_bytes)}), "
            f"exceeding the {format_bytes(max_bytes)} ({max_bytes} B) tmpfs limit; "
            f"refusing to fall back to disk"
        )
    if fs_free <= 0:
        raise RamBudgetError(
            f"RAM stage filesystem {root} has no free space remaining "
            f"(0 B free of {format_bytes(fs_total)}); refusing to fall back to disk"
        )
    if required_free_bytes > 0 and fs_free < required_free_bytes:
        raise RamBudgetError(
            f"RAM stage filesystem {root} has only {format_bytes(fs_free)} ({fs_free} B) free, "
            f"below required {format_bytes(required_free_bytes)} ({required_free_bytes} B); "
            f"refusing to fall back to disk"
        )
    if required_free_bytes > 0 and stage_bytes + required_free_bytes > max_bytes:
        raise RamBudgetError(
            f"RAM stage {stage_dir} ({format_bytes(stage_bytes)}) plus required "
            f"{format_bytes(required_free_bytes)} exceeds the {format_bytes(max_bytes)} limit; "
            f"refusing to fall back to disk"
        )
    return {
        "ram_root": str(root),
        "fs_type": detected_fs,
        "max_bytes": max_bytes,
        "stage_bytes": stage_bytes,
        "fs_total_bytes": fs_total,
        "fs_free_bytes": fs_free,
    }


def copy_stage_to_dest(
    stage_dir: str | pathlib.Path,
    dest_dir: str | pathlib.Path,
    *,
    ram_root: str | pathlib.Path | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    statvfs=os.statvfs,
    fs_type=filesystem_type,
) -> dict:
    """Verify the RAM budget, then copy staged cell outputs into `dest_dir`."""
    src = pathlib.Path(stage_dir)
    dst = pathlib.Path(dest_dir)
    root = pathlib.Path(ram_root) if ram_root is not None else src.parent
    budget = check_ram_budget(root, src, max_bytes=max_bytes, statvfs=statvfs, fs_type=fs_type)
    if not src.exists():
        raise QuietCellError(f"staged output directory {src} does not exist")
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, dirs_exist_ok=True)
    file_count = sum(len(files) for _d, _dirs, files in os.walk(src, followlinks=False))
    return {
        "bytes_copied": budget["stage_bytes"],
        "files_copied": file_count,
        "budget": budget,
    }


def cleanup_stage_dir(
    stage_dir: str | pathlib.Path,
    *,
    ram_root: str | pathlib.Path,
) -> bool:
    """Remove `<ram_root>/<job_id>` only and verify its absence."""
    root_text = str(ram_root).strip()
    stage_text = str(stage_dir).strip()
    if not root_text or not stage_text:
        raise QuietCellError("refusing to clean RAM stage with empty ram_root or stage_dir")
    root = pathlib.Path(root_text).resolve()
    raw_target = pathlib.Path(stage_text)
    if not raw_target.name or raw_target.name in (".", ".."):
        raise QuietCellError(
            f"refusing to remove {raw_target}: must be a direct child of RAM root {root}"
        )
    parent = raw_target.parent.resolve()
    if parent != root:
        raise QuietCellError(
            f"refusing to remove {raw_target}: must be a direct child of RAM root {root}"
        )
    target = parent / raw_target.name
    try:
        st = os.lstat(target)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise QuietCellError(f"cannot inspect RAM stage {target}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise QuietCellError(f"refusing to remove symlink RAM stage {target}")
    shutil.rmtree(target)
    try:
        os.lstat(target)
    except FileNotFoundError:
        return True
    except OSError as exc:
        raise QuietCellError(
            f"failed to verify removal of RAM stage {target}: {exc}"
        ) from exc
    raise QuietCellError(f"failed to verify removal of RAM stage {target}")


def parse_threads_spec(spec: str | list[int] | tuple[int, ...] | None) -> list[int]:
    """Parse a comma- or whitespace-separated thread budget list into positive integers."""
    if spec is None:
        return []
    if isinstance(spec, (list, tuple, set)):
        values: list[int] = []
        for item in spec:
            if isinstance(item, (bool, float)):
                raise ValueError(f"invalid thread count {item!r}: expected positive integer")
            if isinstance(item, str):
                tok = item.strip()
                if not re.fullmatch(r"[0-9]+", tok):
                    raise ValueError(f"invalid thread count {item!r}: expected positive integer")
                val = int(tok)
            else:
                try:
                    val = int(item)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"invalid thread count {item!r}: expected positive integer") from exc
            if val <= 0:
                raise ValueError(f"invalid thread count {item!r}: expected positive integer")
            values.append(val)
        return values
    text = str(spec).strip()
    if not text:
        raise ValueError("thread list must not be empty")
    if "," in text:
        raw_tokens = [part.strip() for part in text.split(",")]
        if any(not tok for tok in raw_tokens):
            raise ValueError(f"malformed thread list {spec!r}: empty entry")
    else:
        raw_tokens = text.split()
    values = []
    for tok in raw_tokens:
        if not re.fullmatch(r"[0-9]+", tok):
            raise ValueError(f"invalid thread count {tok!r} in {spec!r}: expected positive integer")
        val = int(tok)
        if val <= 0:
            raise ValueError(f"invalid thread count {tok!r} in {spec!r}: expected positive integer")
        values.append(val)
    return values


def includes_16t(threads: str | list[int] | tuple[int, ...] | None) -> bool:
    """Return True when the job's thread budgets include the 16T row."""
    return 16 in parse_threads_spec(threads)


def validate_units(units) -> tuple[str, ...]:
    """Validate user systemd unit names, explicitly forbidding system units."""
    if isinstance(units, (str, bytes)):
        raise ValueError("systemd units must be a sequence of unit names, not a string")
    cleaned: list[str] = []
    for raw in units:
        unit = str(raw).strip()
        if not unit:
            raise ValueError("systemd unit name must not be empty")
        if unit.lower() in FORBIDDEN_SYSTEM_UNITS:
            raise ValueError(
                f"refusing to manage forbidden system unit {unit!r}: "
                f"containerd and tailscaled must never be stopped"
            )
        if unit not in cleaned:
            cleaned.append(unit)
    return tuple(cleaned)


def systemd_user_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build environment for `systemctl --user`, filling XDG_RUNTIME_DIR/DBUS in Slurm shells."""
    env = dict(os.environ if base_env is None else base_env)
    runtime_text = (env.get("XDG_RUNTIME_DIR") or "").strip()
    runtime_dir: pathlib.Path | None = pathlib.Path(runtime_text) if runtime_text else None
    if runtime_dir is None and hasattr(os, "getuid"):
        candidate = pathlib.Path(f"/run/user/{os.getuid()}")
        if candidate.is_dir():
            runtime_dir = candidate
            env["XDG_RUNTIME_DIR"] = str(runtime_dir)
    if runtime_dir is not None and not (env.get("DBUS_SESSION_BUS_ADDRESS") or "").strip():
        bus = runtime_dir / "bus"
        if bus.exists():
            env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={bus}"
    return env


def _resolve_restore_timing(
    wait_seconds: float | None = None,
    poll_seconds: float | None = None,
    env: dict[str, str] | None = None,
) -> tuple[float, float]:
    source_env = os.environ if env is None else env
    if wait_seconds is None:
        raw_wait = (source_env.get("CAMPAIGN_QUIET_RESTORE_WAIT_S") or "").strip()
        try:
            resolved_wait = float(raw_wait) if raw_wait else DEFAULT_RESTORE_WAIT_SECONDS
        except ValueError:
            resolved_wait = DEFAULT_RESTORE_WAIT_SECONDS
    else:
        resolved_wait = float(wait_seconds)
    if not math.isfinite(resolved_wait):
        resolved_wait = DEFAULT_RESTORE_WAIT_SECONDS
    if poll_seconds is None:
        raw_poll = (source_env.get("CAMPAIGN_QUIET_RESTORE_POLL_S") or "").strip()
        try:
            resolved_poll = float(raw_poll) if raw_poll else DEFAULT_RESTORE_POLL_SECONDS
        except ValueError:
            resolved_poll = DEFAULT_RESTORE_POLL_SECONDS
    else:
        resolved_poll = float(poll_seconds)
    if not math.isfinite(resolved_poll):
        resolved_poll = DEFAULT_RESTORE_POLL_SECONDS
    return max(0.0, resolved_wait), max(0.01, resolved_poll)


def query_user_unit_active(
    unit: str,
    *,
    systemctl: str = "systemctl",
    runner=subprocess.run,
    env: dict[str, str] | None = None,
) -> tuple[bool, str, str | None]:
    """Check whether a user systemd unit is active via `systemctl --user is-active <unit>`."""
    cmd = [systemctl, "--user", "is-active", unit]
    run_env = systemd_user_env(env)
    try:
        proc = runner(cmd, capture_output=True, text=True, check=False, env=run_env)
    except OSError as exc:
        return False, "unknown", str(exc)
    stdout_lines = [line.strip() for line in (proc.stdout or "").splitlines() if line.strip()]
    stderr_text = (proc.stderr or "").strip()
    if proc.returncode == 0:
        if not stdout_lines:
            return False, "unknown", "systemctl --user is-active produced empty output"
        state = stdout_lines[0].lower()
        if state == "active":
            return True, "active", None
        return False, state, f"unexpected is-active state {state!r}"
    state = stdout_lines[0].lower() if stdout_lines else "unknown"
    detail = stderr_text or (stdout_lines[0] if stdout_lines else f"exit {proc.returncode}")
    return False, state, detail


def wait_user_unit_active(
    unit: str,
    *,
    systemctl: str = "systemctl",
    runner=subprocess.run,
    env: dict[str, str] | None = None,
    wait_seconds: float | None = None,
    poll_seconds: float | None = None,
    sleep=time.sleep,
    monotonic=time.monotonic,
) -> tuple[bool, str, str | None]:
    """Check `systemctl --user is-active`, polling briefly only through transient startup states."""
    active_ok, state, detail = query_user_unit_active(
        unit, systemctl=systemctl, runner=runner, env=env
    )
    if active_ok or state not in TRANSIENT_ACTIVE_STATES:
        return active_ok, state, detail
    timeout, interval = _resolve_restore_timing(wait_seconds, poll_seconds, env=env)
    if timeout <= 0:
        return active_ok, state, detail
    deadline = monotonic() + timeout
    while state in TRANSIENT_ACTIVE_STATES:
        remaining = deadline - monotonic()
        if remaining <= 0:
            break
        sleep(min(interval, remaining))
        active_ok, state, detail = query_user_unit_active(
            unit, systemctl=systemctl, runner=runner, env=env
        )
        if active_ok:
            return active_ok, state, detail
    return active_ok, state, detail


def services_restored_ok(services: list[dict], *, services_requested: bool) -> bool:
    """Return True when every requested user unit was restored and verified active."""
    if not services:
        return not services_requested
    return all(
        entry.get("restore_status") == "restored" and entry.get("restore_verified") is True
        for entry in services
    )


class ServiceController:
    """Stop, unconditionally restore, and verify user systemd units (`kache.service`, `docker.service`).

    Always invokes `systemctl --user` (never system scope) and forbids `containerd`
    and `tailscaled`. Pre-initializes all configured unit entries before stopping so
    even an interrupted `stop_all()` still restores every unit. After `start`, runs
    `systemctl --user is-active <unit>` to verify the restored state.
    """

    def __init__(
        self,
        units=DEFAULT_QUIET_UNITS,
        *,
        systemctl: str = "systemctl",
        kache: str | None = None,
        runner=subprocess.run,
        env: dict[str, str] | None = None,
        restore_wait_seconds: float | None = None,
        restore_poll_seconds: float | None = None,
        sleep=time.sleep,
        monotonic=time.monotonic,
    ):
        self.units = validate_units(units)
        self.systemctl = systemctl
        self.runner = runner
        self.env = env
        self.kache = self._resolve_kache_bin(kache, systemctl=systemctl, runner=runner, env=env)
        self.restore_wait_seconds = restore_wait_seconds
        self.restore_poll_seconds = restore_poll_seconds
        self.sleep = sleep
        self.monotonic = monotonic
        self._records: list[dict] = []
        self._stopped = False
        self._restored = False

    @staticmethod
    def _resolve_kache_bin(
        kache: str | None,
        *,
        systemctl: str,
        runner,
        env: dict[str, str] | None,
    ) -> str | None:
        if kache is not None:
            return kache.strip() or None
        source_env = os.environ if env is None else env
        if "CAMPAIGN_QUIET_KACHE_BIN" in source_env:
            return source_env["CAMPAIGN_QUIET_KACHE_BIN"].strip() or None
        if systemctl != "systemctl" or runner is not subprocess.run:
            return None
        found = shutil.which("kache")
        if found:
            return found
        fallback = pathlib.Path.home() / ".local/bin/kache"
        if fallback.is_file() and os.access(fallback, os.X_OK):
            return str(fallback)
        return None

    def _kache_daemon_running(self) -> bool:
        if not self.kache:
            return False
        run_env = systemd_user_env(self.env)
        try:
            proc = self.runner(
                [self.kache, "daemon", "status", "--json"],
                capture_output=True,
                text=True,
                check=False,
                env=run_env,
            )
        except OSError:
            return False
        if proc.returncode != 0:
            return False
        try:
            data = json.loads(proc.stdout or "")
        except ValueError:
            return False
        return isinstance(data, dict) and data.get("daemon_running") is True

    def _stop_unmanaged_kache_daemon(self) -> None:
        if not self.kache:
            return
        run_env = systemd_user_env(self.env)
        try:
            self.runner(
                [self.kache, "daemon", "stop"],
                capture_output=True,
                text=True,
                check=False,
                env=run_env,
            )
        except OSError:
            pass

    def _init_records(self) -> None:
        if not self._records:
            self._records = [
                {
                    "unit": unit,
                    "scope": "user",
                    "stop_status": "skipped",
                    "stop_error": None,
                    "restore_status": "not_attempted",
                    "restore_error": None,
                    "post_state": None,
                    "restore_verified": False,
                }
                for unit in self.units
            ]

    def _run_user_ctl(self, action: str, unit: str) -> tuple[bool, str | None]:
        cmd = [self.systemctl, "--user", action, unit]
        run_env = systemd_user_env(self.env)
        try:
            proc = self.runner(cmd, capture_output=True, text=True, check=False, env=run_env)
        except OSError as exc:
            return False, str(exc)
        if proc.returncode == 0:
            return True, None
        detail = (proc.stderr or proc.stdout or "").strip()
        if not detail:
            detail = f"exit {proc.returncode}"
        return False, detail

    def stop_all(self) -> list[dict]:
        """Stop every configured user unit, recording success or failure reason."""
        if self._stopped:
            return self.records()
        self._records = []
        self._init_records()
        for entry in self._records:
            ok, err = self._run_user_ctl("stop", entry["unit"])
            if ok and entry["unit"] == "kache.service" and self._kache_daemon_running():
                self._stop_unmanaged_kache_daemon()
            entry["stop_status"] = "stopped" if ok else "failed"
            entry["stop_error"] = None if ok else err
        self._stopped = True
        return self.records()

    def _start_and_verify(self, unit: str) -> tuple[bool, bool, str | None, str, str | None]:
        """`systemctl --user start` one unit and verify it is active.

        Returns `(start_ok, active_ok, start_error, post_state, check_error)`.
        """
        start_ok, start_err = self._run_user_ctl("start", unit)
        if start_ok:
            active_ok, post_state, check_err = wait_user_unit_active(
                unit,
                systemctl=self.systemctl,
                runner=self.runner,
                env=self.env,
                wait_seconds=self.restore_wait_seconds,
                poll_seconds=self.restore_poll_seconds,
                sleep=self.sleep,
                monotonic=self.monotonic,
            )
        else:
            active_ok, post_state, check_err = query_user_unit_active(
                unit,
                systemctl=self.systemctl,
                runner=self.runner,
                env=self.env,
            )
        return start_ok, active_ok, start_err, post_state, check_err

    def _restore_kache_unit(self, unit: str) -> tuple[bool, bool, str | None, str, str | None]:
        """Start `kache.service` and verify it, clearing a daemon that holds its run lock.

        kache keeps a run lock: a daemon started outside the unit (the rustc wrapper starts
        one on its first use, so any other build on the host does it) makes the unit's own
        daemon exit with "another daemon holds the run lock, exiting", and systemd then
        reports the unit `inactive` (a clean exit is not restarted) or `activating` (while it
        auto-restarts against the lock holder). `start` returning 0 is therefore not enough,
        and `is-active` alone calls a healthy host a failed restore. Clear the lock holder and
        start the unit again, bounded by the restore wait, so only a kache that really cannot
        come back is recorded as a failed restore.
        """
        wait_seconds, poll_seconds = _resolve_restore_timing(
            self.restore_wait_seconds, self.restore_poll_seconds, env=self.env
        )
        attempts = max(1, int(math.ceil(wait_seconds / poll_seconds)) + 1)
        # The first start gets the full settle window (systemd may legitimately spend it in a
        # transient state); the retries only probe, so the whole loop stays within that window.
        result = self._start_and_verify(unit)
        for _attempt in range(1, attempts):
            start_ok, active_ok, _start_err, _post_state, _check_err = result
            if not start_ok or active_ok or not self._kache_daemon_running():
                break
            # A daemon is running while the unit is not active: it is not the unit's child,
            # so it is the lock holder the unit's daemon needs to be rid of.
            self._stop_unmanaged_kache_daemon()
            self.sleep(poll_seconds)
            start_ok, start_err = self._run_user_ctl("start", unit)
            active_ok, post_state, check_err = query_user_unit_active(
                unit,
                systemctl=self.systemctl,
                runner=self.runner,
                env=self.env,
            )
            result = (start_ok, active_ok, start_err, post_state, check_err)
        return result

    def restore_all(self) -> list[dict]:
        """Attempt `systemctl --user start` and verify `is-active` for every unit (idempotent)."""
        if self._restored:
            return self.records()
        self._init_records()
        for entry in self._records:
            unit = entry["unit"]
            if unit == "kache.service" and self._kache_daemon_running():
                already_active, _st, _err = query_user_unit_active(
                    unit,
                    systemctl=self.systemctl,
                    runner=self.runner,
                    env=self.env,
                )
                if not already_active:
                    self._stop_unmanaged_kache_daemon()
            if unit == "kache.service":
                start_ok, active_ok, start_err, post_state, active_err = self._restore_kache_unit(unit)
            else:
                start_ok, active_ok, start_err, post_state, active_err = self._start_and_verify(unit)
            entry["post_state"] = post_state
            if start_ok and active_ok:
                entry["restore_status"] = "restored"
                entry["restore_error"] = None
                entry["restore_verified"] = True
            else:
                entry["restore_status"] = "failed"
                entry["restore_verified"] = False
                if not start_ok:
                    entry["restore_error"] = start_err
                else:
                    entry["restore_error"] = (
                        f"post-restore check failed: systemctl --user is-active {unit} "
                        f"returned {post_state} ({active_err})"
                    )
        self._restored = True
        return self.records()

    def restored_ok(self) -> bool:
        """True when every configured unit has been restored and verified active."""
        if not self.units:
            return True
        if not self._restored:
            return False
        return services_restored_ok(self._records, services_requested=True)

    def records(self) -> list[dict]:
        return [dict(entry) for entry in self._records]


def verify_restored_state(
    *,
    ram_root: str | pathlib.Path | None = None,
    job_id: str | None = None,
    stage_dir: str | pathlib.Path | None = None,
    units=None,
    profile: str | pathlib.Path | dict | None = None,
    quiet_json: str | pathlib.Path | None = None,
    systemctl: str = "systemctl",
    runner=subprocess.run,
    env: dict[str, str] | None = None,
) -> dict:
    """Verify live host restoration (user units active, RAM stage absent) and optional `quiet.json`."""
    source_env = os.environ if env is None else env
    loaded_profile = load_profile(profile, env=source_env)
    problems: list[str] = []
    record: dict | None = None
    record_path: str | None = None
    if quiet_json is not None:
        qtext = str(quiet_json).strip()
        if not qtext:
            problems.append("quiet_json path is empty; cannot verify quiet_cell record")
        else:
            qpath = pathlib.Path(qtext)
            record_path = str(qpath)
            try:
                if qpath.is_dir():
                    record = read_sidecar(qpath)
                    manifest_record = None
                    if (qpath / "run.yaml").is_file():
                        loaded = yaml.safe_load((qpath / "run.yaml").read_text())
                        if isinstance(loaded, dict) and "quiet_cell" in loaded:
                            manifest_record = loaded.get("quiet_cell")
                    if record is None:
                        if manifest_record is not None:
                            problems.append(
                                f"missing {QUIET_SIDECAR_NAME} sidecar in {qpath}"
                            )
                            record = manifest_record if isinstance(manifest_record, dict) else None
                    elif manifest_record is not None and manifest_record != record:
                        problems.append(
                            f"{QUIET_SIDECAR_NAME} disagrees with run.yaml quiet_cell in {qpath}"
                        )
                elif qpath.is_file():
                    if qpath.suffix == ".json":
                        record = json.loads(qpath.read_text())
                    else:
                        data = yaml.safe_load(qpath.read_text())
                        if isinstance(data, dict):
                            record = data.get("quiet_cell") if "quiet_cell" in data else data
            except (OSError, ValueError, yaml.YAMLError) as exc:
                problems.append(f"cannot read quiet_cell record at {qpath}: {exc}")
                record = None
            else:
                if not isinstance(record, dict) or not record:
                    problems.append(f"quiet_cell record not found at {qpath}")
                    record = None
        if record is not None:
            raw_ram = record.get("ram_stage")
            if not isinstance(raw_ram, dict):
                problems.append(
                    f"recorded ram_stage is missing or not a mapping (got {type(raw_ram).__name__})"
                )
                ram: dict = {}
            else:
                ram = raw_ram
                if not isinstance(ram.get("enabled"), bool):
                    problems.append(
                        f"recorded ram_stage.enabled is missing or not a boolean "
                        f"(got {ram.get('enabled')!r})"
                    )
                if not isinstance(ram.get("cleaned"), bool):
                    problems.append(
                        f"recorded ram_stage.cleaned is missing or not a boolean "
                        f"(got {ram.get('cleaned')!r})"
                    )
                if ram.get("enabled") is True:
                    rec_ram_root = ram.get("ram_root")
                    if not isinstance(rec_ram_root, str) or not rec_ram_root.strip():
                        problems.append("recorded ram_stage.ram_root is missing or empty")
                    rec_stage = ram.get("stage_dir")
                    if not isinstance(rec_stage, str) or not rec_stage.strip():
                        problems.append("recorded ram_stage.stage_dir is missing or empty")
            if ram.get("enabled") is True and ram.get("cleaned") is not True:
                problems.append("recorded ram_stage.cleaned is false")
            restored_ok_val = record.get("restored_ok")
            if restored_ok_val is False:
                problems.append("recorded quiet_cell.restored_ok is false")
            elif restored_ok_val is not True:
                problems.append(
                    f"recorded quiet_cell.restored_ok is not true (got {restored_ok_val!r})"
                )
            rec_exit = record.get("cell_exit_code")
            rec_outcome = record.get("cell_outcome")
            if rec_exit not in (None, 0):
                if record.get("accepted") is not False:
                    problems.append(
                        f"recorded nonzero cell_exit_code={rec_exit} without accepted=false"
                    )
                if rec_outcome not in ("failed", "killed", "refused"):
                    problems.append(
                        f"recorded nonzero cell_exit_code={rec_exit} with cell_outcome={rec_outcome!r}"
                    )
                if ram.get("copied_to") is not None:
                    problems.append(
                        f"recorded nonzero cell_exit_code={rec_exit} with copied_to={ram.get('copied_to')!r}"
                    )
            if rec_outcome in ("failed", "killed", "refused") and record.get("accepted") is not False:
                problems.append(
                    f"recorded cell_outcome={rec_outcome!r} without accepted=false"
                )
            raw_svc_req = record.get("services_requested")
            if not isinstance(raw_svc_req, bool):
                problems.append(
                    f"recorded services_requested is missing or not a boolean (got {raw_svc_req!r})"
                )
            raw_services = record.get("services")
            if not isinstance(raw_services, list):
                problems.append(
                    f"recorded services is missing or not a list (got {type(raw_services).__name__})"
                )
                rec_services: list = []
            else:
                rec_services = raw_services
            if raw_svc_req is True and not rec_services:
                problems.append("recorded services_requested is true but no services were recorded")
            for entry in rec_services:
                if not isinstance(entry, dict):
                    problems.append(f"recorded service entry is not a mapping: {entry!r}")
                    continue
                unit_name = str(entry.get("unit") or "").strip()
                if not unit_name:
                    problems.append("recorded service entry is missing unit name")
                    continue
                if unit_name.lower() in FORBIDDEN_SYSTEM_UNITS:
                    problems.append(f"recorded forbidden system unit {unit_name!r}")
                if entry.get("restore_status") != "restored":
                    problems.append(
                        f"recorded unit {unit_name} restore_status={entry.get('restore_status')!r}"
                    )
                rv = entry.get("restore_verified")
                if rv is False:
                    problems.append(
                        f"recorded unit {unit_name} restore_verified is false "
                        f"(post_state={entry.get('post_state')!r})"
                    )
                elif rv is not True:
                    problems.append(
                        f"recorded unit {unit_name} restore_verified is not true "
                        f"(got {rv!r}, post_state={entry.get('post_state')!r})"
                    )
                elif entry.get("post_state") != "active":
                    problems.append(
                        f"recorded unit {unit_name} restore_verified is true with "
                        f"post_state={entry.get('post_state')!r}"
                    )

    stage_path: pathlib.Path | None = None
    record_ram = (
        record.get("ram_stage")
        if isinstance(record, dict) and isinstance(record.get("ram_stage"), dict)
        else {}
    )
    record_stage_dir = str(record_ram.get("stage_dir") or "").strip() if record_ram else ""
    env_job_id = (
        source_env.get("CAMPAIGN_BENCH_RAM_JOB_ID")
        or source_env.get("SLURM_JOB_ID")
        or ""
    ).strip() or None
    record_job_id = (
        str(record.get("job_id") or "").strip() or None
        if isinstance(record, dict) and record_ram.get("enabled") is not False
        else None
    )
    need_stage_resolution = (
        job_id is not None
        or env_job_id is not None
        or ram_root is not None
        or bool(record_ram.get("enabled"))
        or record_job_id is not None
    )

    explicit_stage_target = job_id is not None or ram_root is not None
    if stage_dir is not None:
        stage_text = str(stage_dir).strip()
        if not stage_text:
            problems.append("stage_dir is empty; cannot verify RAM stage absence")
        else:
            stage_path = pathlib.Path(stage_text)
    elif explicit_stage_target:
        effective_job_id = (
            job_id
            if job_id is not None
            else (env_job_id if env_job_id is not None else record_job_id)
        )
        effective_ram_root = (
            ram_root if ram_root is not None else (record_ram.get("ram_root") or None)
        )
        try:
            stage_path = resolve_stage_root(
                effective_job_id,
                ram_root=effective_ram_root,
                profile=loaded_profile,
                env=source_env,
            )
        except QuietCellError as exc:
            problems.append(f"cannot verify RAM stage absence: {exc}")
    elif record_stage_dir:
        stage_path = pathlib.Path(record_stage_dir)
    elif need_stage_resolution:
        effective_job_id = (
            env_job_id if env_job_id is not None else record_job_id
        )
        effective_ram_root = record_ram.get("ram_root") or None
        try:
            stage_path = resolve_stage_root(
                effective_job_id,
                ram_root=effective_ram_root,
                profile=loaded_profile,
                env=source_env,
            )
        except QuietCellError as exc:
            problems.append(f"cannot verify RAM stage absence: {exc}")
    elif not (isinstance(record, dict) and record_ram.get("enabled") is False):
        problems.append(
            "RAM stage target is omitted: pass --stage-dir, --job-id with --ram-root/--profile, "
            "or --quiet-json"
        )

    stage_absent: bool | None = None
    if stage_path is not None:
        try:
            os.lstat(stage_path)
        except FileNotFoundError:
            stage_absent = True
        except OSError as exc:
            stage_absent = None
            problems.append(
                f"cannot determine whether RAM stage directory exists at {stage_path}: {exc}"
            )
        else:
            stage_absent = False
            problems.append(f"RAM stage directory still exists: {stage_path}")

    if record_stage_dir:
        rec_stage_path = pathlib.Path(record_stage_dir)
        if stage_path is None or rec_stage_path != stage_path:
            try:
                os.lstat(rec_stage_path)
            except FileNotFoundError:
                pass
            except OSError as exc:
                problems.append(
                    f"cannot determine whether recorded RAM stage directory exists at {rec_stage_path}: {exc}"
                )
            else:
                problems.append(f"recorded RAM stage directory still exists: {rec_stage_path}")

    unit_list: tuple[str, ...] = ()
    try:
        if units:
            unit_list = validate_units(units)
        elif record is not None and isinstance(record.get("services"), list) and record.get("services"):
            recorded_units = [
                s["unit"]
                for s in record["services"]
                if isinstance(s, dict) and str(s.get("unit") or "").strip()
            ]
            if recorded_units:
                try:
                    unit_list = validate_units(recorded_units)
                except ValueError as exc:
                    problems.append(str(exc))
                    unit_list = tuple(dict.fromkeys(
                        u for u in (str(raw).strip() for raw in recorded_units)
                        if u and u.lower() not in FORBIDDEN_SYSTEM_UNITS
                    ))
            else:
                unit_list = resolve_units(None, profile=loaded_profile, env=source_env)
        elif (
            record is not None
            and record.get("services_requested") is False
            and isinstance(record.get("services"), list)
        ):
            unit_list = ()
        else:
            unit_list = resolve_units(None, profile=loaded_profile, env=source_env)
    except ValueError as exc:
        problems.append(str(exc))

    unit_checks: list[dict] = []
    for unit in unit_list:
        active_ok, state, detail = wait_user_unit_active(
            unit, systemctl=systemctl, runner=runner, env=source_env
        )
        unit_checks.append({
            "unit": unit,
            "scope": "user",
            "active": active_ok,
            "state": state,
            "error": None if active_ok else detail,
        })
        if not active_ok:
            problems.append(f"user unit {unit} is not active (state={state}: {detail})")

    return {
        "ok": len(problems) == 0,
        "stage_dir": str(stage_path) if stage_path is not None else None,
        "stage_absent": stage_absent,
        "record_path": record_path,
        "units": unit_checks,
        "problems": problems,
    }


class QuietCellSession:
    """Context manager coordinating `<ram_root>/<job_id>`, service quiet/restore, and traps."""

    def __init__(
        self,
        *,
        job_id: str | None = None,
        ram_root: str | pathlib.Path | None = None,
        profile: str | pathlib.Path | dict | None = None,
        max_bytes: int | None = None,
        enable_ram: bool = True,
        manage_services: bool = False,
        units=None,
        systemctl: str = "systemctl",
        runner=subprocess.run,
        env: dict[str, str] | None = None,
        statvfs=os.statvfs,
        fs_type=filesystem_type,
        own_stage_root: bool = True,
        stage_subdir: str | None = None,
        install_signal_handlers: bool = True,
    ):
        source_env = os.environ if env is None else env
        self.env = env
        self.profile = load_profile(profile, env=source_env)
        self.enable_ram = bool(enable_ram)
        self.manage_services = bool(manage_services)
        self.own_stage_root = bool(own_stage_root)
        self.stage_subdir = stage_subdir
        self.statvfs = statvfs
        self.fs_type = fs_type
        self.install_signal_handlers = install_signal_handlers

        self.job_id: str | None = None
        self.ram_root: pathlib.Path | None = None
        self.max_bytes: int = resolve_max_bytes(max_bytes, profile=self.profile, env=source_env)
        self.stage_root: pathlib.Path | None = None
        self.stage_work_dir: pathlib.Path | None = None
        self.stage_tmp_dir: pathlib.Path | None = None
        self.peak_bytes: int = 0
        self.cleaned: bool = False
        self.copied_to: str | None = None

        if self.enable_ram:
            self.job_id = resolve_job_id(job_id, env=source_env)
            self.ram_root = resolve_ram_root(ram_root, profile=self.profile, env=source_env)
            self.stage_root = resolve_stage_root(
                self.job_id, ram_root=self.ram_root, profile=self.profile, env=source_env
            )
        elif (
            job_id is not None
            or source_env.get("CAMPAIGN_BENCH_RAM_JOB_ID")
            or source_env.get("SLURM_JOB_ID")
        ):
            self.job_id = resolve_job_id(job_id, env=source_env)

        resolved_units = resolve_units(units, profile=self.profile, env=source_env)
        self.controller = (
            ServiceController(resolved_units, systemctl=systemctl, runner=runner, env=env)
            if self.manage_services
            else None
        )
        self._prev_handlers: dict[int, object] = {}
        self._stage_created: bool = False
        self._stop_attempted: bool = False
        self._closing: bool = False
        self._restoring: bool = False
        self._restore_signal: int | None = None

    def _on_signal(self, signum, _frame):
        if self._restoring:
            self._restore_signal = self._restore_signal or signum
            return
        # Never abort in-flight service restoration or RAM cleanup on a duplicate signal.
        if self._closing:
            return
        # Raising SystemExit lets the surrounding `with` / `finally` restore services and clean RAM.
        raise SystemExit(128 + signum)

    def __enter__(self) -> "QuietCellSession":
        if self.install_signal_handlers:
            for sig in (signal.SIGTERM, signal.SIGINT):
                try:
                    self._prev_handlers[sig] = signal.getsignal(sig)
                    signal.signal(sig, self._on_signal)
                except ValueError:
                    # Signal handlers can only be registered from the main thread.
                    pass
        try:
            if self.enable_ram:
                assert self.ram_root is not None and self.stage_root is not None
                check_ram_budget(
                    self.ram_root,
                    self.stage_root,
                    max_bytes=self.max_bytes,
                    statvfs=self.statvfs,
                    fs_type=self.fs_type,
                )
                try:
                    self.stage_root.mkdir(parents=True, exist_ok=True)
                    self._stage_created = True
                    self.stage_tmp_dir = self.stage_root / "tmp"
                    self.stage_tmp_dir.mkdir(parents=True, exist_ok=True)
                    self.stage_work_dir = (
                        self.stage_root / self.stage_subdir
                        if self.stage_subdir
                        else self.stage_root / "out"
                    )
                    self.stage_work_dir.mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    if exc.errno == errno.ENOSPC:
                        raise RamBudgetError(
                            f"RAM stage {self.stage_root} ran out of space (ENOSPC); "
                            f"refusing to fall back to disk"
                        ) from exc
                    raise RamBudgetError(
                        f"failed to initialize RAM stage {self.stage_root}: {exc}"
                    ) from exc
            if self.controller is not None:
                self._stop_attempted = True
                records = self.controller.stop_all()
                failures = [
                    f"{entry['unit']}: {entry['stop_error']}"
                    for entry in records if entry['stop_status'] != 'stopped'
                ]
                if failures:
                    raise QuietCellError(
                        "refusing measurement because user services could not be stopped: "
                        + "; ".join(failures)
                    )
        except BaseException:
            self.close()
            raise
        return self

    def check_budget(self, *, required_free_bytes: int = 0) -> dict | None:
        """Check current RAM usage against the byte budget and update `peak_bytes`."""
        if not self.enable_ram:
            return None
        assert self.ram_root is not None and self.stage_root is not None
        info = check_ram_budget(
            self.ram_root,
            self.stage_root,
            max_bytes=self.max_bytes,
            required_free_bytes=required_free_bytes,
            statvfs=self.statvfs,
            fs_type=self.fs_type,
        )
        self.peak_bytes = max(self.peak_bytes, info["stage_bytes"])
        return info

    def restore_services(self) -> list[dict]:
        """Restore and verify stopped user services now (idempotent; also called on exit)."""
        if self.controller is None:
            return []
        self._restoring = True
        try:
            records = self.controller.restore_all()
        finally:
            self._restoring = False
        if self._restore_signal is not None and not self._closing:
            raise SystemExit(128 + self._restore_signal)
        return records

    def restored_ok(self) -> bool:
        """True when services were not managed, or all managed units were restored & verified."""
        if self.controller is None:
            return True
        return self.controller.restored_ok()

    def copy_to(self, dest_dir: str | pathlib.Path, *, label: str | None = None) -> dict | None:
        """Check budget and copy staged work directory into `dest_dir`."""
        if not self.enable_ram:
            return None
        assert self.ram_root is not None and self.stage_root is not None and self.stage_work_dir is not None
        self.check_budget()
        result = copy_stage_to_dest(
            self.stage_work_dir,
            dest_dir,
            ram_root=self.ram_root,
            max_bytes=self.max_bytes,
            statvfs=self.statvfs,
            fs_type=self.fs_type,
        )
        self.peak_bytes = max(self.peak_bytes, result["bytes_copied"])
        self.copied_to = label if label is not None else str(dest_dir)
        return result

    def cleanup_ram(self) -> bool:
        """Remove the job's RAM stage directory (or sub-stage if owned by an outer wrapper) and verify."""
        if not self.enable_ram or self.cleaned:
            return False
        assert self.ram_root is not None and self.stage_root is not None
        if self.own_stage_root:
            removed = cleanup_stage_dir(self.stage_root, ram_root=self.ram_root)
            try:
                os.lstat(self.stage_root)
            except FileNotFoundError:
                self.cleaned = True
            except OSError as exc:
                self.cleaned = False
                raise QuietCellError(
                    f"failed to verify removal of RAM stage {self.stage_root}: {exc}"
                ) from exc
            else:
                self.cleaned = False
            return removed
        if self.stage_work_dir is None:
            self.cleaned = not self._stage_created
            return False
        try:
            os.lstat(self.stage_work_dir)
        except FileNotFoundError:
            self.cleaned = True
            return False
        except OSError as exc:
            self.cleaned = False
            raise QuietCellError(
                f"cannot inspect RAM work stage {self.stage_work_dir}: {exc}"
            ) from exc
        shutil.rmtree(self.stage_work_dir)
        try:
            os.lstat(self.stage_work_dir)
        except FileNotFoundError:
            self.cleaned = True
            return True
        except OSError as exc:
            self.cleaned = False
            raise QuietCellError(
                f"failed to verify removal of RAM work stage {self.stage_work_dir}: {exc}"
            ) from exc
        self.cleaned = False
        raise QuietCellError(f"failed to verify removal of RAM work stage {self.stage_work_dir}")

    def build_record(
        self,
        *,
        copied_to: str | None = None,
        cleaned: bool | None = None,
        external_services: list[dict] | None = None,
        services_requested: bool | None = None,
        accepted: bool | None = None,
        cell_exit_code: int | None = None,
        cell_outcome: str | None = None,
        frequency: dict | None = None,
    ) -> dict:
        """Produce the manifest / `quiet.json` record."""
        if self.enable_ram:
            if self.stage_root is not None and self.stage_root.exists():
                self.peak_bytes = max(self.peak_bytes, dir_size_bytes(self.stage_root))
            ram_stage = {
                "enabled": True,
                "ram_root": str(self.ram_root),
                "stage_dir": str(self.stage_root),
                "max_bytes": self.max_bytes,
                "peak_bytes": self.peak_bytes,
                "copied_to": copied_to if copied_to is not None else self.copied_to,
                "cleaned": self.cleaned if cleaned is None else bool(cleaned),
            }
        else:
            ram_stage = {
                "enabled": False,
                "ram_root": None,
                "stage_dir": None,
                "max_bytes": self.max_bytes,
                "peak_bytes": 0,
                "copied_to": None,
                "cleaned": True,
            }
        services = (
            list(external_services)
            if external_services is not None
            else (self.controller.records() if self.controller is not None else [])
        )
        req = self.manage_services if services_requested is None else bool(services_requested)
        record = {
            "job_id": self.job_id,
            "ram_stage": ram_stage,
            "services_requested": req,
            "services": services,
            "restored_ok": services_restored_ok(services, services_requested=req),
        }
        if accepted is not None:
            record["accepted"] = bool(accepted)
        if cell_exit_code is not None:
            record["cell_exit_code"] = int(cell_exit_code)
        if cell_outcome is not None:
            record["cell_outcome"] = cell_outcome
        if frequency is not None:
            record["frequency_below_floor"] = bool(frequency.get("frequency_below_floor", False))
            record["frequency"] = dict(frequency)
        return record

    def close(self) -> None:
        """Unconditionally restore services, clean RAM stage, and restore signal handlers."""
        self._closing = True
        try:
            if self.controller is not None and self._stop_attempted:
                self.controller.restore_all()
        finally:
            try:
                if self.enable_ram and self._stage_created and not self.cleaned:
                    self.cleanup_ram()
            finally:
                for sig, prev in self._prev_handlers.items():
                    try:
                        signal.signal(sig, prev)
                    except ValueError:
                        pass
                self._prev_handlers.clear()
                self._closing = False

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()


def write_sidecar(run_dir: str | pathlib.Path, record: dict) -> pathlib.Path:
    """Write `quiet.json` beside `run.yaml`."""
    path = pathlib.Path(run_dir) / QUIET_SIDECAR_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path


def read_sidecar(run_dir: str | pathlib.Path | None) -> dict | None:
    """Read `quiet.json` from `run_dir` if present; return None if absent."""
    if run_dir is None:
        return None
    path = pathlib.Path(run_dir) / QUIET_SIDECAR_NAME
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(st.st_mode) and not path.exists():
        raise ValueError(f"{path} is a broken symlink")
    if not path.is_file():
        raise ValueError(f"{path} is not a regular file")
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path} must hold a JSON object, got {type(data).__name__}")
    return data


def _service_fragment(entry: dict) -> str:
    stop = entry.get("stop_status") or "unknown"
    if stop == "failed" and entry.get("stop_error"):
        stop_text = f"stop failed: {entry['stop_error']}"
    else:
        stop_text = stop
    restore = entry.get("restore_status") or "unknown"
    post_state = entry.get("post_state")
    verified = entry.get("restore_verified")
    if restore == "failed" and entry.get("restore_error"):
        restore_text = f"restore failed: {entry['restore_error']}"
        if post_state:
            restore_text += f", state: {post_state}"
    elif restore == "restored" and verified is True:
        restore_text = f"restored, verified {post_state or 'active'}"
    elif restore == "restored":
        restore_text = f"restored, unverified ({post_state or 'unknown'})"
    else:
        restore_text = restore
    return f"`{entry['unit']}` ({stop_text} -> {restore_text})"


def _normalize_frequency_block(freq_block: dict) -> dict | None:
    if not isinstance(freq_block, dict):
        return None
    if "below_floor_cells" not in freq_block and "frequency_below_floor" not in freq_block:
        return None
    below = [
        dict(entry) if isinstance(entry, dict) else entry
        for entry in (freq_block.get("below_floor_cells") or [])
    ]
    fbf = bool(freq_block.get("frequency_below_floor", bool(below)))
    summary = {
        "frequency_below_floor": fbf,
        "min_freq_khz": freq_block.get("min_freq_khz"),
        "freq_khz": dict(freq_block["freq_khz"]) if isinstance(freq_block.get("freq_khz"), dict) else None,
        "below_floor_cells": below,
    }
    raw_count = freq_block.get("below_floor_count")
    if isinstance(raw_count, int) and not isinstance(raw_count, bool) and raw_count >= 0:
        summary["below_floor_count"] = raw_count
    elif not below and not fbf:
        summary["below_floor_count"] = 0
    elif below and all(
        isinstance(entry, dict)
        and isinstance(entry.get("below_floor_count"), int)
        and not isinstance(entry.get("below_floor_count"), bool)
        and entry["below_floor_count"] >= 0
        for entry in below
    ):
        summary["below_floor_count"] = sum(entry["below_floor_count"] for entry in below)
    if isinstance(freq_block.get("source"), str):
        summary["source"] = freq_block["source"]
    if isinstance(freq_block.get("sample_count"), int) and not isinstance(freq_block.get("sample_count"), bool):
        summary["sample_count"] = freq_block["sample_count"]
    return summary


def extract_frequency_summary(path: str | pathlib.Path | None) -> dict | None:
    """Extract normalized frequency summary from a staged output directory or manifest file."""
    if path is None:
        return None
    root = pathlib.Path(path)
    if not root.exists():
        return None
    candidates: list[pathlib.Path] = []
    if root.is_file():
        candidates.append(root)
    else:
        seen: set[pathlib.Path] = set()
        for name in ("manifest.json", "run.yaml", QUIET_SIDECAR_NAME):
            cand = root / name
            if cand.is_file():
                candidates.append(cand)
                seen.add(cand)
        nested: list[pathlib.Path] = []
        for name in ("manifest.json", "run.yaml", QUIET_SIDECAR_NAME):
            for cand in sorted(root.rglob(name)):
                if cand not in seen and cand.is_file():
                    nested.append(cand)
                    seen.add(cand)
        candidates.extend(nested)
    for cand in candidates:
        try:
            data = (
                json.loads(cand.read_text())
                if cand.suffix == ".json"
                else yaml.safe_load(cand.read_text())
            )
        except (OSError, ValueError, yaml.YAMLError):
            continue
        if not isinstance(data, dict):
            continue
        for block in (
            (data.get("quiet_cell") or {}).get("frequency") if isinstance(data.get("quiet_cell"), dict) else None,
            (data.get("threads") or {}).get("frequency") if isinstance(data.get("threads"), dict) else None,
            data.get("frequency"),
            data if "frequency_below_floor" in data and "below_floor_cells" in data else None,
        ):
            normalized = _normalize_frequency_block(block)
            if normalized is not None:
                return normalized
    return None


def format_report_line(record: dict) -> str:
    """Render one concise Markdown bullet line for pages and reports."""
    ram = record.get("ram_stage") or {}
    if ram.get("enabled"):
        state = "cleaned" if ram.get("cleaned") else "not cleaned"
        ram_text = (
            f"RAM stage `{ram.get('stage_dir') or '-'}` "
            f"({format_bytes(int(ram.get('peak_bytes') or 0))} / "
            f"{format_bytes(int(ram.get('max_bytes') or DEFAULT_MAX_BYTES))}, {state})"
        )
    else:
        ram_text = "RAM stage disabled"
    services = record.get("services") or []
    if services:
        svc_text = "user services " + ", ".join(_service_fragment(s) for s in services)
    elif record.get("services_requested"):
        svc_text = "user services requested (none recorded)"
    else:
        svc_text = "user services not stopped (no 16T row)"
    suffix = ""
    if record.get("frequency_below_floor"):
        freq = record.get("frequency") if isinstance(record.get("frequency"), dict) else {}
        count = freq.get("below_floor_count")
        if isinstance(count, int) and not isinstance(count, bool) and count > 0:
            suffix = f"; frequency below floor ({count} sample(s) recorded)"
        else:
            suffix = "; frequency below floor (recorded)"
    return f"- quiet cell: {ram_text}; {svc_text}{suffix}"


def env_flag(name: str, env: dict[str, str] | None = None) -> bool:
    """True when an environment variable is set to a truthy toggle (`1`, `true`, `yes`, `on`)."""
    source_env = os.environ if env is None else env
    return str(source_env.get(name) or "").strip().lower() in ("1", "true", "yes", "on")


def _cmd_resolve_config(args) -> int:
    try:
        prof = load_profile(args.profile)
        ram_root = None if args.no_ram else str(resolve_ram_root(args.ram_root, profile=prof))
        max_bytes = resolve_max_bytes(args.max_bytes, profile=prof)
        units = list(resolve_units(args.unit or None, profile=prof))
    except (QuietCellError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "ram_root": ram_root,
        "max_bytes": max_bytes,
        "units": units,
    }))
    return 0


def _cmd_check_budget(args) -> int:
    try:
        prof = load_profile(args.profile)
        ram_root = resolve_ram_root(args.ram_root, profile=prof)
        max_bytes = resolve_max_bytes(args.max_bytes, profile=prof)
        stage_dir: pathlib.Path | None = None
        if args.stage_dir is not None:
            stage_text = args.stage_dir.strip()
            if not stage_text:
                raise RamBudgetError("stage_dir must not be empty")
            stage_dir = pathlib.Path(stage_text)
        info = check_ram_budget(
            ram_root,
            stage_dir,
            max_bytes=max_bytes,
            required_free_bytes=args.required_free_bytes,
        )
    except QuietCellError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(info))
    return 0


def _cmd_copy_back(args) -> int:
    try:
        prof = load_profile(args.profile)
        ram_root = resolve_ram_root(args.ram_root, profile=prof)
        max_bytes = resolve_max_bytes(args.max_bytes, profile=prof)
        result = copy_stage_to_dest(
            args.stage_dir,
            args.dest,
            ram_root=ram_root,
            max_bytes=max_bytes,
        )
    except QuietCellError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result))
    return 0


def _cmd_cleanup(args) -> int:
    try:
        prof = load_profile(args.profile)
        ram_root = resolve_ram_root(args.ram_root, profile=prof)
        cleanup_stage_dir(args.stage_dir, ram_root=ram_root)
    except QuietCellError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


def _cmd_write_manifest(args) -> int:
    try:
        prof = load_profile(args.profile)
        ram_root = None if args.no_ram else str(resolve_ram_root(args.ram_root, profile=prof))
        max_bytes = resolve_max_bytes(args.max_bytes, profile=prof)
    except QuietCellError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    services = json.loads(args.services_json) if args.services_json else []
    req = bool(args.services_requested)
    record = {
        "job_id": args.job_id,
        "ram_stage": {
            "enabled": not args.no_ram,
            "ram_root": ram_root,
            "stage_dir": None if args.no_ram else args.stage_dir,
            "max_bytes": max_bytes,
            "peak_bytes": int(args.peak_bytes),
            "copied_to": args.copied_to,
            "cleaned": bool(args.cleaned),
        },
        "services_requested": req,
        "services": services,
        "restored_ok": (
            False if args.restore_failed
            else services_restored_ok(services, services_requested=req)
        ),
    }
    if args.accepted:
        record["accepted"] = True
    elif args.rejected:
        record["accepted"] = False
    if args.cell_exit_code is not None:
        record["cell_exit_code"] = int(args.cell_exit_code)
    if args.cell_outcome is not None:
        record["cell_outcome"] = args.cell_outcome
    if getattr(args, "frequency_json", None):
        freq_payload = _normalize_frequency_block(json.loads(args.frequency_json))
        if freq_payload is not None:
            record["frequency_below_floor"] = bool(freq_payload.get("frequency_below_floor", False))
            record["frequency"] = freq_payload
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2) + "\n")
    if args.print_line:
        print(format_report_line(record))
    return 0


def _cmd_format_line(args) -> int:
    path = pathlib.Path(args.path)
    if path.is_dir():
        record = read_sidecar(path)
        if record is None and (path / "run.yaml").is_file():
            record = (yaml.safe_load((path / "run.yaml").read_text()) or {}).get("quiet_cell")
    elif path.suffix == ".json":
        record = json.loads(path.read_text())
    else:
        data = yaml.safe_load(path.read_text()) or {}
        record = data.get("quiet_cell") if "quiet_cell" in data else data
    if not record:
        print(f"ERROR: no quiet_cell record found in {path}", file=sys.stderr)
        return 1
    print(format_report_line(record))
    return 0


def _cmd_verify(args) -> int:
    try:
        result = verify_restored_state(
            ram_root=args.ram_root,
            job_id=args.job_id,
            stage_dir=args.stage_dir,
            units=args.unit or None,
            profile=args.profile,
            quiet_json=args.quiet_json,
            systemctl=args.systemctl,
        )
    except (QuietCellError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        if result["ok"]:
            units_text = ", ".join(f"{u['unit']}={u['state']}" for u in result["units"]) or "none requested"
            stage_text = (
                f"stage {result['stage_dir']} absent"
                if result["stage_dir"] is not None
                else "RAM stage disabled"
            )
            print(f"quiet-cell verify ok: {stage_text}; user units: {units_text}")
        else:
            print("quiet-cell verify FAILED:", file=sys.stderr)
            for problem in result["problems"]:
                print(f"  - {problem}", file=sys.stderr)
    return 0 if result["ok"] else 1


def _cmd_run(args) -> int:
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        print("ERROR: quiet_cell run requires a command after --", file=sys.stderr)
        return 2
    try:
        threads_include_16t = includes_16t(args.threads)
        manage_services = bool(args.quiet_services) or threads_include_16t
        prof = load_profile(args.profile)
        units = resolve_units(args.unit or None, profile=prof)
    except (QuietCellError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    cmd_rc = 0
    cell_outcome = "accepted"
    budget_err: RamBudgetError | None = None
    restore_ok = True
    accepted = False
    record: dict | None = None
    session: QuietCellSession | None = None
    try:
        session = QuietCellSession(
            job_id=args.job_id,
            ram_root=args.ram_root,
            profile=prof,
            max_bytes=args.max_bytes,
            enable_ram=not args.no_ram,
            manage_services=manage_services,
            units=units,
            systemctl=args.systemctl,
        )
        with session:
            child_env = dict(os.environ)
            if session.enable_ram:
                assert session.stage_root is not None
                assert session.stage_work_dir is not None
                assert session.stage_tmp_dir is not None
                child_env["BENCH_RAM_DIR"] = str(session.stage_root)
                child_env["BENCH_RAM_OUT"] = str(session.stage_work_dir)
                child_env["TMPDIR"] = str(session.stage_tmp_dir)
                child_env["PINNED_EVIDENCE_DIR"] = str(session.stage_root / "failed-evidence")
                child_env["CAMPAIGN_BENCH_RAM"] = "1"
                child_env["CAMPAIGN_BENCH_RAM_ROOT"] = str(session.ram_root)
                child_env["CAMPAIGN_BENCH_RAM_JOB_ID"] = str(session.job_id)
                child_env["CAMPAIGN_BENCH_RAM_MAX_BYTES"] = str(session.max_bytes)
            if manage_services:
                child_env["CAMPAIGN_QUIET_SERVICES_OUTER"] = "1"
            proc = subprocess.Popen(command, env=child_env, start_new_session=True)
            try:
                cmd_rc, cell_outcome = classify_cell_exit(proc.wait())
                session.restore_services()
            except SystemExit as exc:
                session._closing = True
                sig_rc = exc.code if isinstance(exc.code, int) else 143
                cmd_rc = sig_rc if sig_rc != 0 else 143
                cell_outcome = "killed"
                # A departed leader does not mean its descendants have stopped.
                # Bound teardown of the owned process group before restoring or
                # removing files that a surviving child might still be writing.
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    time.sleep(1)
                except ProcessLookupError:
                    pass
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            session.restore_services()
            restore_ok = session.restored_ok()
            try:
                session.check_budget()
            except RamBudgetError as exc:
                budget_err = exc
            # Fail closed: only copy staged outputs when the cell exited 0, stayed within
            # the RAM budget, and every quieted user unit is verified restored.
            accepted = (cmd_rc == 0) and (budget_err is None) and restore_ok
            if accepted and args.dest and session.enable_ram:
                try:
                    session.copy_to(args.dest)
                except RamBudgetError as exc:
                    budget_err = exc
                    accepted = False
            if not accepted and cell_outcome == "accepted":
                cell_outcome = "failed"
            freq_summary = extract_frequency_summary(
                session.stage_work_dir if session.enable_ram else args.dest
            )
            # Clean RAM and verify stage removal before writing quiet.json so `cleaned` is real.
            if session.enable_ram:
                session.cleanup_ram()
            record = session.build_record(
                accepted=accepted,
                cell_exit_code=cmd_rc,
                cell_outcome=cell_outcome,
                frequency=freq_summary,
            )
            if args.quiet_json:
                out = pathlib.Path(args.quiet_json)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(record, indent=2) + "\n")
            elif args.dest and accepted:
                write_sidecar(args.dest, record)
    except QuietCellError as exc:
        if args.quiet_json and session is not None and session._stop_attempted:
            record = session.build_record(
                accepted=False, cell_exit_code=2, cell_outcome="failed",
            )
            out = pathlib.Path(args.quiet_json)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(record, indent=2) + "\n")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if record is not None:
        print(format_report_line(record), file=sys.stderr)
    if budget_err is not None:
        print(f"ERROR: {budget_err}", file=sys.stderr)
    if not restore_ok:
        print("ERROR: quiet-cell user service restoration could not be verified", file=sys.stderr)
    if cmd_rc != 0:
        return cmd_rc
    if budget_err is not None:
        return 2
    if not restore_ok:
        return 3
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="campaign-quiet-cell",
        description="Slurm job-side RAM staging and user-service quiet/restore harness.",
    )
    sub = ap.add_subparsers(dest="subcommand", required=True)

    p_run = sub.add_parser("run", help="run a cell command under RAM staging and service trap")
    p_run.add_argument("--profile", default=None, help="hardware profile name or YAML path")
    p_run.add_argument("--job-id", default=None, help="explicit job ID (defaults to SLURM_JOB_ID)")
    p_run.add_argument("--ram-root", default=None, help="tmpfs root (overrides profile/env)")
    p_run.add_argument("--max-bytes", type=int, default=None, help="max staged bytes (default: profile or 8 GiB)")
    p_run.add_argument("--no-ram", action="store_true", help="disable RAM staging")
    p_run.add_argument("--dest", default=None, help="copy staged outputs from $BENCH_RAM_OUT here on accepted exit")
    p_run.add_argument("--quiet-json", default=None, help="write quiet.json manifest to this path")
    p_run.add_argument("--quiet-services", action="store_true", help="stop/restore user services regardless of threads")
    p_run.add_argument("--threads", default=None, help="thread list (e.g. 1,4,8,16); stops user services if 16 is present")
    p_run.add_argument("--unit", action="append", default=[], help="user systemd unit override (repeatable)")
    p_run.add_argument("--systemctl", default="systemctl", help="systemctl binary (for offline tests)")
    p_run.add_argument("command", nargs=argparse.REMAINDER, help="command to run (preceded by --)")
    p_run.set_defaults(func=_cmd_run)

    p_cfg = sub.add_parser("resolve-config", help="resolve RAM root, byte budget, and units from profile/env/flags")
    p_cfg.add_argument("--profile", default=None)
    p_cfg.add_argument("--ram-root", default=None)
    p_cfg.add_argument("--max-bytes", type=int, default=None)
    p_cfg.add_argument("--no-ram", action="store_true")
    p_cfg.add_argument("--unit", action="append", default=[])
    p_cfg.set_defaults(func=_cmd_resolve_config)

    p_chk = sub.add_parser("check-budget", help="fail closed if RAM root is unavailable or exceeds budget")
    p_chk.add_argument("--profile", default=None)
    p_chk.add_argument("--ram-root", default=None)
    p_chk.add_argument("--stage-dir", default=None)
    p_chk.add_argument("--max-bytes", type=int, default=None)
    p_chk.add_argument("--required-free-bytes", type=int, default=0)
    p_chk.add_argument("--json", action="store_true")
    p_chk.set_defaults(func=_cmd_check_budget)

    p_cp = sub.add_parser("copy-back", help="verify budget then copy staged outputs to destination")
    p_cp.add_argument("--profile", default=None)
    p_cp.add_argument("--ram-root", default=None)
    p_cp.add_argument("--stage-dir", required=True)
    p_cp.add_argument("--dest", required=True)
    p_cp.add_argument("--max-bytes", type=int, default=None)
    p_cp.add_argument("--json", action="store_true")
    p_cp.set_defaults(func=_cmd_copy_back)

    p_rm = sub.add_parser("cleanup", help="remove <ram_root>/<job_id> safely and verify absence")
    p_rm.add_argument("--profile", default=None)
    p_rm.add_argument("--ram-root", default=None)
    p_rm.add_argument("--stage-dir", required=True)
    p_rm.set_defaults(func=_cmd_cleanup)

    p_wm = sub.add_parser("write-manifest", help="write quiet.json from shell harness state")
    p_wm.add_argument("--profile", default=None)
    p_wm.add_argument("--out", required=True)
    p_wm.add_argument("--job-id", default=None)
    p_wm.add_argument("--ram-root", default=None)
    p_wm.add_argument("--stage-dir", default=None)
    p_wm.add_argument("--max-bytes", type=int, default=None)
    p_wm.add_argument("--peak-bytes", type=int, default=0)
    p_wm.add_argument("--copied-to", default=None)
    p_wm.add_argument("--cleaned", action="store_true")
    p_wm.add_argument("--no-ram", action="store_true")
    p_wm.add_argument("--services-requested", action="store_true")
    p_wm.add_argument("--services-json", default="[]")
    p_wm.add_argument("--accepted", action="store_true")
    p_wm.add_argument("--rejected", action="store_true")
    p_wm.add_argument("--cell-exit-code", type=int, default=None)
    p_wm.add_argument("--cell-outcome", default=None)
    p_wm.add_argument("--frequency-json", default=None)
    p_wm.add_argument("--restore-failed", action="store_true")
    p_wm.add_argument("--print-line", action="store_true")
    p_wm.set_defaults(func=_cmd_write_manifest)

    p_fmt = sub.add_parser("format-line", help="print the 1-line report summary for a quiet.json or run dir")
    p_fmt.add_argument("path")
    p_fmt.set_defaults(func=_cmd_format_line)

    p_ver = sub.add_parser("verify", help="verify user units are active and RAM stage directory is absent")
    p_ver.add_argument("--profile", default=None)
    p_ver.add_argument("--ram-root", default=None)
    p_ver.add_argument("--job-id", default=None)
    p_ver.add_argument("--stage-dir", default=None)
    p_ver.add_argument("--quiet-json", default=None, help="optional quiet.json or run directory to cross-check")
    p_ver.add_argument("--unit", action="append", default=[])
    p_ver.add_argument("--systemctl", default="systemctl")
    p_ver.add_argument("--json", action="store_true")
    p_ver.set_defaults(func=_cmd_verify)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
