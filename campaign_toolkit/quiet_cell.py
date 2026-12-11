#!/usr/bin/env python3
"""Slurm job-side noise-reduction harness for dedicated measurement hosts (evo2 16T).

Three invariants live here in one place so every campaign shares the same behaviour:

1. Cell outputs stay in RAM during measurement: outputs (CSVs, logs, raw traces,
   frequency sidecars, manifests) are staged under `/bench-ram/<job_id>/` (with
   `TMPDIR` inside the same job directory so helper temp files never hit disk),
   copied back to `data/results/...` only after the cell finishes, and the
   `/bench-ram/<job_id>` directory is always removed on exit. The `/bench-ram`
   mount itself is never chmod'd/chown'd, nothing is written outside
   `/bench-ram/<job_id>`, and exceeding the 8 GiB tmpfs budget (or a missing /
   unwritable `/bench-ram`) fails closed in `check_ram_budget` — never silently
   falling back to disk.
2. On jobs that include a 16T row (or when explicitly requested), user systemd
   units `kache.service` and `docker.service` are stopped via `systemctl --user
   stop` before measurement and unconditionally restored via `systemctl --user
   start` afterwards — including on cell failure, exception, or `SIGTERM`/`SIGINT`
   (Slurm timeout). System units `containerd` and `tailscaled` are explicitly
   forbidden and never touched. Every stop/restore outcome (and any failure
   reason) is recorded in `run.yaml` (`quiet_cell`) and `quiet.json`, and printed
   as one line on the report page.
3. Unobserved 16T metadata and per-cell frequency recording are left untouched:
   this module never suppresses `threads.observer.caveat` or `threads.frequency`.
"""
from __future__ import annotations

import argparse
import errno
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys

import yaml

DEFAULT_RAM_ROOT = pathlib.Path("/bench-ram")
DEFAULT_MAX_BYTES = 8 * 1024**3  # 8 GiB tmpfs budget on evo2
DEFAULT_QUIET_UNITS = ("kache.service", "docker.service")
FORBIDDEN_SYSTEM_UNITS = frozenset({
    "containerd",
    "containerd.service",
    "tailscaled",
    "tailscaled.service",
})
QUIET_SIDECAR_NAME = "quiet.json"
JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class QuietCellError(RuntimeError):
    """Base error for quiet-cell harness failures."""


class RamBudgetError(QuietCellError):
    """Raised when `/bench-ram` is unavailable or the 8 GiB budget is exceeded."""


def resolve_job_id(job_id: str | None = None, env: dict[str, str] | None = None) -> str:
    """Resolve and validate the job identifier from `--job-id` or `SLURM_JOB_ID`.

    Refuses missing, empty, or path-traversal job IDs so staging can never escape
    `/bench-ram/<job_id>`.
    """
    source_env = os.environ if env is None else env
    raw = job_id if job_id is not None else (
        source_env.get("CAMPAIGN_BENCH_RAM_JOB_ID") or source_env.get("SLURM_JOB_ID")
    )
    value = (raw or "").strip()
    if not value:
        raise QuietCellError(
            "job id is required for /bench-ram staging: set SLURM_JOB_ID or pass --job-id"
        )
    if value in (".", "..") or "/" in value or "\\" in value or not JOB_ID_RE.fullmatch(value):
        raise QuietCellError(
            f"invalid job id {value!r}: must match {JOB_ID_RE.pattern} with no path separators"
        )
    return value


def resolve_ram_root(
    ram_root: str | pathlib.Path | None = None,
    env: dict[str, str] | None = None,
) -> pathlib.Path:
    """Resolve the tmpfs root directory (default `/bench-ram`)."""
    source_env = os.environ if env is None else env
    raw = ram_root if ram_root is not None else source_env.get("CAMPAIGN_BENCH_RAM_ROOT")
    return pathlib.Path(raw) if raw else DEFAULT_RAM_ROOT


def resolve_max_bytes(
    max_bytes: int | None = None,
    env: dict[str, str] | None = None,
) -> int:
    """Resolve the RAM stage byte ceiling (default 8 GiB)."""
    if max_bytes is not None:
        limit = int(max_bytes)
    else:
        source_env = os.environ if env is None else env
        raw = source_env.get("CAMPAIGN_BENCH_RAM_MAX_BYTES")
        if raw:
            try:
                limit = int(raw)
            except ValueError as exc:
                raise RamBudgetError(
                    f"invalid CAMPAIGN_BENCH_RAM_MAX_BYTES={raw!r}: expected positive integer"
                ) from exc
        else:
            limit = DEFAULT_MAX_BYTES
    if limit <= 0:
        raise RamBudgetError(f"RAM budget max_bytes must be positive, got {limit}")
    return limit


def resolve_stage_root(
    job_id: str | None = None,
    *,
    ram_root: str | pathlib.Path | None = None,
    env: dict[str, str] | None = None,
) -> pathlib.Path:
    """Resolve `<ram_root>/<job_id>` and verify it is a direct child of `<ram_root>`."""
    root = resolve_ram_root(ram_root, env=env)
    resolved_id = resolve_job_id(job_id, env=env)
    stage_root = root / resolved_id
    if stage_root.parent != root or stage_root.name != resolved_id:
        raise QuietCellError(
            f"resolved stage root {stage_root} is not a direct child of {root}"
        )
    return stage_root


def dir_size_bytes(path: str | pathlib.Path) -> int:
    """Total size in bytes of all regular files under `path` (without following symlinks)."""
    root = pathlib.Path(path)
    if not root.exists():
        return 0
    if root.is_file() and not root.is_symlink():
        return root.stat().st_size
    total = 0
    for dirpath, _dirnames, filenames in os.walk(root, followlinks=False):
        base = pathlib.Path(dirpath)
        for name in filenames:
            entry = base / name
            try:
                st = os.lstat(entry)
            except FileNotFoundError:
                continue
            if not os.path.islink(entry):
                total += st.st_size
    return total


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
) -> dict:
    """Single fail-closed gate for `/bench-ram` availability and the 8 GiB ceiling.

    Never falls back to disk: a missing/unwritable `/bench-ram`, an exhausted tmpfs,
    or staged outputs exceeding `max_bytes` raises `RamBudgetError`.
    """
    if max_bytes <= 0:
        raise RamBudgetError(f"RAM budget max_bytes must be positive, got {max_bytes}")
    root = pathlib.Path(ram_root)
    if not root.exists() or not root.is_dir():
        raise RamBudgetError(
            f"RAM stage root {root} does not exist or is not a directory; "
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
    stage_bytes = dir_size_bytes(stage_dir) if stage_dir is not None else 0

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
) -> dict:
    """Verify the 8 GiB RAM budget, then copy staged cell outputs into `dest_dir`."""
    src = pathlib.Path(stage_dir)
    dst = pathlib.Path(dest_dir)
    root = pathlib.Path(ram_root) if ram_root is not None else src.parent
    budget = check_ram_budget(root, src, max_bytes=max_bytes, statvfs=statvfs)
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
    """Remove `<ram_root>/<job_id>` only — refuses to remove `ram_root` or outside paths."""
    root = pathlib.Path(ram_root).resolve()
    target = pathlib.Path(stage_dir).resolve()
    if target == root or target.parent != root:
        raise QuietCellError(
            f"refusing to remove {target}: must be a direct child of RAM root {root}"
        )
    if not target.exists():
        return False
    shutil.rmtree(target)
    return True


def parse_threads_spec(spec: str | list[int] | tuple[int, ...] | None) -> list[int]:
    """Parse a comma- or whitespace-separated thread budget list into integers."""
    if spec is None:
        return []
    if isinstance(spec, (list, tuple, set)):
        return [int(t) for t in spec]
    tokens = [tok for tok in re.split(r"[\s,]+", str(spec).strip()) if tok]
    return [int(tok) for tok in tokens]


def includes_16t(threads: str | list[int] | tuple[int, ...] | None) -> bool:
    """Return True when the job's thread budgets include the 16T row."""
    return 16 in parse_threads_spec(threads)


def validate_units(units) -> tuple[str, ...]:
    """Validate user systemd unit names, explicitly forbidding system units."""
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
    """Build environment for `systemctl --user`, filling XDG_RUNTIME_DIR in Slurm shells."""
    env = dict(os.environ if base_env is None else base_env)
    if "XDG_RUNTIME_DIR" not in env and hasattr(os, "getuid"):
        runtime_dir = pathlib.Path(f"/run/user/{os.getuid()}")
        if runtime_dir.is_dir():
            env["XDG_RUNTIME_DIR"] = str(runtime_dir)
            bus = runtime_dir / "bus"
            if "DBUS_SESSION_BUS_ADDRESS" not in env and bus.exists():
                env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={bus}"
    return env


class ServiceController:
    """Stop and unconditionally restore user systemd units (`kache.service`, `docker.service`).

    Always invokes `systemctl --user` (never system scope) and forbids `containerd`
    and `tailscaled`. If `stop` fails for any unit, the reason is recorded and
    `restore_all()` still attempts `systemctl --user start` for every unit.
    """

    def __init__(
        self,
        units=DEFAULT_QUIET_UNITS,
        *,
        systemctl: str = "systemctl",
        runner=subprocess.run,
        env: dict[str, str] | None = None,
    ):
        self.units = validate_units(units)
        self.systemctl = systemctl
        self.runner = runner
        self.env = env
        self._records: list[dict] = []
        self._stopped = False
        self._restored = False

    def _run_user_ctl(self, action: str, unit: str) -> tuple[bool, str | None]:
        cmd = [self.systemctl, "--user", action, unit]
        run_env = self.env if self.env is not None else systemd_user_env()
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
        for unit in self.units:
            ok, err = self._run_user_ctl("stop", unit)
            self._records.append({
                "unit": unit,
                "scope": "user",
                "stop_status": "stopped" if ok else "failed",
                "stop_error": None if ok else err,
                "restore_status": "not_attempted",
                "restore_error": None,
            })
        self._stopped = True
        return self.records()

    def restore_all(self) -> list[dict]:
        """Attempt `systemctl --user start` for every unit (idempotent, even after stop failure)."""
        if self._restored:
            return self.records()
        if not self._records:
            self._records = [
                {
                    "unit": unit,
                    "scope": "user",
                    "stop_status": "skipped",
                    "stop_error": None,
                    "restore_status": "not_attempted",
                    "restore_error": None,
                }
                for unit in self.units
            ]
        for entry in self._records:
            ok, err = self._run_user_ctl("start", entry["unit"])
            entry["restore_status"] = "restored" if ok else "failed"
            entry["restore_error"] = None if ok else err
        self._restored = True
        return self.records()

    def records(self) -> list[dict]:
        return [dict(entry) for entry in self._records]


class QuietCellSession:
    """Context manager coordinating `/bench-ram/<job_id>`, service quiet/restore, and traps."""

    def __init__(
        self,
        *,
        job_id: str | None = None,
        ram_root: str | pathlib.Path | None = None,
        max_bytes: int | None = None,
        enable_ram: bool = True,
        manage_services: bool = False,
        units=DEFAULT_QUIET_UNITS,
        systemctl: str = "systemctl",
        runner=subprocess.run,
        env: dict[str, str] | None = None,
        statvfs=os.statvfs,
        own_stage_root: bool = True,
        stage_subdir: str | None = None,
        install_signal_handlers: bool = True,
    ):
        self.env = env
        self.enable_ram = bool(enable_ram)
        self.manage_services = bool(manage_services)
        self.own_stage_root = bool(own_stage_root)
        self.stage_subdir = stage_subdir
        self.statvfs = statvfs
        self.install_signal_handlers = install_signal_handlers

        self.job_id: str | None = None
        self.ram_root: pathlib.Path | None = None
        self.max_bytes: int = resolve_max_bytes(max_bytes, env=env)
        self.stage_root: pathlib.Path | None = None
        self.stage_work_dir: pathlib.Path | None = None
        self.stage_tmp_dir: pathlib.Path | None = None
        self.peak_bytes: int = 0
        self.cleaned: bool = False
        self.copied_to: str | None = None

        if self.enable_ram:
            self.job_id = resolve_job_id(job_id, env=env)
            self.ram_root = resolve_ram_root(ram_root, env=env)
            self.stage_root = resolve_stage_root(self.job_id, ram_root=self.ram_root, env=env)
        elif job_id or (env or os.environ).get("SLURM_JOB_ID"):
            self.job_id = resolve_job_id(job_id, env=env)

        self.controller = (
            ServiceController(units, systemctl=systemctl, runner=runner, env=env)
            if self.manage_services
            else None
        )
        self._prev_handlers: dict[int, object] = {}
        self._stage_created: bool = False
        self._stop_attempted: bool = False
        self._closing: bool = False

    def _on_signal(self, signum, _frame):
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
                    self.stage_root if self.stage_root.exists() else None,
                    max_bytes=self.max_bytes,
                    statvfs=self.statvfs,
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
                self.controller.stop_all()
        except BaseException:
            self.close()
            raise
        return self

    def check_budget(self, *, required_free_bytes: int = 0) -> dict | None:
        """Check current RAM usage against the 8 GiB budget and update `peak_bytes`."""
        if not self.enable_ram:
            return None
        assert self.ram_root is not None and self.stage_root is not None
        info = check_ram_budget(
            self.ram_root,
            self.stage_root,
            max_bytes=self.max_bytes,
            required_free_bytes=required_free_bytes,
            statvfs=self.statvfs,
        )
        self.peak_bytes = max(self.peak_bytes, info["stage_bytes"])
        return info

    def restore_services(self) -> list[dict]:
        """Restore stopped user services now (idempotent; also called on exit)."""
        if self.controller is None:
            return []
        return self.controller.restore_all()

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
        )
        self.peak_bytes = max(self.peak_bytes, result["bytes_copied"])
        self.copied_to = label if label is not None else str(dest_dir)
        return result

    def cleanup_ram(self) -> bool:
        """Remove the job's RAM stage directory (or sub-stage if owned by an outer wrapper)."""
        if not self.enable_ram or self.cleaned:
            return False
        assert self.ram_root is not None and self.stage_root is not None
        if self.own_stage_root:
            removed = cleanup_stage_dir(self.stage_root, ram_root=self.ram_root)
            self.cleaned = True
            return removed
        if self.stage_work_dir is not None and self.stage_work_dir.exists():
            shutil.rmtree(self.stage_work_dir)
            self.cleaned = True
            return True
        self.cleaned = True
        return False

    def build_record(
        self,
        *,
        copied_to: str | None = None,
        cleaned: bool | None = None,
        external_services: list[dict] | None = None,
        services_requested: bool | None = None,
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
        return {
            "job_id": self.job_id,
            "ram_stage": ram_stage,
            "services_requested": req,
            "services": services,
        }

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
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def _service_fragment(entry: dict) -> str:
    stop = entry.get("stop_status") or "unknown"
    if stop == "failed" and entry.get("stop_error"):
        stop_text = f"stop failed: {entry['stop_error']}"
    else:
        stop_text = stop
    restore = entry.get("restore_status") or "unknown"
    if restore == "failed" and entry.get("restore_error"):
        restore_text = f"restore failed: {entry['restore_error']}"
    else:
        restore_text = restore
    return f"`{entry['unit']}` ({stop_text} -> {restore_text})"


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
    return f"- quiet cell: {ram_text}; {svc_text}"


def env_flag(name: str, env: dict[str, str] | None = None) -> bool:
    """True when an environment variable is set to a truthy toggle (`1`, `true`, `yes`, `on`)."""
    source_env = os.environ if env is None else env
    return str(source_env.get(name) or "").strip().lower() in ("1", "true", "yes", "on")


def _cmd_check_budget(args) -> int:
    ram_root = resolve_ram_root(args.ram_root)
    max_bytes = resolve_max_bytes(args.max_bytes)
    stage_dir = pathlib.Path(args.stage_dir) if args.stage_dir else None
    try:
        info = check_ram_budget(
            ram_root,
            stage_dir,
            max_bytes=max_bytes,
            required_free_bytes=args.required_free_bytes,
        )
    except RamBudgetError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(info))
    return 0


def _cmd_copy_back(args) -> int:
    ram_root = resolve_ram_root(args.ram_root)
    max_bytes = resolve_max_bytes(args.max_bytes)
    try:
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
    ram_root = resolve_ram_root(args.ram_root)
    try:
        cleanup_stage_dir(args.stage_dir, ram_root=ram_root)
    except QuietCellError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


def _cmd_write_manifest(args) -> int:
    services = json.loads(args.services_json) if args.services_json else []
    record = {
        "job_id": args.job_id,
        "ram_stage": {
            "enabled": not args.no_ram,
            "ram_root": None if args.no_ram else str(resolve_ram_root(args.ram_root)),
            "stage_dir": None if args.no_ram else args.stage_dir,
            "max_bytes": resolve_max_bytes(args.max_bytes),
            "peak_bytes": int(args.peak_bytes),
            "copied_to": args.copied_to,
            "cleaned": bool(args.cleaned),
        },
        "services_requested": bool(args.services_requested),
        "services": services,
    }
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


def _cmd_run(args) -> int:
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        print("ERROR: quiet_cell run requires a command after --", file=sys.stderr)
        return 2
    manage_services = bool(args.quiet_services) or includes_16t(args.threads)
    units = tuple(args.unit) if args.unit else DEFAULT_QUIET_UNITS
    try:
        validate_units(units)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    cmd_rc = 0
    budget_err: RamBudgetError | None = None
    record: dict | None = None
    try:
        with QuietCellSession(
            job_id=args.job_id,
            ram_root=args.ram_root,
            max_bytes=args.max_bytes,
            enable_ram=not args.no_ram,
            manage_services=manage_services,
            units=units,
            systemctl=args.systemctl,
        ) as session:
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
            proc = subprocess.run(command, env=child_env, check=False)
            cmd_rc = proc.returncode
            session.restore_services()
            try:
                session.check_budget()
                if args.dest and session.enable_ram:
                    session.copy_to(args.dest)
            except RamBudgetError as exc:
                budget_err = exc
            record = session.build_record(cleaned=True)
            if args.quiet_json:
                out = pathlib.Path(args.quiet_json)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(record, indent=2) + "\n")
            elif args.dest and budget_err is None:
                write_sidecar(args.dest, record)
    except QuietCellError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if budget_err is not None:
        print(f"ERROR: {budget_err}", file=sys.stderr)
        return 2
    if record is not None:
        print(format_report_line(record), file=sys.stderr)
    return cmd_rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="campaign-quiet-cell",
        description="Slurm job-side /bench-ram staging and user-service quiet/restore harness.",
    )
    sub = ap.add_subparsers(dest="subcommand", required=True)

    p_run = sub.add_parser("run", help="run a cell command under /bench-ram staging and service trap")
    p_run.add_argument("--job-id", default=None, help="explicit job ID (defaults to SLURM_JOB_ID)")
    p_run.add_argument("--ram-root", default=None, help="tmpfs root (default: /bench-ram)")
    p_run.add_argument("--max-bytes", type=int, default=None, help="max staged bytes (default: 8 GiB)")
    p_run.add_argument("--no-ram", action="store_true", help="disable /bench-ram staging")
    p_run.add_argument("--dest", default=None, help="copy staged outputs from $BENCH_RAM_OUT here after cell")
    p_run.add_argument("--quiet-json", default=None, help="write quiet.json manifest to this path")
    p_run.add_argument("--quiet-services", action="store_true", help="stop/restore user services regardless of threads")
    p_run.add_argument("--threads", default=None, help="thread list (e.g. 1,4,8,16); stops user services if 16 is present")
    p_run.add_argument("--unit", action="append", default=[], help="user systemd unit override (repeatable)")
    p_run.add_argument("--systemctl", default="systemctl", help="systemctl binary (for offline tests)")
    p_run.add_argument("command", nargs=argparse.REMAINDER, help="command to run (preceded by --)")
    p_run.set_defaults(func=_cmd_run)

    p_chk = sub.add_parser("check-budget", help="fail closed if /bench-ram is unavailable or exceeds 8 GiB")
    p_chk.add_argument("--ram-root", default=None)
    p_chk.add_argument("--stage-dir", default=None)
    p_chk.add_argument("--max-bytes", type=int, default=None)
    p_chk.add_argument("--required-free-bytes", type=int, default=0)
    p_chk.add_argument("--json", action="store_true")
    p_chk.set_defaults(func=_cmd_check_budget)

    p_cp = sub.add_parser("copy-back", help="verify budget then copy staged outputs to destination")
    p_cp.add_argument("--ram-root", default=None)
    p_cp.add_argument("--stage-dir", required=True)
    p_cp.add_argument("--dest", required=True)
    p_cp.add_argument("--max-bytes", type=int, default=None)
    p_cp.add_argument("--json", action="store_true")
    p_cp.set_defaults(func=_cmd_copy_back)

    p_rm = sub.add_parser("cleanup", help="remove /bench-ram/<job_id> safely")
    p_rm.add_argument("--ram-root", default=None)
    p_rm.add_argument("--stage-dir", required=True)
    p_rm.set_defaults(func=_cmd_cleanup)

    p_wm = sub.add_parser("write-manifest", help="write quiet.json from shell harness state")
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
    p_wm.add_argument("--print-line", action="store_true")
    p_wm.set_defaults(func=_cmd_write_manifest)

    p_fmt = sub.add_parser("format-line", help="print the 1-line report summary for a quiet.json or run dir")
    p_fmt.add_argument("path")
    p_fmt.set_defaults(func=_cmd_format_line)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
