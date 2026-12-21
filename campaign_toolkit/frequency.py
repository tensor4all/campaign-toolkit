"""The clock and the temperature *during* a measured cell (campaign-toolkit#119, #153).

`host.power` records the power state once, before a run. That says the cap was set, not that
the measured CPUs held it under the cell's load. This module samples, several times while a cell
runs, each measured CPU's effective frequency (using APERF/MPERF delta ratios where the host
exposes them, falling back to sysfs `scaling_cur_freq`) and the highest hwmon temperature, so a
cell recorded under a clock dip is visible as one.

Every sysfs/MSR/perf read goes through a root path or safe probe, and a file or counter that is
absent or unreadable is `None`, never a crash and never a fabricated 0: the same code runs on a
laptop, in a container and on macOS, where it reports almost nothing. The samples are retained
beside the cell's CSV (the `<csv>.freq.csv` sidecar, next to `<csv>.affinity`) and summarised
per thread row in the run manifest (including min, median and mean). A profile may declare
`min_freq_khz`; a sample below the floor is recorded (`status: below_min_freq`,
`frequency_below_floor: true`, offending cell and round, and a single `WARNING` line on stderr)
without failing the cell, altering exit code or `accepted`, blocking `--dest` copy, or blocking
publication (#153). Only missing evidence (`unmeasured`) still fails closed.

The recorder uses acknowledged b1 boundaries from the selected `pinned.sh`: no reads occur
in idle gates or retry waits, and rejected attempts contribute no samples. At `start`, any
APERF/MPERF baseline counters are snapshotted without recording an idle sample; periodic reads
then run every `interval` seconds while the cell is computing.
"""
from __future__ import annotations

import csv
from contextlib import suppress
import ctypes
import hashlib
import os
import pathlib
import platform
import re
import select
import socket
import stat
import statistics
import struct
import subprocess
import sys
import threading
import time

CPU = "sys/devices/system/cpu"
HWMON = "sys/class/hwmon"
MSR_PMU = "sys/bus/event_source/devices/msr"

MSR_IA32_MPERF = 0xE7
MSR_IA32_APERF = 0xE8
_SYS_PERF_EVENT_OPEN_X86_64 = 298
_PERF_FLAG_FD_CLOEXEC = 8
_UINT64_MASK = (1 << 64) - 1
_EVENT_RE = re.compile(r"event=(0x[0-9a-fA-F]+|[0-9]+)")

DEFAULT_INTERVAL_S = 1.0
SYSFS_ROOT = "/"

# The raw sidecar, one line per (sample, measured CPU). Blank cells are unreadable files.
SAMPLE_FIELDS = ("timestamp_unix", "sample", "cpu", "freq_khz", "temp_max_c")

# The statistic keys a campaign maps to its own CSV column names (`row_samples.columns`).
SAMPLE_STATS = ("freq_khz_min", "freq_khz_mean", "temp_max_c")

SOURCE = ("sysfs: each measured CPU's cpufreq/scaling_cur_freq and the highest "
          "/sys/class/hwmon/hwmon*/temp*_input")
SOURCE_APERF_MPERF = (
    "APERF/MPERF (delta IA32_APERF/IA32_MPERF * base frequency, fallback sysfs "
    "cpufreq/scaling_cur_freq) and the highest /sys/class/hwmon/hwmon*/temp*_input"
)


class _PerfEventAttr(ctypes.Structure):
    """Minimal Linux x86_64 `struct perf_event_attr` for MSR PMU counters."""
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("size", ctypes.c_uint32),
        ("config", ctypes.c_uint64),
        ("sample_period", ctypes.c_uint64),
        ("sample_type", ctypes.c_uint64),
        ("read_format", ctypes.c_uint64),
        ("flags", ctypes.c_uint64),
        ("wakeup_events", ctypes.c_uint32),
        ("bp_type", ctypes.c_uint32),
        ("config1", ctypes.c_uint64),
        ("config2", ctypes.c_uint64),
        ("branch_sample_type", ctypes.c_uint64),
        ("sample_regs_user", ctypes.c_uint64),
        ("sample_stack_user", ctypes.c_uint32),
        ("clockid", ctypes.c_int32),
        ("sample_regs_intr", ctypes.c_uint64),
        ("aux_watermark", ctypes.c_uint32),
        ("sample_max_stack", ctypes.c_uint16),
        ("__reserved_2", ctypes.c_uint16),
    ]


def _text(path) -> str | None:
    try:
        return pathlib.Path(path).read_text().strip()
    except (OSError, UnicodeDecodeError):
        return None


def _int(path) -> int | None:
    text = _text(path)
    if text is None:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def scaling_cur_freq(root, cpu) -> int | None:
    """One CPU's current frequency in kHz, or None when the host exposes no such file."""
    return _int(pathlib.Path(root) / f"{CPU}/cpu{cpu}/cpufreq/scaling_cur_freq")


PROC_CPUINFO = pathlib.Path("/proc/cpuinfo")


def cpuinfo_mhz():
    """Read reported MHz by logical CPU; this is not effective-clock evidence."""
    values = {}
    for block in (_text(PROC_CPUINFO) or "").split("\n\n"):
        fields = {key.strip(): value.strip() for key, sep, value in
                  (line.partition(":") for line in block.splitlines()) if sep}
        with suppress(KeyError, ValueError):
            mhz = float(fields["cpu MHz"])
            if 0 < mhz < float("inf"):
                values[str(int(fields["processor"]))] = mhz
    return values


def base_freq_khz(root, cpu) -> int | None:
    """One CPU's nominal/base reference frequency in kHz for APERF/MPERF scaling, or None.

    Checks `cpufreq/base_frequency` (kHz), `cpufreq/amd_pstate_nominal_freq` (kHz, or MHz on
    older kernels), and `acpi_cppc/nominal_freq` (MHz). Values below 100,000 are scaled from
    MHz to kHz so firmware MHz tables are never misread as kHz.
    """
    base = pathlib.Path(root) / f"{CPU}/cpu{cpu}"
    for rel, mhz_threshold in (
        ("cpufreq/base_frequency", None),
        ("cpufreq/amd_pstate_nominal_freq", 100_000),
        ("acpi_cppc/nominal_freq", 100_000),
    ):
        value = _int(base / rel)
        if value is not None and value > 0:
            if mhz_threshold is not None and value < mhz_threshold:
                return value * 1000
            return value
    return None


def read_msr_aperf_mperf(root, cpu) -> tuple[int, int] | None:
    """Read `(IA32_APERF, IA32_MPERF)` from `<root>/dev/cpu/<cpu>/msr`, or None.

    Only reads a character device (`S_ISCHR`), because Linux's msr device interprets `pread`
    offsets as MSR register addresses (`0xE7`, `0xE8`) rather than overlapping byte offsets.
    """
    path = pathlib.Path(root) / f"dev/cpu/{cpu}/msr"
    try:
        st = os.stat(path)
        if not stat.S_ISCHR(st.st_mode):
            return None
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return None
    try:
        raw_aperf = os.pread(fd, 8, MSR_IA32_APERF)
        raw_mperf = os.pread(fd, 8, MSR_IA32_MPERF)
        if len(raw_aperf) != 8 or len(raw_mperf) != 8:
            return None
        (aperf,) = struct.unpack("<Q", raw_aperf)
        (mperf,) = struct.unpack("<Q", raw_mperf)
        return aperf, mperf
    except (OSError, struct.error):
        return None
    finally:
        os.close(fd)


def _parse_pmu_event_code(path) -> int | None:
    text = _text(path)
    if not text:
        return None
    match = _EVENT_RE.search(text)
    if not match:
        return None
    try:
        return int(match.group(1), 0)
    except ValueError:
        return None


class _PerfAperfMperfReader:
    """Read per-CPU `msr/aperf` and `msr/mperf` via Linux `perf_event_open`, if exposed."""

    def __init__(self, root, cpus):
        self._fds: dict[int, tuple[int, int]] = {}
        self._init_fds(root, cpus)

    def _init_fds(self, root, cpus) -> None:
        if (str(root) != "/" or not sys.platform.startswith("linux")
                or platform.machine() not in ("x86_64", "AMD64")):
            return
        pmu = pathlib.Path(root) / MSR_PMU
        pmu_type = _int(pmu / "type")
        aperf_cfg = _parse_pmu_event_code(pmu / "events/aperf")
        mperf_cfg = _parse_pmu_event_code(pmu / "events/mperf")
        if pmu_type is None or aperf_cfg is None or mperf_cfg is None:
            return
        try:
            libc = ctypes.CDLL(None, use_errno=True)
        except OSError:
            return

        def open_counter(cpu: int, config: int) -> int:
            attr = _PerfEventAttr()
            attr.type = pmu_type
            attr.size = ctypes.sizeof(attr)
            attr.config = config
            return int(libc.syscall(
                _SYS_PERF_EVENT_OPEN_X86_64,
                ctypes.byref(attr),
                ctypes.c_int(-1),
                ctypes.c_int(cpu),
                ctypes.c_int(-1),
                ctypes.c_ulong(_PERF_FLAG_FD_CLOEXEC),
            ))

        for cpu in cpus:
            fd_a = open_counter(cpu, aperf_cfg)
            if fd_a < 0:
                continue
            fd_m = open_counter(cpu, mperf_cfg)
            if fd_m < 0:
                os.close(fd_a)
                continue
            self._fds[cpu] = (fd_a, fd_m)

    def read(self, cpu: int) -> tuple[int, int] | None:
        pair = self._fds.get(cpu)
        if pair is None:
            return None
        fd_a, fd_m = pair
        try:
            raw_a = os.read(fd_a, 8)
            raw_m = os.read(fd_m, 8)
            if len(raw_a) != 8 or len(raw_m) != 8:
                return None
            (aperf,) = struct.unpack("<Q", raw_a)
            (mperf,) = struct.unpack("<Q", raw_m)
            return aperf, mperf
        except (OSError, struct.error):
            return None

    def close(self) -> None:
        for fd_a, fd_m in self._fds.values():
            for fd in (fd_a, fd_m):
                try:
                    os.close(fd)
                except OSError:
                    pass
        self._fds.clear()


def aperf_mperf_freq_khz(
    prev: tuple[int, int],
    curr: tuple[int, int],
    base_khz: int | None,
) -> int | None:
    """Effective CPU frequency (kHz) from two `(aperf, mperf)` snapshots and a base frequency."""
    if base_khz is None or base_khz <= 0:
        return None
    delta_aperf = (curr[0] - prev[0]) & _UINT64_MASK
    delta_mperf = (curr[1] - prev[1]) & _UINT64_MASK
    if delta_mperf <= 0:
        return None
    return int(round(base_khz * (delta_aperf / delta_mperf)))


def hwmon_temps(root) -> list[float]:
    """Every readable hwmon temperature below `root`, in degrees Celsius.

    A `temp*_input` is millidegrees on Linux. A file that is absent, unreadable or not an
    integer is skipped: the max is taken over the sensors that answered, and an empty list is
    the honest record when none did.
    """
    out = []
    for path in sorted((pathlib.Path(root) / HWMON).glob("hwmon*/temp*_input")):
        value = _int(path)
        if value is not None:
            out.append(value / 1000.0)
    return out


def sample_once(root=None, cpus=(), now=None) -> dict:
    """One sample: each measured CPU's frequency (kHz, or null) and the highest hwmon temperature."""
    root = SYSFS_ROOT if root is None else root
    timestamp = time.time() if now is None else now
    freqs = {str(cpu): scaling_cur_freq(root, cpu) for cpu in cpus}
    temps = hwmon_temps(root)
    return {"timestamp": timestamp, "freq_khz": freqs,
            "temp_max_c": max(temps) if temps else None}


def sample_minima(samples) -> list[int]:
    """The lowest readable measured CPU frequency (kHz) in each sample, in chronological order."""
    return [min(values)
            for sample in samples
            for values in ([value for value in sample["freq_khz"].values() if value is not None],)
            if values]


def summarise(samples) -> dict:
    """The row's `freq_khz: {min, median, mean}` and `temp_max_c` over every sample and measured CPU.

    A statistic with no readable value is `None`, not 0 and not a partial average pretending to
    cover CPUs whose sysfs file was absent.
    """
    values = [value for sample in samples for value in sample["freq_khz"].values()
              if value is not None]
    temps = [sample["temp_max_c"] for sample in samples if sample["temp_max_c"] is not None]
    return {
        "freq_khz": ({"min": min(values),
                      "median": round(float(statistics.median(values)), 3),
                      "mean": round(statistics.fmean(values), 3)}
                     if values else None),
        "temp_max_c": max(temps) if temps else None,
        "sample_count": len(samples),
    }


def below_floor_count(samples, min_freq_khz) -> int:
    """Count how many in-computation samples had at least one measured CPU below `min_freq_khz`."""
    if min_freq_khz is None:
        return 0
    return sum(
        1
        for sample in samples
        if any(
            value is not None and value < min_freq_khz
            for value in (sample.get("freq_khz") or {}).values()
        )
    )


def guard(min_freq_khz, stats, *, cells) -> tuple[str, list[str]]:
    """The row's status and problems against a profile's optional `min_freq_khz`.

    Zero samples in a successful cell is always `unmeasured`. Otherwise absent (`None`) is
    no floor guard: the row is `ok` even when nothing was readable, because the
    manifest and the sidecar say the value is null rather than a number. A row whose cells all
    failed (`cells == 0`) has no measured cell to evaluate against `min_freq_khz` (the failure is
    already recorded in `failed_cells`), so it is `ok` here rather than `unmeasured`. Otherwise a
    declared guard whose frequency could not be read is `unmeasured` and a problem: a row that
    cannot show it held the floor is not evidence that it did.

    `cells` is keyword-only and required (#131(7)): a caller that leaves it out would silently get
    the old `unmeasured` for a row that measured nothing, so this is a deliberate break for
    out-of-tree callers of the public `frequency.guard` - pass `cells=row["cells"]`.
    """
    if cells and stats.get("sample_count") == 0:
        return "unmeasured", ["no measurement produced: no in-cell frequency samples"]
    if min_freq_khz is None or cells == 0:
        return "ok", []
    freq = stats.get("freq_khz")
    if freq is None:
        return "unmeasured", [f"the profile declares min_freq_khz {min_freq_khz}, but no "
                              f"scaling_cur_freq sample was readable for this row"]
    if freq["min"] < min_freq_khz:
        return "below_min_freq", [f"the measured CPUs fell to {freq['min']} kHz, below the "
                                  f"profile's min_freq_khz {min_freq_khz}"]
    return "ok", []


def cell_verdict(cells):
    """A sampled cell cannot hide another cell's missing evidence or real clock dip.

    Missing evidence (`unmeasured`) takes precedence over a recorded floor dip
    (`below_min_freq`), because `unmeasured` remains a blocking failure whereas
    `below_min_freq` is recorded without failing the run (#153).
    """
    statuses = {cell["status"] for cell in cells}
    status = ("unmeasured" if "unmeasured" in statuses else
              "below_min_freq" if "below_min_freq" in statuses else "ok")
    return status, [f"{cell['sample_file']}: {problem}"
                    for cell in cells for problem in cell["problems"]]


def row_has_unmeasured(row) -> bool:
    """True when a frequency row or any of its accepted cells has status `unmeasured`."""
    if row.get("status") == "unmeasured":
        return True
    return any(cell.get("status") == "unmeasured" for cell in (row.get("cell_measurements") or ()))


def row_has_below_floor(row) -> bool:
    """True when a frequency row or any of its accepted cells has status `below_min_freq`."""
    if row.get("status") == "below_min_freq":
        return True
    return any(cell.get("status") == "below_min_freq" for cell in (row.get("cell_measurements") or ()))


BOUNDARY_PROTOCOL = "b1"


def script_identity(path) -> dict:
    """Check the selected copy, never substitute the toolkit's copy for a legacy script."""
    path = pathlib.Path(path).resolve()
    content = path.read_bytes()
    if b"# boundary-protocol: b1" not in content.splitlines():
        raise ValueError(f"{path}: requires boundary protocol {BOUNDARY_PROTOCOL}; "
                         "update this script in its owning repository before measuring")
    return {"path": str(path), "sha256": hashlib.sha256(content).hexdigest(),
            "protocol": BOUNDARY_PROTOCOL}


def run_pinned(args, *, sampler, env, **kwargs):
    """Run b1 with a private, acknowledged channel, independent of captured stdout/stderr.

    One observer thread both consumes boundaries and reads sysfs. STOP is acknowledged only
    after reads have ceased; the shell cannot enter its post-idle gate before that ACK.
    Only ACCEPT retains evidence. The command itself does not inherit the control descriptor.
    """
    if sampler is None:
        return subprocess.run(args, env=env, **kwargs)
    error = None
    accepted = False
    verdict_received = False
    parent, child = socket.socketpair()

    def observe():
        nonlocal accepted, verdict_received, error
        state = "idle"
        try:
            sampler._pin_thread()
            with parent.makefile("rb") as incoming:
                while not sampler._stop.is_set():
                    ready, _, _ = select.select([parent], [], [],
                                                sampler.interval if state == "running" else None)
                    if not ready:
                        sampler.take()
                        continue
                    message = incoming.readline()
                    if not message:
                        break
                    marker = message.decode().strip()
                    if marker == "start" and state == "idle":
                        verdict_received = False
                        accepted = False
                        sampler.reset_window()
                        state = "running"
                    elif marker == "stop" and state == "running":
                        state = "stopped"
                    elif marker in ("accept", "discard") and state == "stopped":
                        verdict_received = True
                        accepted = marker == "accept"
                        if not accepted:
                            sampler.discard_window()
                        state = "accepted" if accepted else "idle"
                    else:
                        raise ValueError(f"invalid b1 boundary {marker!r} in {state}")
                    parent.sendall(b"ok\n")
        except Exception as exc:
            error = exc
            try:
                parent.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        finally:
            if not accepted:
                sampler.samples.clear()

    worker = threading.Thread(target=observe, name="campaign-frequency", daemon=True)
    sampler._thread = worker
    try:
        worker.start()
        result = subprocess.run(args, env={**env, "PINNED_BOUNDARY_FD": str(child.fileno())},
                                pass_fds=(child.fileno(),), **kwargs)
    finally:
        child.close()
        try:
            parent.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        sampler.stop()
        parent.close()
    if worker.is_alive():
        raise RuntimeError("frequency sampler did not stop; no measurement accepted")
    if error is not None:
        raise RuntimeError(f"frequency boundary protocol failed: {error}") from error
    if result.returncode != 0:
        sampler.samples.clear()
        if not verdict_received:
            raise RuntimeError(
                f"frequency boundary protocol b1 failed: exit {result.returncode} without accept/discard record"
            )
    elif not accepted:
        raise RuntimeError("frequency boundary protocol b1: successful command supplied no accepted window")
    return result


def write_samples(path, samples, *, mode=None) -> None:
    """Write the raw samples as `<csv>.freq.csv`: one line per measured CPU per sample."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        fields = SAMPLE_FIELDS + (("mode", "proc_cpuinfo_mhz") if mode else ())
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, sample in enumerate(samples):
            temp = "" if sample["temp_max_c"] is None else sample["temp_max_c"]
            for cpu, value in sample["freq_khz"].items():
                writer.writerow({"timestamp_unix": sample["timestamp"], "sample": index,
                                 "cpu": cpu, "freq_khz": "" if value is None else value,
                                 "temp_max_c": temp,
                                 **({"mode": mode, "proc_cpuinfo_mhz":
                                     sample.get("proc_cpuinfo_mhz", {}).get(cpu)} if mode else {})})


def _cell(stats, key):
    if not stats:
        return ""
    if key == "freq_khz_min":
        return "" if stats.get("freq_khz") is None else stats["freq_khz"]["min"]
    if key == "freq_khz_median":
        return "" if stats.get("freq_khz") is None else stats["freq_khz"].get("median", "")
    if key == "freq_khz_mean":
        return "" if stats.get("freq_khz") is None else stats["freq_khz"]["mean"]
    return "" if stats.get("temp_max_c") is None else stats["temp_max_c"]


def wanted_columns(columns) -> list[tuple[str, str]]:
    """The `(statistic, column name)` pairs `columns` declares, in `SAMPLE_STATS` order.

    `columns` maps a statistic to the column name the campaign declares
    (`row_samples.columns`); a statistic mapped to an empty name declares nothing, so a campaign
    with no declared columns gets `[]` here and nothing to annotate or warn about.
    """
    return [(key, columns[key]) for key in SAMPLE_STATS if columns.get(key)]


def annotate_csv(path, stats, columns, *, mode=None) -> bool:
    """Add the campaign's declared sample columns to one cell's CSV.

    `columns` maps a statistic (`freq_khz_min`, `freq_khz_mean`, `temp_max_c`) to the column
    name the campaign declares (`row_samples.columns`). The package holds no campaign's names.
    A column the harness already wrote is kept when it has a value; only empty cells are filled.
    The file is replaced atomically, so a reader never sees a half-rewritten CSV. Returns True
    when the CSV exists and was considered, False when there is nothing to annotate or when a
    ragged CSV (a row wider than its header) is skipped rather than crashing the cell loop.
    """
    path = pathlib.Path(path)
    wanted = wanted_columns(columns)
    if (not wanted and not mode) or not path.exists():
        return False
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    if not fields or any(None in row for row in rows):
        return False
    for _key, name in wanted:
        if name not in fields:
            fields.append(name)
    if mode and "mode" not in fields:
        fields.append("mode")
    for row in rows:
        if mode:
            row["mode"] = mode
        for key, name in wanted:
            if not str(row.get(name) or "").strip():
                row[name] = _cell(stats, key)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)
    return True


class Sampler:
    """Take frequency/temperature samples in the background while one cell runs.

    The sampling thread is pinned to the row's observer CPUs when the profile declares any,
    so the sampler does not disturb the measured cores. A row with no observer still samples,
    at the same rate, from wherever the recorder may run; the manifest records that fact
    (`unobserved`) instead of omitting it. When the host exposes APERF/MPERF (via Linux
    `perf_event_open` MSR PMU or `/dev/cpu/<cpu>/msr`) along with a nominal/base frequency,
    each periodic sample computes the delta APERF/MPERF effective frequency over the preceding
    interval and falls back to sysfs `scaling_cur_freq` when unavailable. `clock`, `sample`,
    and `aperf_mperf` are injectable for deterministic offline tests.
    """

    def __init__(self, cpus, observer=None, interval=DEFAULT_INTERVAL_S, root=None,
                 clock=time.time, sample=None, aperf_mperf=None, mode=None):
        self.mode = mode
        self.cpus = tuple(sorted(cpus))
        self.observer = tuple(sorted(observer or ()))
        self.interval = interval
        self.root = SYSFS_ROOT if root is None else root
        self.clock = clock
        self._custom_sample = sample
        self.sample = sample or sample_once
        self._aperf_mperf = aperf_mperf
        self._perf_reader = (
            _PerfAperfMperfReader(self.root, self.cpus)
            if (sample is None and aperf_mperf is None) else None
        )
        self._prev_counters: dict[int, tuple[int, int]] = {}
        self.used_aperf_mperf: bool = False
        self.samples: list[dict] = []
        self.pin_error: str | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._closed = False
        self._thread: threading.Thread | None = None

    def _read_counters(self, cpu: int) -> tuple[int, int] | None:
        if self._aperf_mperf is not None:
            return self._aperf_mperf(self.root, cpu)
        if self._perf_reader is not None:
            reading = self._perf_reader.read(cpu)
            if reading is not None:
                return reading
        return read_msr_aperf_mperf(self.root, cpu)

    def reset_window(self) -> None:
        """Clear prior attempt samples and snapshot baseline APERF/MPERF counters at cell start."""
        with self._lock:
            self.samples.clear()
        self._prev_counters.clear()
        if self._custom_sample is not None:
            return
        for cpu in self.cpus:
            if base_freq_khz(self.root, cpu) is None:
                continue
            counters = self._read_counters(cpu)
            if counters is not None:
                self._prev_counters[cpu] = counters

    def discard_window(self) -> None:
        """Drop samples and counter baselines from a discarded retry attempt."""
        with self._lock:
            self.samples.clear()
        self._prev_counters.clear()

    def _sample_default(self, now: float) -> dict:
        freqs: dict[str, int | None] = {}
        for cpu in self.cpus:
            value: int | None = None
            base_khz = base_freq_khz(self.root, cpu)
            if base_khz is not None:
                curr = self._read_counters(cpu)
                if curr is not None:
                    prev = self._prev_counters.get(cpu)
                    self._prev_counters[cpu] = curr
                    if prev is not None:
                        value = aperf_mperf_freq_khz(prev, curr, base_khz)
                        if value is not None:
                            self.used_aperf_mperf = True
            if value is None:
                value = scaling_cur_freq(self.root, cpu)
            freqs[str(cpu)] = value
        temps = hwmon_temps(self.root)
        return {"timestamp": now, "freq_khz": freqs,
                "temp_max_c": max(temps) if temps else None,
                **({"proc_cpuinfo_mhz": cpuinfo_mhz()} if self.mode else {})}

    def source_description(self) -> str:
        """Human-readable description of the sampling source actually used."""
        return SOURCE_APERF_MPERF if self.used_aperf_mperf else SOURCE

    def take(self) -> dict:
        """One sample now, appended to `samples` unless the sampler has been stopped."""
        now = self.clock()
        if self._custom_sample is not None:
            sample = self._custom_sample(self.root, self.cpus, now)
        else:
            sample = self._sample_default(now)
        # A thread still inside `take()` when `stop()`'s bounded join expires must not grow the
        # list that the caller is about to summarise or write (`_closed` is set under this lock).
        with self._lock:
            if not self._closed:
                self.samples.append(sample)
        return sample

    def _pin_thread(self) -> None:
        if not self.observer:
            return
        try:
            os.sched_setaffinity(0, set(self.observer))
        except (AttributeError, OSError) as exc:
            # Recorded rather than fatal: the samples still say what the clock was, and the
            # manifest's observer field says where they were meant to be taken from.
            self.pin_error = str(exc)

    def stop(self) -> "Sampler":
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, min(self.interval, 30.0)))
            # Keep the handle if the bounded join did not finish; `_closed` stops late appends.
            if not self._thread.is_alive():
                self._thread = None
        with self._lock:
            self._closed = True
        if self._perf_reader is not None:
            self._perf_reader.close()
        return self
