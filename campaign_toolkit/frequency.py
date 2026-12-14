"""The clock and the temperature *during* a measured cell (campaign-toolkit#119).

`host.power` records the power state once, before a run. That says the cap was set, not that
the measured CPUs held it under the cell's load. This module samples, at a low rate while a
cell runs, the `scaling_cur_freq` of the row's measured CPUs and the highest hwmon temperature,
so a cell recorded under a clock dip is visible as one.

Every sysfs read goes through a root path, and a file that is absent or unreadable is `None`,
never a crash and never a fabricated 0: the same code runs on a laptop, in a container and on
macOS, where it reports almost nothing. The samples are retained beside the cell's CSV (the
`<csv>.freq.csv` sidecar, next to `<csv>.affinity`) and summarised per thread row in the run
manifest. A profile may declare `min_freq_khz`; a row below it carries a problem, the recorder
exits non-zero and the run is not published -- the same mechanics a bad CPU allocation uses.

The recorder uses acknowledged b1 boundaries from the selected `pinned.sh`: no reads occur
in idle gates or retry waits, and rejected attempts contribute no samples. The first periodic
read is one interval after start; a short cell may honestly produce no samples.
"""
from __future__ import annotations

import csv
import hashlib
import os
import pathlib
import select
import socket
import statistics
import subprocess
import threading
import time

CPU = "sys/devices/system/cpu"
HWMON = "sys/class/hwmon"

DEFAULT_INTERVAL_S = 10.0
SYSFS_ROOT = "/"

# The raw sidecar, one line per (sample, measured CPU). Blank cells are unreadable files.
SAMPLE_FIELDS = ("timestamp_unix", "sample", "cpu", "freq_khz", "temp_max_c")

# The statistic keys a campaign maps to its own CSV column names (`row_samples.columns`).
SAMPLE_STATS = ("freq_khz_min", "freq_khz_mean", "temp_max_c")

SOURCE = ("sysfs: each measured CPU's cpufreq/scaling_cur_freq and the highest "
          "/sys/class/hwmon/hwmon*/temp*_input")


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


def summarise(samples) -> dict:
    """The row's `freq_khz: {min, mean}` and `temp_max_c` over every sample and measured CPU.

    A statistic with no readable value is `None`, not 0 and not a partial average pretending to
    cover CPUs whose sysfs file was absent.
    """
    values = [value for sample in samples for value in sample["freq_khz"].values()
              if value is not None]
    temps = [sample["temp_max_c"] for sample in samples if sample["temp_max_c"] is not None]
    return {
        "freq_khz": ({"min": min(values), "mean": round(statistics.fmean(values), 3)}
                     if values else None),
        "temp_max_c": max(temps) if temps else None,
        "sample_count": len(samples),
    }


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
    """A sampled cell cannot hide another cell's missing evidence or real clock dip."""
    statuses = {cell["status"] for cell in cells}
    status = ("below_min_freq" if "below_min_freq" in statuses else
              "unmeasured" if "unmeasured" in statuses else "ok")
    return status, [f"{cell['sample_file']}: {problem}"
                    for cell in cells for problem in cell["problems"]]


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
                        sampler.samples.clear()
                        state = "running"
                    elif marker == "stop" and state == "running":
                        state = "stopped"
                    elif marker in ("accept", "discard") and state == "stopped":
                        verdict_received = True
                        accepted = marker == "accept"
                        if not accepted:
                            sampler.samples.clear()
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


def write_samples(path, samples) -> None:
    """Write the raw samples as `<csv>.freq.csv`: one line per measured CPU per sample."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SAMPLE_FIELDS))
        writer.writeheader()
        for index, sample in enumerate(samples):
            temp = "" if sample["temp_max_c"] is None else sample["temp_max_c"]
            for cpu, value in sample["freq_khz"].items():
                writer.writerow({"timestamp_unix": sample["timestamp"], "sample": index,
                                 "cpu": cpu, "freq_khz": "" if value is None else value,
                                 "temp_max_c": temp})


def _cell(stats, key):
    if not stats:
        return ""
    if key == "freq_khz_min":
        return "" if stats.get("freq_khz") is None else stats["freq_khz"]["min"]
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


def annotate_csv(path, stats, columns) -> bool:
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
    if not wanted or not path.exists():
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
    for row in rows:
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
    (`unobserved`) instead of omitting it. `clock` and `sample` are injectable, which is how
    the tests sample a fake sysfs tree at a fixed fake clock without a real thread.
    """

    def __init__(self, cpus, observer=None, interval=DEFAULT_INTERVAL_S, root=None,
                 clock=time.time, sample=None):
        self.cpus = tuple(sorted(cpus))
        self.observer = tuple(sorted(observer or ()))
        self.interval = interval
        self.root = SYSFS_ROOT if root is None else root
        self.clock = clock
        self.sample = sample or sample_once
        self.samples: list[dict] = []
        self.pin_error: str | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._closed = False
        self._thread: threading.Thread | None = None

    def take(self) -> dict:
        """One sample now, appended to `samples` unless the sampler has been stopped."""
        sample = self.sample(self.root, self.cpus, self.clock())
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
        return self
