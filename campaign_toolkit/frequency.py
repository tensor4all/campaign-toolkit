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

The first sample is taken before `pinned.sh` runs its idle gate. On a host that scales the clock
down at idle that idle value is part of the row's `min`, so a cell that held the floor while it was
measured can still trip a declared `min_freq_khz`. The guard is opt-in; this is stated, not
corrected here.
"""
from __future__ import annotations

import csv
import os
import pathlib
import statistics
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

    Absent (`None`) is no guard: the row is `ok` even when nothing was readable, because the
    manifest and the sidecar say the value is null rather than a number. A row whose cells all
    failed (`cells == 0`) has no measured cell to evaluate against `min_freq_khz` (the failure is
    already recorded in `failed_cells`), so it is `ok` here rather than `unmeasured`. Otherwise a
    declared guard whose frequency could not be read is `unmeasured` and a problem: a row that
    cannot show it held the floor is not evidence that it did.

    `cells` is keyword-only and required (#131(7)): a caller that leaves it out would silently get
    the old `unmeasured` for a row that measured nothing, so this is a deliberate break for
    out-of-tree callers of the public `frequency.guard` - pass `cells=row["cells"]`.
    """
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
        self._ready = threading.Event()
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

    def _run(self) -> None:
        self._pin_thread()
        self._ready.set()
        while True:
            self.take()
            if self._stop.wait(self.interval):
                return

    def start(self) -> "Sampler":
        if self.cpus and self._thread is None:
            self._thread = threading.Thread(target=self._run, name="campaign-frequency",
                                            daemon=True)
            self._thread.start()
            # Wait until the sampling thread has taken its affinity (or failed to) before the
            # measured process starts, so the first sample is taken from the intended CPUs.
            self._ready.wait(timeout=5.0)
        return self

    def stop(self) -> "Sampler":
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, min(self.interval, 30.0)))
            # Keep the handle when the bounded join did not finish: the thread is still alive and
            # a later `start()` must not start a second one. `_closed` still stops it appending.
            if not self._thread.is_alive():
                self._thread = None
        with self._lock:
            self._closed = True
        return self

    def __enter__(self) -> "Sampler":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
