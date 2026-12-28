#!/usr/bin/env python3
"""Record one (profile, suite) run: build at a revision, verify, measure, publish.

Order matters and is enforced here:

1. one campaign-level admission lock is taken first and held across build,
   verify and timing. The campaign is one measurement at a time and no build
   while a measurement runs; a lock inside a per-revision target directory
   would let a second recorder build another revision during this one;
2. the harness is built out of the measured checkout (or this repository, when
   the campaign owns the harness), into a target directory keyed by revision;
3. the harness's `verify` runs over every population and thread budget (or, when the suite
   declares `verify.threads`, once per population at that one budget) before any
   timing, and a mismatch aborts the run (nothing is published from an
   unverified run);
4. each measurement goes through the pinned, idle-checked protocol script;
5. the written manifest is validated against its schema, and the recorded commit
   must resolve in the checkout it names.

The harness's `info` output and its CSV columns are its contract with the
recorder: `info` prints one `key=value` per line (the vendor identity is read
back from the binary rather than inferred from the arm requested), and `run
--csv` writes the columns the report reads. Both are declared by the campaign's
descriptor and by the harness, not restated here.
"""
import argparse
import contextlib
import csv
import datetime
import errno
import fcntl
import hashlib
import json
import math
import os
import pathlib
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import yaml

from . import allocation, descriptor, diagnostics, hostinfo, observer_audit, frequency, quiet_cell, run_state
from . import cells as cell_selector
from . import link_preflight, timing_evidence
from .campaign import (canonical_engines, check_cpu_sets, collector_engines, cpu_sets_for,
                       engines_for_arm, population_threads, populations, provider_of,
                       same_populations, threads_for, vendor_engines)


def _merge_csv_parts(parts, dest, selected):
    """Merge harness CSV part files, keeping only rows of the exact selected cells."""
    fieldnames = []
    rows = []
    seen = set()
    for path in parts:
        if not pathlib.Path(path).is_file():
            continue
        with open(path, newline="") as handle:
            reader = csv.DictReader(handle)
            for name in reader.fieldnames or []:
                if name not in fieldnames:
                    fieldnames.append(name)
            for row in reader:
                if not any(cell_selector.row_matches(cell, row) for cell in selected):
                    continue
                key = tuple(sorted((k, v or "") for k, v in row.items()))
                if key in seen:
                    continue
                seen.add(key)
                rows.append(row)
    for path in parts:
        try:
            pathlib.Path(path).unlink()
        except FileNotFoundError:
            pass
    if not fieldnames:
        return False
    dest = pathlib.Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return True


def _consolidate_sidecars(parts, final_csv):
    """Move the first harness-written ``<part>.affinity`` beside the merged CSV; drop the rest."""
    final_sidecar = pathlib.Path(str(final_csv) + ".affinity")
    moved = False
    for part in parts:
        sidecar = pathlib.Path(str(part) + ".affinity")
        if not sidecar.is_file():
            continue
        if not moved:
            os.replace(sidecar, final_sidecar)
            moved = True
        else:
            try:
                sidecar.unlink()
            except FileNotFoundError:
                pass


def _drop_sidecars(parts):
    for part in parts:
        try:
            pathlib.Path(str(part) + ".affinity").unlink()
        except FileNotFoundError:
            pass


def sh(cmd, **kw):
    print(f"+ {' '.join(str(c) for c in cmd)}", file=sys.stderr)
    try:
        return subprocess.run([str(c) for c in cmd], check=True, text=True,
                              capture_output=True, **kw)
    except subprocess.CalledProcessError as exc:
        # A failed command's captured output is the only explanation of the failure; without it a
        # whole measurement chain can abort with nothing but the exit code.
        for name, text in (("stdout", exc.stdout), ("stderr", exc.stderr)):
            if text:
                print(f"--- {name} (tail) ---\n{text.rstrip()[-4000:]}", file=sys.stderr)
        raise


def git(dir_, *args):
    return subprocess.run(["git", "-C", str(dir_), *args], check=True,
                          text=True, capture_output=True).stdout.strip()


def parse_cpu_list(text):
    cpus = set()
    for part in str(text).split(","):
        if not part:
            continue
        if "-" in part:
            low, high = part.split("-")
            cpus.update(range(int(low), int(high) + 1))
        else:
            cpus.add(int(part))
    return cpus


def sysfs_cpu_list(path):
    return parse_cpu_list(path.read_text()) if path.exists() else set()


def l3_domain(cpu):
    """The CPUs sharing `cpu`'s last-level cache, `cpu` included."""
    return sysfs_cpu_list(pathlib.Path(f"/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list")) or {cpu}


def can_pin():
    """Whether this host has the affinity interface every pinned check reads (Linux; not macOS)."""
    return hasattr(os, "sched_getaffinity")


def online_cpus():
    return sysfs_cpu_list(pathlib.Path("/sys/devices/system/cpu/online")) or set(os.sched_getaffinity(0))


def measured_cpus(cpu_sets):
    """The declared measured CPUs plus their SMT siblings: a busy sibling contends for the core."""
    measured = set()
    for spec in cpu_sets.values():
        for cpu in parse_cpu_list(spec):
            measured |= sysfs_cpu_list(pathlib.Path(
                f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")) or {cpu}
    return measured


def observer_cpus(cpu_sets):
    """CPUs outside every L3 domain a measured CPU belongs to: where the observing side belongs."""
    domains = set()
    for spec in cpu_sets.values():
        for cpu in parse_cpu_list(spec):
            domains |= l3_domain(cpu)
    return online_cpus() - domains


def format_cpu_list(cpus):
    """`[0,1,2,3,12,13]` -> `'0-3,12-13'`, the form the manifests and the refusal messages use."""
    return ", ".join(f"{low}" if high == low else f"{low}-{high}"
                     for low, high in ranges(sorted(cpus)))


def frequency_observer(profile, threads, measured_spec):
    """Where a row's frequency samples are taken from, and whether that is an observer at all.

    A profile that declares `thread_rows` names the observer per budget; its empty string is the
    honest "no observer" case (evo2 16T, ohtaka 128T), not a reason to omit the row. A profile
    without `thread_rows` (or without an entry for this budget) gets the CPUs outside the
    measured row's L3 domains, the same split the recorder uses. The source string is recorded
    so the reader knows which one applied.
    """
    rows = profile.get("thread_rows") or []
    for row in rows:
        if str(row.get("threads")) == str(threads):
            return {"cpus": parse_cpu_list(row.get("observer")) if row.get("observer") else set(),
                    "source": "the profile's thread_rows"}
    reason = (f"the profile's thread_rows has no {threads}T row"
              if rows else "the profile declares no thread_rows")
    return {"cpus": observer_cpus({"row": measured_spec}),
            "source": f"the host topology ({reason})"}


def observer_affinity(cpu_sets):
    """The observing side's CPUs as a record, not only as a precondition.

    `require_observer_off_measured_cpus` refuses an observer that overlaps the measured L3
    domains, but a refusal leaves no trace in an admitted run: nothing in the manifest says which
    CPUs the recorder actually ran on. The pin therefore lived only in the operator's shell, and a
    restarted agent silently loses it. This returns both sets - the affinity this process was
    recorded with, and the CPUs that were free of the measurement - so the manifest can state them
    instead of assuming them. Neither list is hardcoded; both come from this host's topology.
    """
    free_cpus = observer_cpus(cpu_sets)
    mine = set(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else set()
    record = {"affinity": format_cpu_list(mine), "free_cpus": format_cpu_list(free_cpus),
              "source": "os.sched_getaffinity(0) in the recording process"}
    if not free_cpus:
        # Read by `report_run`, which prints it on the page: without it a run recorded from the
        # measured cores themselves is indistinguishable from a properly split one.
        record["caveat"] = "observer unavailable: no CPU lies outside the measured L3 domains"
    return record


def warn_if_measured_cpus_span_l3_domains(cpu_sets):
    """A measured set may span L3 domains; say so, because every touched domain must stay quiet.

    Legitimate measurements can need more cores than one last-level cache serves, so spanning is
    not refused. What must not happen silently is a set that fills only part of several domains:
    the idle guard watches every domain the measurement touches (cache peers as well as SMT
    siblings), and unrelated work on the free cores of a touched domain would contend for the same
    cache. This is a warning to the operator, not a validity rule.
    """
    for threads, spec in cpu_sets.items():
        domains = {frozenset(l3_domain(cpu)) for cpu in parse_cpu_list(spec)}
        if len(domains) > 1:
            print(f"warning: the {threads}T CPU set {spec!r} spans the L3 domains "
                  f"{sorted(sorted(d) for d in domains)}; every CPU in those domains is watched by "
                  f"the idle guard, so the whole domains - not only the measured cores - must stay "
                  f"idle for the run to be admitted", file=sys.stderr)



# The observing side is judged on what it is *doing*, not on how long it has lived: a terminal
# daemon that has been up for a week but idles is not the threat, the agent that keeps working
# during the cells is. The sample is short, deterministic, and taken before the build.
OBSERVER_SAMPLE_SECONDS = 0.5
OBSERVER_BUSY_FRACTION = 0.01
OBSERVER_RETRY_SECONDS = 5
OBSERVER_RETRY_LIMIT_SECONDS = 60


def _proc_field(pid, prefix):
    try:
        for line in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith(prefix):
                return line.split(":", 1)[1].strip()
    except OSError:
        return None
    return None


def proc_affinity(pid):
    """The `Cpus_allowed_list` of one process, or None when it cannot be read."""
    allowed = _proc_field(pid, "Cpus_allowed_list:")
    return None if allowed is None else set(parse_cpu_list(allowed))


def proc_cpu_seconds(pid):
    """How much CPU the process has used since it started, or None when it cannot be read."""
    try:
        fields = pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        ticks = int(fields[11]) + int(fields[12])          # utime, stime
        return ticks / float(os.sysconf("SC_CLK_TCK"))
    except (OSError, ValueError, IndexError):
        return None


_SLURM_CGROUP_JOB = re.compile(r"(?:^|[/_.-])job[_-]?(\d+)(?=$|[/_.-])", re.MULTILINE)
_AMBIGUOUS = object()


def _valid_job_id(value):
    """A Slurm job id is a non-empty string of digits; anything else is no id."""
    value = (value or "").strip()
    return value if value.isdigit() else None


def _same_job(left, right):
    """Whether two job ids are both valid and equal (an absent id never matches)."""
    left = _valid_job_id(left)
    return left is not None and left == _valid_job_id(right)


def _proc_environ_value(pid, name):
    """One variable from `/proc/<pid>/environ`, or None when it cannot be read."""
    try:
        raw = pathlib.Path(f"/proc/{pid}/environ").read_bytes()
    except OSError:
        return None
    prefix = name.encode() + b"="
    for item in raw.split(b"\0"):
        if item.startswith(prefix):
            value = item[len(prefix):].decode(errors="replace").strip()
            return value or None
    return None


def _proc_cgroup_job_id(pid):
    """The Slurm job id named by `/proc/<pid>/cgroup`.

    Returns None when no job id is present and `_AMBIGUOUS` when the cgroup names
    more than one distinct job, so callers cannot mistake ambiguity for absence.
    """
    try:
        text = pathlib.Path(f"/proc/{pid}/cgroup").read_text()
    except OSError:
        return None
    jobs = set(_SLURM_CGROUP_JOB.findall(text))
    if len(jobs) > 1:
        return _AMBIGUOUS
    return jobs.pop() if jobs else None


def proc_slurm_job_id(pid):
    """The Slurm job id `pid` belongs to, from its environment or cgroup, or None.

    Both readable sources must agree; a process with no job id, an invalid id,
    an ambiguous cgroup, or conflicting environment and cgroup ids cannot be
    shown to belong to a job.
    """
    env_raw = _proc_environ_value(pid, "SLURM_JOB_ID")
    env_job = _valid_job_id(env_raw) if env_raw is not None else None
    if env_raw is not None and env_job is None:
        return None
    cgroup_job = _proc_cgroup_job_id(pid)
    if cgroup_job is _AMBIGUOUS:
        return None
    cgroup_job = _valid_job_id(cgroup_job) if cgroup_job is not None else None
    ids = {value for value in (env_job, cgroup_job) if value}
    return ids.pop() if len(ids) == 1 else None


def own_slurm_job_id():
    """The recorder's own Slurm job id, from `SLURM_JOB_ID` or its cgroup."""
    env_job = _valid_job_id(os.environ.get("SLURM_JOB_ID"))
    if env_job:
        return env_job
    return _valid_job_id(proc_slurm_job_id(os.getpid()))


def ancestor_pids(pid=None):
    """This process and its ancestors, nearest first."""
    out = []
    pid = os.getpid() if pid is None else pid
    seen = set()
    while pid and pid > 1 and pid not in seen:
        seen.add(pid)
        out.append(pid)
        try:
            pid = int(_proc_field(pid, "PPid:"))
        except (TypeError, ValueError):
            break
    return out


def ancestor_processes(pid=None, seconds=OBSERVER_SAMPLE_SECONDS, sleep=time.sleep):
    """This process and its ancestors, with the affinity and the share of a core each one is using.

    The affinity lives in the process: pinning the recorder does nothing for the agent that
    launched it, and the agent keeps working while the campaign times a cell. This is the chain the
    check has to look at, not only `os.getpid()`. The activity is sampled over `seconds`, so a
    long-lived process that is idle during the measurement is not refused for its age.
    """
    pids = ancestor_pids(pid)
    before = {p: proc_cpu_seconds(p) for p in pids}
    if seconds:
        sleep(seconds)
    out = []
    for p in pids:
        after = proc_cpu_seconds(p)
        rate = None
        if before[p] is not None and after is not None and seconds:
            rate = max(0.0, after - before[p]) / seconds
        comm = _proc_field(p, "Name:") or "?"
        out.append({"pid": p, "comm": comm, "affinity": proc_affinity(p), "cpu_fraction": rate,
                    "slurm_job_id": proc_slurm_job_id(p) if comm == "slurmstepd" else None})
    return out


def unobserved_rows(profile, cpu_sets):
    """Thread rows whose profile declares no observer CPU at all (`observer: ""`) and whose measured
    CPUs cover every online CPU.

    That is the only case where the observer-off-the-domain rule cannot be met by any pin: the
    machine has no CPU left (an SMT-off node measured whole). It is declared by the profile, never
    inferred, so an ordinary profile keeps the refusal.
    """
    declared = {str(r["threads"]) for r in (profile or {}).get("thread_rows", [])
                if r.get("observer", None) == ""}
    online = online_cpus()
    return sorted(t for t, spec in cpu_sets.items()
                  if t in declared and online <= set(parse_cpu_list(spec)))


def require_observer_off_measured_cpus(cpu_sets, unobserved=()):
    """Refuse to record from a process that may run inside a measured L3 domain.

    `unobserved` lists thread rows the profile declares with no observer CPU, measured on every
    online CPU. For those rows no pin can exist, so the refusal becomes a recorded warning
    ("observer unavailable"): the recorder and the driver share the measured cores.
    `observer_affinity` writes that as `threads.observer.caveat`, and `report_run` prints it on the
    page together with a qualified guards line (the idle gate still runs, but on cores the recorder
    shares), so the page cannot be read as a properly split run.

    Keeping unrelated work off the measured cores is an operator precondition, not something the
    idle guard can repair after the fact: this process is the observer, its children inherit its
    affinity, and a core in the same last-level cache contends for the cache the measured cores are
    using - which is exactly what the idle guard watches for. So the test is the domain, not only
    the measured cores: a 1-thread cell on CPU 4 does not make CPU 7 a safe place for the observer.
    Fail before the build rather than record a number nobody can trust. The suggested pin is derived
    from this machine's topology, not from a hardcoded CPU list.
    """
    domains = set()
    for spec in cpu_sets.values():
        for cpu in parse_cpu_list(spec):
            domains |= l3_domain(cpu)
    free_cpus = observer_cpus(cpu_sets)
    mine = set(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else set()
    shared = sorted(mine & domains)
    if unobserved and not free_cpus:
        print(f"warning: observer unavailable for the {', '.join(unobserved)}T row(s): the profile "
              f"declares no observer CPU and every online CPU is measured, so the recorder and the "
              f"driver share the measured cores; the residual contention is recorded in the "
              f"manifest's observer block and printed on the page, not removed", file=sys.stderr)
        return
    if shared:
        free = ", ".join(f"{low}" if high == low else f"{low}-{high}"
                         for low, high in ranges(sorted(free_cpus)))
        sys.exit(f"ERROR: this recording process may run on CPUs {shared}, inside the measured L3 "
                 f"domain(s) {sorted(domains)}; pin the observing side off them, for example "
                 f"`taskset -c {free or '?'} python3 <recorder> ...`")
    if not free_cpus:
        print("warning: no CPU lies outside the measured L3 domains on this host, so the observing "
              "side shares them with the measurement; the residual contention is recorded here and "
              "in the run's provenance, not removed", file=sys.stderr)


def require_quiet_ancestors(cpu_sets, *, sampler=None, clock=time.monotonic, sleep=time.sleep):
    """Check ancestors at 5 s intervals through 60 s; sample indices are one-based."""
    if sampler is None:
        sampler = ancestor_processes
    domains = set().union(*(l3_domain(cpu) for spec in cpu_sets.values()
                            for cpu in parse_cpu_list(spec)))
    free_cpus = observer_cpus(cpu_sets)
    record = {"sample_count": 0, "last_busy_sample": None}
    started = clock()
    own_job = None
    own_job_read = False
    for offset in range(0, OBSERVER_RETRY_LIMIT_SECONDS + 1, OBSERVER_RETRY_SECONDS):
        delay = started + offset - clock()
        if delay > 0:
            sleep(delay)
        ancestors = sampler()
        # Only the nearest slurmstepd ancestor can be the recorder's own step
        # daemon. Exclude it and the entries nearer than it (its descendants on
        # the launch chain) only when its job id is provably ours; a foreign or
        # unidentifiable slurmstepd, and everything above it, stays eligible.
        for index, entry in enumerate(ancestors):
            if entry["comm"] != "slurmstepd":
                continue
            if not own_job_read:
                own_job = own_slurm_job_id()
                own_job_read = True
            if _same_job(entry.get("slurm_job_id"), own_job):
                ancestors = ancestors[index + 1:]
            break
        workers = [entry for entry in ancestors
                   if entry["affinity"] and entry["affinity"] & domains
                   and (entry["cpu_fraction"] or 0.0) >= OBSERVER_BUSY_FRACTION]
        record["sample_count"] += 1
        if not workers:
            return record
        record["last_busy_sample"] = record["sample_count"]
        # A late sample must not skip the final scheduled attempt.
        if offset < OBSERVER_RETRY_LIMIT_SECONDS:
            continue
        free = format_cpu_list(free_cpus)
        lines = [f"ERROR: the observing side still overlaps the measured L3 domain(s) "
                 f"{sorted(domains)}; these processes were using CPU during a "
                 f"{OBSERVER_SAMPLE_SECONDS:g} s sample and may run the recorder during the "
                 f"measurement:"]
        for entry in workers:
            lines.append(f"  pid {entry['pid']} ({entry['comm']}) affinity "
                         f"{format_cpu_list(entry['affinity'])}, "
                         f"{100 * entry['cpu_fraction']:.1f}% of a core")
        lines.append(f"Move them off it, then start the recorder unchanged: "
                     f"`taskset -pc {free} <pid>` for each; the recorder and its children inherit "
                     f"the corrected affinity when they are started after the move")
        sys.exit("\n".join(lines))


def ranges(cpus):
    out = []
    for cpu in cpus:
        if out and cpu == out[-1][1] + 1:
            out[-1][1] = cpu
        else:
            out.append([cpu, cpu])
    return out


def boost_state():
    """This host's `host.power` block (`hostinfo.power_state`), which `require_boost_disabled` judges."""
    return hostinfo.power_state()


def power_gate(root):
    """Judge whether a diagnostic-mode host's power state permits a measurement row.

    Returns `(refusals, diagnostic_reasons)`. A readable governor other than `performance` or a
    readable boost switch that is on is refused: the operator can change it, so no row is
    recorded. Missing evidence (no cpufreq governor, or no boost switch proving boost off) is
    something the host cannot change, so the row is recorded with `diagnostic_only: true` instead.
    """
    state = hostinfo.power_state(str(root))
    governor = state.get("governor")
    decision = hostinfo.boost_decision(state)
    refusals, diagnostic = [], []
    if governor is not None and governor != "performance":
        refusals.append(f"governor is {governor!r}, not 'performance'")
    if decision["disabled"] is False:
        refusals.append("CPU boost/turbo is on (" + ", ".join(decision["on"]) + ")")
    if governor is None:
        diagnostic.append("no cpufreq governor was readable")
    if decision["disabled"] is None:
        diagnostic.append("boost-off is not verified (no cpufreq/boost or intel_pstate/no_turbo)")
    return refusals, diagnostic


def require_boost_disabled(state=None):
    """Refuse to measure while a boost switch is on: frequency is part of the measurement.

    A boost that is on for one process start and throttled for the next moves the level between
    starts. On this campaign's host the process-median range of `cholesky` 512^2 f64 8T collapsed
    from 40-73% to 1.5-5% once boost was disabled, so a run with boost on is not comparable with a
    run without it. `FBENCH_ALLOW_BOOST=1` records the deviation instead of refusing, for hosts
    where the switch cannot be changed.

    The rule is `hostinfo.boost_decision`: every online CPU's own `cpufreq/boost` decides when the
    host exposes one for each of them, else the whole-host `cpufreq/boost`.
    """
    state = boost_state() if state is None else state
    on = hostinfo.boost_decision(state)["on"]
    if not on:
        return
    if os.environ.get("FBENCH_ALLOW_BOOST") != "1":
        sys.exit("ERROR: CPU boost/turbo is enabled (" + ", ".join(on) + "); disable it before "
                 "measuring, for example `echo 0 | sudo tee /sys/devices/system/cpu/cpufreq/boost`, "
                 "or set FBENCH_ALLOW_BOOST=1 to record the deviation explicitly")
    print(f"warning: FBENCH_ALLOW_BOOST=1 - boost is on ({', '.join(on)}); the frequency level is "
          f"not fixed, and these numbers are not comparable with boost-off runs", file=sys.stderr)


def toolkit_identity(root):
    """V2 needs this package's own Git checkout, not an enclosing campaign repo."""
    root = pathlib.Path(root).resolve()
    try:
        own_root = pathlib.Path(git(root, 'rev-parse', '--show-toplevel')).resolve()
    except subprocess.CalledProcessError:
        own_root = None
    if own_root != root:
        sys.exit('ERROR: v2 recording requires an editable toolkit install from its own '
                 'Git checkout; an installed distribution has no usable source identity')
    return {'commit': git(root, 'rev-parse', 'HEAD'),
            'dirty': bool(git(root, 'status', '--porcelain', '--untracked-files=normal')),
            'measured_path': str(root)}


def recorder_output_paths(d):
    """The campaign-relative paths this campaign's recorder and publisher write, from its descriptor.

    A recording writes its run directory under `data_dir`, and publishing it writes the page and the
    index under `result_dir` (and `index_path`, should a descriptor place the index elsewhere).
    These are outputs of the previous recording, not harness source: a recipe that records several
    arms in a row would otherwise refuse its own second arm.
    """
    paths = []
    for p in (d.data_dir, d.result_dir, d.index_path):
        try:
            rel = pathlib.Path(p).resolve().relative_to(d.root.resolve()).as_posix()
        except ValueError:
            continue  # outside the campaign repo: git does not see it
        if rel not in ('', '.') and rel not in paths:
            paths.append(rel)
    # A path inside another excluded path adds nothing.
    return [x for x in paths if not any(x != y and x.startswith(y + '/') for y in paths)]


def sibling_output_paths(d):
    """Outputs declared by the other campaign descriptors of this harness repo, as relative paths.

    A repo holding several campaigns keeps their descriptors side by side (`campaign*.yaml` beside
    this one). Recording one writes its pages and runs; the next campaign must not read those as
    harness source. A sibling path that is, contains or lies inside one of this campaign's own
    source locations (descriptor, suites, profiles, pin files) is never excluded.
    """
    own = recorder_output_paths(d)
    source = [d.path, d.suites_dir, d.profiles_file] + [d.pin_file(i) for i in d.identities]
    source = [pathlib.Path(p).resolve() for p in source]
    out = []
    for path in sorted(d.path.resolve().parent.glob('campaign*.yaml')):
        if path.resolve() == d.path.resolve():
            continue
        try:
            sib = descriptor.Descriptor(d.root, yaml.safe_load(path.read_text()), path)
            rel = recorder_output_paths(sib)
        except (OSError, yaml.YAMLError, KeyError, TypeError, AttributeError):
            continue  # not a loadable campaign descriptor: nothing it declares can be excluded
        for x in rel:
            full = (d.root / x).resolve()
            if x in own or x in out or any(full == s or s in full.parents or full in s.parents
                                          for s in source):
                continue
            out.append(x)
    return sorted(out)


def harness_source_state(d):
    """`dirty`: tracked harness source differs from HEAD, ignoring recorder outputs.

    Everything else (code, Cargo.lock, suites, pins, scripts) still counts. `outputs_dirty` says
    whether this campaign's own output locations were modified or new, `excluded_outputs` names
    them, and `excluded_sibling_outputs` names the other campaigns' outputs left out too, so a
    manifest says why a run is clean source.
    """
    excluded = recorder_output_paths(d)
    siblings = sibling_output_paths(d)
    specs = [f':(exclude){x}' for x in excluded + siblings]
    dirty = bool(git(d.root, 'status', '--porcelain', '--untracked-files=no', '--', '.', *specs))
    outputs_dirty = bool(excluded) and bool(git(d.root, 'status', '--porcelain', '--untracked-files=normal',
                                                '--', *excluded))
    return {'dirty': dirty, 'outputs_dirty': outputs_dirty, 'excluded_outputs': excluded,
            'excluded_sibling_outputs': siblings}


def source_changed(source, commit, d):
    """True when `source` is no longer at `commit` or has tracked edits.

    The harness checkout is judged by `harness_source_state` (its own recorded outputs are not
    source); the toolkit checkout and the measured library are judged over the whole tree.
    """
    if git(source, 'rev-parse', 'HEAD') != commit:
        return True
    if pathlib.Path(source).resolve() == pathlib.Path(d.root).resolve():
        return harness_source_state(d)['dirty']
    return bool(git(source, 'status', '--porcelain', '--untracked-files=no'))


def build_features(suite, arm, d):
    """The cargo feature list the build is invoked with.

    A suite's `features` is the campaign's own declaration of the features the harness is built
    with, so it is exported verbatim. A descriptor's `measured.features` names one feature per
    vendor arm; the selected arm's entry is appended, because a vendor-selected build needs it.
    When neither is declared the list is empty, which the recorder exports as an empty
    `BENCH_FEATURES`.
    """
    features = list(suite.get("features", []))
    per_arm = (d.measured.get("features") or {}).get(arm) if arm else None
    if per_arm and per_arm not in features:
        features.append(per_arm)
    return features


def build(checkout, vendor, upstream=None, features=()):
    d = descriptor.current()
    env_file = d.root / "target" / f"pin-{vendor or 'none'}.env"
    env_file.parent.mkdir(parents=True, exist_ok=True)
    template = (d.measured.get("build_argv")
                or ["{build_script}", "{checkout}", "{out}", "{binary}"])
    tokens = {
        "build_script": str(d.root / d.measured["build_script"]),
        "checkout": str(checkout),
        "upstream": str(upstream) if upstream else "",
        "out": str(env_file),
        "binary": d.measured["binary"],
        "vendor": vendor or "",
    }
    sh([token.format(**tokens) for token in template],
       env=dict(os.environ, BENCH_VENDOR=vendor or "", BENCH_FEATURES=",".join(features)))
    pin = {}
    for line in env_file.read_text().splitlines():
        if "=" not in line:
            continue
        # The builder writes shell assignments with `printf %q`, so they are read back as shell
        # words: `.strip("\'\"")` leaves the backslash `%q` puts before a space.
        (assignment,) = shlex.split(line)
        k, _, v = assignment.partition("=")
        pin[k] = v
    return pin


def require_quiet_observing_side(cpu_sets):
    """Refuse to record while a task that used CPU may run on a measured core.

    The recorder and ancestor checks above are not enough: the things that actually spoiled windows
    here were a daemon the recorder never spawned and a leftover of the operator's own, neither an
    ancestor and neither visible in a
    container's PID namespace. So the question is asked of the whole machine, by mask rather than
    by ancestry: a task that consumed CPU while its affinity reaches a measured domain may have
    run there, and "may have" is not evidence.

    Refusing with the culprit named is cheaper than discovering it in the guard log after a build
    and a verify pass, which is how this was found every time. The remedy is printed with the
    finding because it is one command.
    """
    observer = observer_cpus(cpu_sets)
    if not observer:
        # One L3 domain on the whole machine: there is no side to put the observer on, which
        # `require_observer_off_measured_cpus` has already recorded as a warning. Auditing against
        # an empty set would call every process on the machine an offender.
        return
    bad, foreign, uninspected = observer_audit.offenders(observer)
    if uninspected:
        print(f"warning: {uninspected} task(s) could not be inspected at all, so whether they used "
              f"a measured core is not recorded", file=sys.stderr)
    if foreign:
        print(f"warning: {len(foreign)} process(es) of another user were busy while a thread was "
              f"allowed outside the observing side and cannot be confined from here; the idle gate "
              f"is what decides whether the window they touched was clean", file=sys.stderr)
    if not bad:
        return
    free = format_cpu_list(observer).replace(" ", "")
    lines = [f"ERROR: {len(bad)} process(es) used CPU while a thread was allowed to run outside "
             f"the observing side ({free}), so they may have run on a measured core and this "
             f"recording cannot show that it did not:"]
    lines.append(f"  {'pid':>7s} {'tasks':>5s} {'core%':>6s}  command              allowed")
    for entry in sorted(bad, key=lambda e: -e["cores"])[:12]:
        lines.append(f"  {entry['pid']:7d} {entry['tasks']:5d} {100 * entry['cores']:5.1f}%  "
                     f"{entry['comm'][:20]:20s} {entry['allowed']}")
    lines.append("Confine them and try again, which is also what to do before any run: "
                 f"`python3 -m campaign_toolkit.observer_audit --observer {free} --confine`")
    sys.exit("\n".join(lines))


def require_numa_recorded(profile):
    """Refuse to record where the profile says the NUMA layout must be recorded and it cannot be.

    A Zen 2 host's NPS setting changes the numbers and is not known in advance, so a run whose
    manifest could not state it is not comparable with anything.
    """
    if profile.get("record_numa") and hostinfo.numa_layout() is None:
        sys.exit(f"ERROR: profile {profile['name']!r} requires the NUMA layout to be recorded "
                 f"(record_numa), but this host exposes none under /sys/devices/system/node; "
                 f"refusing to record a run that cannot state it")


def host_info(profile_name, profiles):
    profile = next(p for p in profiles if p["name"] == profile_name)
    try:
        lscpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
    except OSError:  # no lscpu off Linux; the counts below fall back to what the OS reports
        lscpu = ""
    logical = next((int(line.split(":")[1].strip()) for line in lscpu.splitlines()
                    if line.startswith("CPU(s):")), 0)
    l3 = next((line.split(":", 1)[1].strip() for line in lscpu.splitlines()
               if line.startswith("L3 cache:")), None)
    power = hostinfo.power_state()
    return {
        "power": power or None,
        "numa": hostinfo.numa_layout(),
        # A page recorded on a development host is provisional; the same suite on a dedicated
        # measurement host produces the published dataset. The profile states which it is.
        "role": profile.get("role", "development"),
        "hostname": platform.node(),
        "cpu": profile["cpu"],
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "logical_cpus": logical or os.cpu_count() or profile["logical_cpus"],
        "l3": l3 or profile.get("l3"),
        "l3_domains": profile.get("l3"),
        "notes": profile.get("description"),
    }


def vendor_identity(binary, env, threads=None):
    """`<binary> info` -> the vendor's or external collector's own account of what was loaded.

    Read from the command that will be measured, executed directly the way the
    recorder executes it, so a loader, link or runtime problem shows up here rather
    than halfway through a timing pass.
    """
    prefix = [str(c) for c in binary] if isinstance(binary, (list, tuple)) else [str(binary)]
    command = prefix + ['info']
    if threads is not None:
        # A v2 run asks `info` about the budget it is about to use, because a harness may report its
        # vendor identity at that budget. Harnesses whose `info` takes no arguments (the older
        # campaigns' CLIs) are still usable: the plain form is tried next, and the failure of the
        # first is not reported as a build problem.
        out = subprocess.run(command + ['--threads', str(threads)], capture_output=True, text=True, env=env)
        if out.returncode != 0:
            out = subprocess.run(command, capture_output=True, text=True, env=env)
    else:
        out = subprocess.run(command, capture_output=True, text=True, env=env)
    if out.returncode != 0:
        sys.exit(f"ERROR: {' '.join(prefix)} info failed: {out.stderr.strip()}")
    fields = {}
    for line in out.stdout.splitlines():
        if "=" in line:
            k, _, v = line.partition("=")
            fields[k.strip()] = v.strip()
    return fields


def resolve_collector_command(cfg, root):
    """Resolve an `external_collectors` entry's `command` list against `root`.

    `{python}` expands to this recorder's interpreter so a virtualenv stays pinned. Any token
    naming an existing relative path under `root` is resolved to its absolute path, while
    interpreter names (such as `python3` or `julia`) and flags are kept as written.
    """
    root = pathlib.Path(root).resolve()
    resolved = []
    for token in cfg["command"]:
        expanded = sys.executable if token == "{python}" else token
        p = pathlib.Path(expanded)
        if not p.is_absolute() and (root / p).exists():
            resolved.append(str((root / p).resolve()))
        else:
            resolved.append(expanded)
    return resolved


def collector_hash_target(cfg, resolved_cmd, root):
    """The file whose SHA-256 identifies an external collector under timing v2."""
    root = pathlib.Path(root).resolve()
    if cfg.get("hash_file"):
        p = pathlib.Path(cfg["hash_file"])
        target = p if p.is_absolute() else (root / p).resolve()
        if not target.is_file():
            sys.exit(f"ERROR: external collector hash_file {target} does not exist")
        return target
    # Prefer the script/artifact argument (tokens after the interpreter) so `["python3",
    # "scripts/benchmark_torch.py"]` hashes the runner script rather than the interpreter binary.
    for token in list(resolved_cmd[1:]) + [resolved_cmd[0]]:
        p = pathlib.Path(token)
        if p.is_file():
            return p.resolve()
        found = shutil.which(token)
        if found and pathlib.Path(found).is_file():
            return pathlib.Path(found).resolve()
    sys.exit(f"ERROR: external collector command {resolved_cmd!r} names no hashable file; set hash_file")


def collector_env_for_threads(base_env, cfg, threads):
    """Apply an external collector's per-arm `env` template for `threads` on top of `base_env`."""
    out = dict(base_env)
    if not cfg:
        return out
    for key, value in (cfg.get("env") or {}).items():
        out[key] = str(value).replace("{threads}", str(threads))
    return out


def collector_pin(checkout, d, upstream=None):
    """Read library (and optional upstream) git identities without invoking `build_script`."""
    pin_env = d.measured["pin_env"]
    checkout = pathlib.Path(checkout).resolve()
    rev = git(checkout, "rev-parse", "HEAD")
    dirty = bool(git(checkout, "status", "--porcelain", "--untracked-files=no"))
    pin = {
        pin_env["rev"]: rev,
        pin_env["dirty"]: "true" if dirty else "false",
        pin_env["dir"]: str(checkout),
        pin_env.get("features", "BUILD_FEATURES"): "",
    }
    if d.has_upstream and upstream is not None:
        up_env = d.upstream["pin_env"]
        up_dir = pathlib.Path(upstream).resolve()
        pin[up_env["rev"]] = git(up_dir, "rev-parse", "HEAD")
        pin[up_env["dirty"]] = "true" if git(up_dir, "status", "--porcelain", "--untracked-files=no") else "false"
        pin[up_env["dir"]] = str(up_dir)
    return pin


def lock_providers(lock_path):
    """The measured provider's package dependencies, from the checkout's own `Cargo.lock`.

    Which dependency revisions were linked is provenance: their patches can move
    numerical behaviour, so a page that names the measured commit but not the
    provider it was built against cannot be compared with one built against a
    different provider. A registry dependency records its name and version; a git
    dependency records its revision in `commit`. Each entry keeps the package's own
    name, never the engine's provider name, so it cannot collide with a provider.
    """
    try:
        import tomllib
    except ModuleNotFoundError:  # py3.10 has no tomllib; the lock is provenance, not a gate
        return []

    d = descriptor.current()
    packages_of_interest = d.provider_packages
    lock = pathlib.Path(lock_path)
    if not lock.exists():
        return []
    packages = tomllib.loads(lock.read_text()).get("package", [])
    out = []
    for pkg in packages:
        if pkg.get("name") not in packages_of_interest:
            continue
        source = pkg.get("source") or ""
        commit = source.rsplit("#", 1)[-1] if source.startswith("git+") and "#" in source else None
        note = "linked dependency of the measured provider"
        if source:
            note += f"; source {source}"
        out.append({"name": pkg["name"], "version": pkg.get("version"),
                    "commit": commit, "path": None, "note": note})
    return out


def load_external_providers(path):
    """The campaign collector's external-provider identities, as a JSON list.

    A provider that is not the measured library is a separately built baseline, so its revision
    cannot come from the measured checkout. The campaign's own collector writes the identity
    here; the recorder merges it into the manifest instead of misattributing it to the measured
    revision.
    """
    try:
        data = json.loads(pathlib.Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        sys.exit(f"ERROR: --external-provider-json {path}: {exc}")
    if not isinstance(data, list):
        sys.exit(f"ERROR: --external-provider-json {path} does not hold a JSON list of providers")
    return data


def require_external_identities(engines, external):
    """Refuse a run whose external arm has no stated revision.

    An engine whose provider is neither the measured library nor a vendor library comes from a
    separately built baseline. Nothing is published from an arm whose revision cannot be stated,
    so a matching entry with a non-empty commit has to have been collected; an entry whose commit
    is empty states nothing and is the same refusal.
    """
    d = descriptor.current()
    wanted = list(dict.fromkeys(provider_of(e) for e in engines))
    supplied = {entry.get("name"): entry for entry in external if isinstance(entry, dict)}
    missing = [p for p in wanted
               if p not in d.vendor_providers and p not in d.measured_providers
               and not (supplied.get(p) or {}).get("commit")]
    if missing:
        names = ", ".join(repr(p) for p in missing)
        sys.exit(f"ERROR: the suite measures the external provider(s) {names}, which are neither "
                 f"the measured library nor a vendor library; supply --external-provider-json with "
                 f"one entry per provider carrying a non-empty commit. Nothing is published from an "
                 f"arm whose revision cannot be stated.")


def providers_for(engines, vendor, deps=(), external=()):
    """The providers and vendor library this run was measured against.

    One entry per measured provider the run's engines name, then the measured provider's linked
    dependencies, then any external baseline the campaign collected, then the vendor. A campaign
    that records a baseline has two measured providers, and a manifest that named only one of them
    would lose that library's identity. An external provider is written from the campaign's own
    collector, never as "the provider in the measured revision": its revision is not the measured
    checkout's. The vendor entry is written from the identity the harness read out of the linked
    library, never from the arm that was requested: the point of reading it back is that the
    manifest records what was linked rather than what was asked for.
    """
    d = descriptor.current()
    out = []
    names = {provider_of(e) for e in engines}
    where = "library and upstream" if d.has_upstream else "library"
    for measured_name in d.measured_providers:
        if measured_name not in names:
            continue
        out.append({"name": measured_name, "version": None, "commit": None, "path": None,
                    "note": f"the provider in the measured revision; see {where} above"})
    if set(d.measured_providers) & names:
        out.extend(deps)
    for entry in external:
        if (isinstance(entry, dict) and entry.get("name") in d.external_providers
                and entry["name"] in names):
            out.append(dict(entry))
    for provider in vendor_engines(engines):
        if vendor.get("vendor.name") != provider:
            continue
        note = f"linked {vendor.get('vendor.linkage', '?')}"
        if vendor.get("vendor.corename"):
            note += f", kernel dispatched to {vendor['vendor.corename']}"
        elif provider == "mkl":
            note += ", kernel not reported by the vendor"
        if vendor.get("vendor.config"):
            note += f", config {vendor['vendor.config']}"
        out.append({"name": provider, "version": vendor.get("vendor.version") or None,
                    "commit": None, "path": None, "note": note})
    return out


def vendor_block(vendor, build_env):
    """The structured vendor identity, or None when no vendor arm was declared."""
    if not vendor.get("vendor.name") or vendor["vendor.name"] == "none":
        return None
    return {
        "name": vendor["vendor.name"],
        "linkage": vendor.get("vendor.linkage") or "none",
        "version": vendor.get("vendor.version") or None,
        "config": vendor.get("vendor.config") or None,
        "corename": vendor.get("vendor.corename") or None,
        "parallel": vendor.get("vendor.parallel") or None,
        "procs": int(vendor["vendor.procs"]) if vendor.get("vendor.procs") else None,
        "build_env": build_env or None,
    }


def skipped_of(csv_paths):
    """`family/shape` pairs the harness reported as not applicable, per population.

    Recorded rather than inferred: a family the provider rejects is coverage the
    run did not have, and a page that claimed the whole grid would be wrong.
    """
    seen = {}
    for path in csv_paths:
        with open(path) as handle:
            for row in csv.DictReader(handle):
                if row.get("status") != "skipped":
                    continue
                key = row["regime"]
                shape = row["n"] if row["m"] == row["n"] else f"{row['m']}x{row['n']}"
                seen.setdefault(key, set()).add(f"{row['family']}/{shape}")
    return seen


def verify_population_shapes(population, narrow_n):
    """Shapes one population's verify runs on after optional `verify.n` narrowing.

    A population the narrowed grid does not name keeps its own shapes: a canary with one shape
    is not what the narrowing is for, and an empty list would ask the harness for no shape at
    all (`invalid shape ""`).
    """
    return timing_evidence.narrow_verify_shapes(population["n"], narrow_n)


def declared_verify_cells(population, shapes, dtypes, engines, threads, order=None):
    """The canonical `timing_evidence.BASE` grid one verify invocation covers.

    Delegates directly to `timing_evidence.expected_cells` so square, non-square (`MxN`),
    3-axis (`MxKxN`), `gemm` (`k=m`), `regime`, `order` and `threads` expansion share one
    source of truth with v2 evidence validation.
    """
    run_spec = {
        "populations": [{**population, "n": list(shapes)}],
        "dtypes": list(dtypes),
        "engines": list(engines),
    }
    if order:
        run_spec["order"] = list(order)
    counts = [threads] if isinstance(threads, (int, str)) else list(threads)
    return timing_evidence.expected_cells({
        "run_spec": run_spec,
        "threads": {"counts": counts},
    })


def declares_reference_csv(*arg_lists, recorded_env=None):
    """Whether a verify invocation asks for a reference comparison.

    `--reference-csv PATH` and `--reference-csv=PATH` are the same request, whether passed in
    `verify_args` or `harness_args`, and a non-empty `REFERENCE_CSV` / `*_REFERENCE_CSV` variable
    (or `--reference-csv` token) in `recorded_env` declares one as well.
    """
    if any(argument == "--reference-csv" or argument.startswith("--reference-csv=")
           for arguments in arg_lists for argument in arguments):
        return True
    for name, value in (recorded_env or {}).items():
        if not isinstance(value, str) or not value.strip():
            continue
        if name == "REFERENCE_CSV" or name.endswith("_REFERENCE_CSV"):
            return True
        if any(tok == "--reference-csv" or tok.startswith("--reference-csv=")
               for tok in value.split()):
            return True
    return False


def verify_gate_problem(stdout, verify_args, harness_args, csv_path, expected, *,
                        recorded_env=None, collector_skips=None, harness_env=None):
    """Why a verify did not leave a clean grid, or None when it did.

    An arm that compared against a reference file says so on its verdict line, and that is the
    only evidence it may pass on: one that printed no verdict did not run the comparison, whatever
    its census looks like. An arm with no reference comparison has no verdict to print, and its
    census is the evidence instead (#28).
    """
    if "all comparisons within tolerance" in stdout:
        return None
    if declares_reference_csv(verify_args, harness_args, recorded_env=recorded_env):
        return "it declared a reference comparison, which reported no verdict"
    return verify_grid_problem(
        csv_path, expected,
        collector_skips=collector_skips, harness_env=harness_env)


def verify_grid_problem(csv_path, expected, *, collector_skips=None, harness_env=None):
    """Why a verify census is not the canonical declared grid, or None when it is.

    An arm with no reference comparison has no tolerance verdict to print, so the v2 census is its
    correctness evidence, checked against the same canonical `timing_evidence.BASE` grid
    (`timing_evidence.expected_cells`) and skip/omission rules (`collector.skipped_families`,
    `*_CELL_OMIT`) that `timing_evidence.validate` enforces before publication.

    Every `(base, note)` row must appear at most once, every expected 10-tuple base cell must be
    present with no undeclared cells, every row must have `status` in `('ok', 'skipped')` (with
    declared skips carrying their declared reason in `note` and undeclared skips refused), and any
    diagnostic column (`sum`, `sum_sq`, `max_abs`, `weighted`) present on an `ok` row must carry a
    finite number.
    """
    if csv_path is None:
        return "the arm wrote no verify census to check"
    try:
        omissions = timing_evidence.declared_omissions({"harness_env": harness_env or {}})
    except ValueError as exc:
        return str(exc)
    skips = dict(collector_skips or {})
    try:
        with open(csv_path, newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames or []
            required = [
                c for c in timing_evidence.BASE
                if c not in ("order", "k")
                or any(cell[timing_evidence.BASE.index(c)] for cell in expected)
            ] + ["status"]
            missing = [c for c in required if c not in fieldnames]
            if missing:
                return f"{csv_path.name} has no {', '.join(missing)} column"
            seen = set()
            for row in reader:
                key = tuple(row.get(c) or "" for c in timing_evidence.BASE) + (row.get("note") or "",)
                base, note = key[:-1], key[-1]
                if key in seen:
                    return f"cell {key} is reported twice"
                status = row.get("status")
                if status not in ("ok", "skipped"):
                    return f"cell {key} has disallowed status {status!r}"
                family = base[1]
                if family in skips:
                    reason = skips[family]
                    if status != "skipped" or reason not in note:
                        return (f"collector-skipped family {family!r} cell {base} must be "
                                f"skipped with declared reason {reason!r} in its note")
                elif status == "skipped":
                    omit_reason = timing_evidence.omitted_reason(base, omissions)
                    if omit_reason is None:
                        return f"cell {base} is skipped without a declared skip or omission"
                    if omit_reason not in note:
                        return (f"declared omission cell {base} does not carry the declared "
                                f"reason {omit_reason!r} in its note {note!r}")
                else:
                    for col in diagnostics.DIAGNOSTICS:
                        raw = row.get(col)
                        if raw is not None and str(raw).strip() != "":
                            val = diagnostics.number(row, col)
                            if val is None or not math.isfinite(val):
                                return f"cell {key} has non-finite diagnostic {col}={raw!r}"
                seen.add(key)
    except OSError as exc:
        return f"{csv_path.name} cannot be read ({exc})"
    bases = {key[:-1] for key in seen}
    absent = expected - bases
    if absent:
        return f"{len(absent)} declared cell(s) are absent, e.g. {sorted(absent)[0]}"
    undeclared = bases - expected
    if undeclared:
        return f"{len(undeclared)} cell(s) are not declared, e.g. {sorted(undeclared)[0]}"
    return None


def failed_cell(stem, regime, threads, repeat, result, run_dir):
    """The record of a timing cell whose command failed (#163): status, how it ended, where it is archived.

    `pinned.sh` archives both streams, the status and the guard snapshot in a `.failed.` directory
    beside the cell's CSV and names it on a `cell failed:` line; a protocol script that predates that
    leaves nothing, so the recorder archives the captured streams itself. Either way the cell has
    exactly one archive and one entry. A status above 128 is death by signal (status - 128 by the
    shell's convention); 137 is SIGKILL, what the kernel's OOM killer sends, which is a different
    problem for a different reader than a plain exit 1.
    """
    status = result.returncode
    if status < 0:
        # Python reports a child killed by signal N as -N (a protocol script that exec's the command);
        # the record uses the shell's 128+N so that every cell is told apart the same way.
        status = 128 - status
    marker = re.findall(r"cell failed: status=(\d+) .*?archive=(.+)$", result.stderr or "", re.M)
    archive = None
    if marker:
        # 76 is the protocol script's own "a cell failed"; the child's status is on the marker line.
        status = int(marker[-1][0])
        named = pathlib.Path(marker[-1][1].strip())
        named = named if named.is_absolute() else run_dir / named
        archive = named if named.is_dir() else None   # a marker naming nothing on disk is no archive
    if archive is None:
        archive = run_dir / f"{stem}.failed"
        archive.mkdir(exist_ok=True)
        (archive / "command.stdout").write_text(result.stdout or "")
        (archive / "command.stderr").write_text(result.stderr or "")
    if not archive.is_absolute():
        archive = run_dir / archive
    try:
        archive = archive.relative_to(run_dir)
    except ValueError:
        # An archive outside the run directory is not part of the run's evidence: bring it in.
        inside = run_dir / f"{stem}.failed"
        shutil.copytree(archive, inside, dirs_exist_ok=True)
        archive = pathlib.Path(inside.name)
    partial = run_dir / f"{stem}.csv"
    if partial.exists():
        # What a failed cell wrote is evidence of the failure, not a result: keep it with the archive.
        partial.replace(run_dir / archive / "partial.csv") if (run_dir / archive).is_dir() else partial.unlink()
    record = {"cell": stem, "regime": regime, "threads": threads, "repeat": repeat,
              "status": status, "kind": "signal" if status > 128 else "exit", "archive": str(archive)}
    if status > 128:
        record["signal"] = status - 128
        try:
            record["signal_name"] = signal.Signals(status - 128).name
        except ValueError:
            record["signal_name"] = str(status - 128)
    return record


def protocol_script(checkout, name):
    """The timing protocol's location, from the descriptor.

    A campaign whose harness lives in the measured checkout takes the protocol from
    that checkout; one whose harness lives in the campaign repository owns it here.
    """
    d = descriptor.current()
    where = d.measured.get("protocol", "measured")
    base = (d.root / "benchmarks/scripts") if where == "campaign" else (checkout / "benchmarks/scripts")
    return base / name


def _remote_git(directory, *args):
    return subprocess.run(["git", "-C", str(directory), *args], capture_output=True, text=True)


def commit_on_remote(directory, commit, identity="library"):
    """(ok, why): whether `commit` is reachable from something the remote publishes.

    Local validation resolves a commit in the local checkout, so a commit that exists only there
    (a TEMP control commit, a branch that was reset away, a never-pushed branch) validates here and
    cannot be resolved by CI, which clones from GitHub. This asks the remote itself: after a fresh
    fetch the commit has to be an ancestor of a `refs/remotes/<remote>/*` ref or of a tag the
    remote lists. A checkout without `origin` is refused, except an upstream reference, which may
    be resolved by a release tag on whatever remote it has.
    """
    remotes = _remote_git(directory, "remote").stdout.split()
    if "origin" in remotes:
        remote = "origin"
    elif identity == "upstream" and remotes:
        remote = remotes[0]
    else:
        return False, "the checkout has no 'origin' remote"
    fetch = _remote_git(directory, "fetch", "--quiet", "--prune", "--tags", remote)
    if fetch.returncode != 0:
        return False, (f"`git fetch {remote}` failed, so availability cannot be verified "
                       f"({fetch.stderr.strip() or 'no output'})")
    contains = _remote_git(directory, "for-each-ref", "--contains", commit,
                           f"refs/remotes/{remote}/")
    if contains.returncode == 0 and contains.stdout.strip() and remote == "origin":
        return True, ""
    listed = _remote_git(directory, "ls-remote", "--tags", remote)
    if listed.returncode != 0:
        return False, f"`git ls-remote --tags {remote}` failed ({listed.stderr.strip()})"
    for line in listed.stdout.splitlines():
        ref = line.split("\t")[-1].removesuffix("^{}")
        if not ref.startswith("refs/tags/"):
            continue
        r = _remote_git(directory, "merge-base", "--is-ancestor", commit, ref)
        if r.returncode == 0:
            return True, ""
    return False, f"it is not an ancestor of any branch or tag on '{remote}'"


def require_commits_on_remote(sources, label=None):
    """Refuse, before building or timing, a recorded source commit its remote does not have.

    `sources` is a list of (name, directory, identity). The commit is the checkout's HEAD, which
    is what the manifest will record.
    """
    for name, directory, identity in sources:
        head = _remote_git(directory, "rev-parse", "HEAD")
        if head.returncode != 0:
            sys.exit(f"ERROR: cannot read HEAD of the {name} checkout {directory}: {head.stderr.strip()}")
        commit = head.stdout.strip()
        ok, why = commit_on_remote(directory, commit, identity)
        if not ok:
            sys.exit(f"ERROR: the {name} checkout {directory} is at {commit}, which is not available "
                     f"on its remote: {why}. A run recorded against a local-only commit passes "
                     f"local validation and fails in CI. Push the branch, or tag it as "
                     f"evidence/{label or '<run label>'} and push the tag (or pass "
                     f"--allow-local-commits for a throwaway probe, which can never be published).")


def parse_verify_arm_overrides(items):
    """Parse repeatable `--verify-arm NAME=PATH` CLI overrides into `{name: Path}`."""
    overrides = {}
    for raw in items or []:
        if "=" not in raw:
            sys.exit(f"ERROR: --verify-arm {raw!r} must have the form NAME=PATH")
        name, _, path = raw.partition("=")
        name, path = name.strip(), path.strip()
        if not name or not path:
            sys.exit(f"ERROR: --verify-arm {raw!r} must have a non-empty NAME and PATH")
        if name in overrides:
            sys.exit(f"ERROR: --verify-arm names {name!r} more than once")
        overrides[name] = pathlib.Path(path).resolve()
    return overrides


def resolve_verify_arm_plan(suite, overrides, root):
    """Resolve `suite.verify.arms` + CLI overrides into `(arm_plan, full_tensor_below, key, checked)`
    or None.

    Returns None when `suite.verify.arms` is absent or declares at most one arm and no
    `--verify-arm` override was passed; passing `--verify-arm` against an undeclared name or a
    single-arm declaration is refused via `sys.exit`. For two or more arms, pre-checks that every
    declared/overridden arm source exists, contains `verify-*.csv` files, and is distinct across
    arms before building or running `verify`, then returns `[(arm_name, path_or_None), ...]` with
    this run's own arm (`None`) first so `verification.arms[0]` is the recorded arm. `checked` is
    that pre-check's `{arm_name: [Path, ...]}`, which the comparison passes back so the same
    sources are not globbed or normalized a second time; they are still resolved and `stat`ed for
    the identity check, and a missing file is still refused. The recorder's only call site builds
    `checked` from `provided`, which excludes the recorded arm (`src is None`), so the pre-checked
    entry can never override the freshly recorded `run_dir` paths passed for `verification.arms[0]`.
    """
    verify_cfg = suite.get("verify") or {}
    declared = list(verify_cfg.get("arms") or [])
    declared_names = [a["name"] for a in declared]
    dup = sorted({n for n in declared_names if declared_names.count(n) > 1})
    if dup:
        sys.exit(f"ERROR: suite.verify.arms names {dup} more than once")
    unknown = sorted(set(overrides) - set(declared_names))
    if unknown:
        sys.exit(f"ERROR: --verify-arm names {unknown}, which suite.verify.arms does not declare "
                 f"({declared_names})")
    if len(declared) <= 1:
        if overrides:
            sys.exit(f"ERROR: --verify-arm was passed ({sorted(overrides)}), but suite.verify.arms "
                     f"declares only {len(declared)} arm ({declared_names}); cross-implementation "
                     f"verification requires at least two declared arms")
        return None

    plan = []
    self_arms = []
    for entry in declared:
        name = entry["name"]
        if name in overrides:
            src = overrides[name]
        elif entry.get("verify_dir"):
            p = pathlib.Path(entry["verify_dir"])
            src = p if p.is_absolute() else (pathlib.Path(root) / p).resolve()
        else:
            src = None
            self_arms.append(name)
        plan.append((name, src))
    if len(self_arms) > 1:
        sys.exit(f"ERROR: verify.arms {self_arms} have no verify_dir and no --verify-arm override; "
                 f"only the arm being recorded may omit its path")
    # Put the recorded arm first so `verification.arms[0]` is this run's arm.
    plan.sort(key=lambda item: 0 if item[1] is None else 1)
    # Fail fast before link preflight, build, or verify if any pre-existing arm source is missing,
    # empty, a broken symlink, or points to the same verify CSV as another arm.
    provided = {name: src for name, src in plan if src is not None}
    checked = {}
    if provided:
        try:
            checked = diagnostics.check_arm_sources(provided)
        except ValueError as exc:
            sys.exit(f"ERROR: cross-implementation verification plan refused: {exc}")
    full_tensor_below = int(verify_cfg.get("full_tensor_below", 0))
    verify_key = tuple(verify_cfg.get("key") or diagnostics.KEY)
    return plan, full_tensor_below, verify_key, checked


def covers_declared_engines(engines, suite, arm, collector=None) -> bool:
    """Whether a run's engines are this arm's declared engines, compared under current names.

    The same comparison `coverage_of` and the validator make: a suite may still list a historical
    engine name, and the recorder records under the current one.
    """
    return canonical_engines(engines) == canonical_engines(engines_for_arm(suite, vendor=arm, collector=collector))


def smallest_shape(shapes, family=""):
    """The shape of `shapes` with the fewest elements (the first one on a tie)."""
    return min(shapes, key=lambda shape: math.prod(int(v) for v in cell_selector.shape_dims(shape, family) if v))


# Another arm's preflight runs the full-grid verify of a (population, thread row) only up to this many
# cells; a larger one is left to the rehearsal's narrowed verify (#186's time target).
PREFLIGHT_FULL_VERIFY_CELLS = 200


def _cells_for_population(selected_cells, population):
    """Return the selected cells belonging to one declared/covered population entry."""
    families = set(population["families"])
    shapes = {str(n) for n in population["n"]}
    batches = {int(b) for b in population["batch"]}
    return [
        c for c in selected_cells
        if c["regime"] == population["regime"]
        and c["family"] in families
        and str(c["shape"]) in shapes
        and int(c.get("batch", 1)) in batches
    ]


def rehearsal_cells(selected, order=None):
    """Cover the families and dtypes of each population/thread row without crossing both axes."""
    groups = {}
    for cell in selected:
        groups.setdefault((cell["regime"], str(cell["threads"])), []).append(cell)
    kept = []
    for cells in groups.values():
        pairs = {}
        for cell in cells:
            pairs.setdefault((cell["family"], cell["dtype"]), []).append(cell)
        families = {family for family, _ in pairs}
        dtypes = {dtype for _, dtype in pairs}
        while families or dtypes:
            family, dtype = max(pairs, key=lambda pair: (pair[0] in families) + (pair[1] in dtypes))
            candidates = pairs.pop((family, dtype))
            shape = smallest_shape([c["shape"] for c in candidates])
            batch = min(c.get("batch", 1) for c in candidates if c["shape"] == shape)
            kept.extend(c for c in candidates if c["shape"] == shape and c.get("batch", 1) == batch
                        and (order is None or c["order"] == order))
            families.discard(family)
            dtypes.discard(dtype)
    return kept


def measuring_toolkit_commit():
    """The toolkit revision a recording names as the one that measured it."""
    return run_state.toolkit_commit()


def preflight_arms(argv, root, arms):
    """Preflight every other arm of the job before this invocation times anything (#186).

    One binary links one library, so each arm is recorded by its own invocation; without this, a
    later arm's defect is found only after the earlier arms have been timed. Each arm is built,
    verified on its full grid, compared across implementations and rehearsed, in a scratch
    directory. It runs before this arm's own build, which therefore is the last one.
    """
    total_started = time.monotonic()
    for name in arms:
        print(f"preflight: arm {name!r} of this job, before any cell is timed", file=sys.stderr)
        started = time.monotonic()
        try:
            with contextlib.ExitStack() as stack:
                _main(argv=argv, root=root, stack=stack, ram_active=[False], preflight=name)
        except (SystemExit, Exception) as exc:
            sys.exit(f"ERROR: preflight of arm {name!r} failed; no cell was timed (a job that does not "
                     f"record this arm names the arms it records with --job-arms):\n{exc}")
        print(f"preflight: arm {name!r} passed in {time.monotonic() - started:.1f} s", file=sys.stderr)
    if arms:
        # The job log is where the preflight's cost on a real host is read (#186's time target).
        print(f"preflight: {len(arms)} other arm(s) took {time.monotonic() - total_started:.1f} s in total",
              file=sys.stderr)


def rehearse(argv, root, pin, cross_verification=None, preflight=None):
    """Run the whole recording path once, small and short, before anything is timed (#186).

    Every thread row and population of this invocation at its smallest shape goes through the same
    code as the real run: verify, the pinned timing cells, the manifest, `validate_run` and
    `report_run`, all in a scratch directory that no run directory or page ever reads. A failure
    exits naming the step. Returns the seconds it took.
    """
    base = descriptor.current().root / "target"
    base.mkdir(parents=True, exist_ok=True)
    scratch = pathlib.Path(tempfile.mkdtemp(prefix="rehearsal-", dir=base))
    context = {"pin": pin, "run_dir": scratch / "run", "cross": cross_verification, "step": "setup"}
    print(f"rehearsal: the smallest shape of every thread row, one short repetition, in {scratch}",
          file=sys.stderr)
    started = time.monotonic()
    try:
        with contextlib.ExitStack() as stack:
            _main(argv=argv, root=root, stack=stack, ram_active=[False], rehearsal=context,
                  preflight=preflight)
    except (SystemExit, Exception) as exc:
        sys.exit(f"ERROR: rehearsal failed at step '{context['step']}' after "
                 f"{time.monotonic() - started:.1f} s; no cell was timed (scratch kept in {scratch}):\n{exc}")
    duration = time.monotonic() - started
    shutil.rmtree(scratch)
    print(f"rehearsal passed in {duration:.1f} s", file=sys.stderr)
    return round(duration, 1)


def main(argv=None, root=None, *, on_row=None, on_post_measure_discard=None):
    ram_active = [False]
    with contextlib.ExitStack() as stack:
        try:
            return _main(argv=argv, root=root, stack=stack, ram_active=ram_active, on_row=on_row,
                         on_post_measure_discard=on_post_measure_discard)
        except quiet_cell.QuietCellError as exc:
            sys.exit(f"ERROR: {exc}")
        except OSError as exc:
            if exc.errno == errno.ENOSPC and ram_active[0]:
                sys.exit(f"ERROR: RAM stage ran out of space (ENOSPC): {exc}; "
                         f"refusing to fall back to disk")
            raise


def _main(argv=None, root=None, stack=None, ram_active=None, rehearsal=None, preflight=None,
          on_row=None, on_post_measure_discard=None):
    """One recording; with `rehearsal` (see `rehearse`), the same path narrowed and in a scratch dir.

    `preflight` names another arm of the same job (see `preflight_arms`): this command line for that
    arm, stopping before the first timed cell.
    """
    rehearsing = rehearsal is not None
    if root is not None:
        descriptor.set_root(root)
    d = descriptor.current()
    pin_env = d.measured["pin_env"]
    ap = argparse.ArgumentParser()
    ap.add_argument("profile")
    ap.add_argument("suite_id")
    ap.add_argument("--checkout", default=str(d.checkout_dir("library")))
    if d.has_upstream:
        ap.add_argument("--upstream", default=str(d.checkout_dir("upstream")),
                        help="the baseline checkout the harness links by path")
    timing = d.get('timing') or {}
    v2 = timing.get('version') == 2
    ap.add_argument("--reps", type=int, default=timing.get('reps', 5))
    ap.add_argument("--aa", type=int, default=timing.get('aa', 1), help="number of complete process-set repeats")
    ap.add_argument("--prime-ms", type=int, default=timing.get('prime_ms', 500))
    ap.add_argument("--regimes", default=None, help="override, comma separated")
    ap.add_argument("--families", default=None,
                    help="override: measure only these families (comma separated). The run records the "
                         "subset it covered, so a partial population is visible rather than implied.")
    ap.add_argument("--shapes", default=None,
                    help="override: measure only these declared shapes (comma separated). The run records "
                         "the shapes it covered, so a one-size-per-tier daily run is visible as a subset "
                         "rather than implied to be the whole grid.")
    ap.add_argument("--threads", default=None, help="override, comma separated")
    ap.add_argument("--dtypes", default=None)
    ap.add_argument("--cells", "--cell", dest="cells", action="append", default=None, metavar="SPEC",
                    help="exact cell selector over (regime, family, shape, dtype, order, threads): "
                         "repeatable JSON/YAML list or file, key=value pairs, or slash shorthand "
                         "regime/family/shape/dtype/order/threads; drives verification and timing "
                         "and is recorded in run.yaml")
    ap.add_argument("--engines", default=None,
                    help="which engine rows to declare as this run's own, for a report. It does not "
                         "select what the harness measures: the binary measures the rows it was "
                         "built with, whatever this says.")
    ap.add_argument("--vendor", default=None,
                    help="which vendor arm to record: one binary links one vendor library, so an arm "
                         "is its own run. Required when the suite declares more than one, and refused "
                         "when the suite declares none.")
    ap.add_argument("--collector", default=None,
                    help="which external-collector arm to record (declared in external_collectors). "
                         "Mutually exclusive with --vendor; invokes the collector command instead of "
                         "the measured binary, applying its per-arm thread environment.")
    ap.add_argument("--external-provider-json", default=None, metavar="PATH",
                    help="a JSON list of the external providers' collected identities "
                         "(name/version/commit/path/note/tag/sha256). Required when a suite measures an "
                         "engine whose provider is neither the measured library nor a vendor, so its "
                         "revision is recorded rather than assumed to be the measured checkout's.")
    ap.add_argument("--verify-arm", action="append", default=[], metavar="NAME=PATH",
                    help="directory (or verify-*.csv file) for an arm declared in suite.verify.arms "
                         "(#29); repeatable, overrides the arm's verify_dir.")
    ap.add_argument("--label", default=None, help="suffix for the run directory")
    ap.add_argument('--mode', choices=['unrecorded-cpufreq'],
                    help='record diagnostic rows on a pinned host with no cpufreq sysfs; never publish')
    ap.add_argument('--no-publish', action='store_true',
                    help='retain and validate run artifacts without publishing a result page')
    ap.add_argument('--pre-release', action='store_true',
                    help='mark candidate evidence as pre-release; requires --no-publish')
    ap.add_argument('--allow-local-commits', action='store_true',
                    help='for a throwaway probe: do not require the recorded source commits to exist '
                         'on their remotes. The manifest records it and the run is never published.')
    ap.add_argument('--bench-ram', action='store_true',
                    help='stage cell outputs in <ram-root>/<job-id> during measurement, copy to '
                         'data/results/... after the cell, and remove <ram-root>/<job-id> '
                         '(also enabled by CAMPAIGN_QUIET_CELL=1 or CAMPAIGN_BENCH_RAM=1)')
    ap.add_argument('--ram-root', default=None,
                    help='override the tmpfs staging root (default: CAMPAIGN_BENCH_RAM_ROOT or '
                         'profile quiet_cell.ram_root)')
    ap.add_argument('--job-id', default=None,
                    help='explicit job id for <ram-root>/<job-id> when SLURM_JOB_ID is unset')
    ap.add_argument('--quiet-services', choices=('auto', 'always', 'never'), default=None,
                    help='stop configured user units during measurement and restore/verify '
                         'on exit (auto: when 16T is measured and quiet-cell or --bench-ram is enabled)')
    ap.add_argument('--rehearse-only', action='store_true',
                    help='check this arm only and exit without timing or recording anything: build and '
                         'rehearsal, plus the full-grid verify and cross-implementation comparison when the '
                         'suite declares verify.arms. Not needed before a recording, which preflights the '
                         "job's other selected arms itself (see --job-arms)")
    ap.add_argument('--job-arms', default=None,
                    help='comma separated: the vendor and collector arms this job records. Every one of them '
                         'is preflighted before the first timed cell (default: all the suite declares; '
                         'for a collector arm, all its collectors)')
    args = ap.parse_args(argv)
    if args.pre_release and not args.no_publish:
        ap.error('--pre-release requires --no-publish; pre-release runs cannot be published')

    # A new recording is made under the current names: a historical suite id or engine name on
    # the command line is the suite or engine it was renamed to, and the run says so.
    if d.canonical_suite(args.suite_id) != args.suite_id:
        print(f"note: suite {args.suite_id!r} was renamed; recording under {d.canonical_suite(args.suite_id)!r}",
              file=sys.stderr)
        args.suite_id = d.canonical_suite(args.suite_id)
    profiles = d.profiles()
    suite = yaml.safe_load(d.suite_path(args.suite_id).read_text())
    spec = suite["runs"][0]
    arms = vendor_engines(spec["engines"])
    collectors = collector_engines(spec["engines"])
    if preflight is not None:
        args.vendor, args.collector = (None, preflight) if preflight in collectors else (preflight, None)
        args.engines, args.rehearse_only = None, True  # `--engines` names one arm's rows
    if args.vendor and args.collector:
        sys.exit("ERROR: --vendor and --collector are mutually exclusive; an external collector is "
                 "recorded as its own arm")
    collector_name = None
    collector_cfg = None
    if args.collector:
        if args.collector not in d.external_collectors:
            sys.exit(f"ERROR: unknown external collector {args.collector!r}; this campaign knows "
                     f"{sorted(d.external_collectors)}")
        if args.collector not in collectors:
            sys.exit(f"ERROR: --collector {args.collector!r} is not one of the external collectors "
                     f"this suite declares ({collectors})")
        collector_name = args.collector
        collector_cfg = d.collector_config(collector_name)
        arm = None
    elif (not args.vendor and not arms
          and not any(provider_of(e) in d.measured_providers for e in spec["engines"])
          and collectors):
        if len(collectors) == 1:
            collector_name = collectors[0]
            collector_cfg = d.collector_config(collector_name)
            arm = None
        else:
            sys.exit(f"ERROR: this suite declares the external collectors {collectors}; pass --collector")
    else:
        if args.vendor and not arms:
            sys.exit(f"ERROR: --vendor {args.vendor!r} was given, but this suite declares no vendor arm "
                     f"({spec['engines']})")
        if args.vendor:
            arm = args.vendor
        elif len(arms) == 1:
            arm = arms[0]
        elif arms:
            sys.exit(f"ERROR: this suite declares the vendor arms {arms}, and one binary links one vendor "
                     f"library, so one run records one of them: pass --vendor")
        else:
            # A suite with no vendor engine measures no BLAS/LAPACK vendor library: there is no arm to
            # select, and the manifest records no vendor identity rather than an empty one.
            arm = None
        if arm is not None and arm not in arms:
            sys.exit(f"ERROR: --vendor {arm!r} is not one of the arms this suite declares ({arms})")
        if arm is not None and arm not in d.vendor_providers:
            sys.exit(f"ERROR: unknown vendor arm {arm!r}; this campaign knows {list(d.vendor_providers)}")
    if (collector_name is None and arm is None
            and any("{vendor}" in token for token in d.measured.get("build_argv") or [])):
        sys.exit(f"ERROR: suite {args.suite_id!r}: measured.build_argv requires a vendor, but "
                 "runs[0].engines has no vendor entry")
    declared_arms = list(dict.fromkeys([*arms, *collectors]))
    # A collector arm never builds the measured binary, so by default it preflights only collectors.
    default_arms = list(collectors) if collector_name is not None else declared_arms
    job_arms = args.job_arms.split(",") if args.job_arms else default_arms
    unknown_arms = [name for name in job_arms if name not in declared_arms]
    if unknown_arms:
        sys.exit(f"ERROR: --job-arms names {unknown_arms}, which this suite does not declare "
                 f"({declared_arms})")
    # The measuring revision is taken now: a run that cannot name it could never be accepted later.
    measuring_commit = measuring_toolkit_commit()
    if not measuring_commit:
        sys.exit("ERROR: recording requires campaign-toolkit from a Git checkout or a pinned Git "
                 "installation (direct_url.json vcs_info.commit_id), so the run can name the toolkit "
                 "that measured it; nothing was built or timed")
    # What this arm is declared to measure: a suite may narrow one arm to some families and
    # scope a population to some profiles.
    declared = populations(suite, collector_name or arm, args.profile)
    # The profile's own budgets when the suite scopes some to it (`profile_threads`, or a
    # population's own `threads`).
    declared_threads = threads_for(suite, args.profile, collector_name or arm)

    def pop_threads(population):
        return [int(t) for t in population_threads(suite, args.profile, population)]
    selected_cells = None
    declared_full_cells = None
    selector_full = None
    rehearsal_order = next(iter(spec.get("order", [])), None) if d.measured.get("order_env") else None
    if args.cells:
        if any((args.regimes, args.families, args.shapes, args.threads, args.dtypes)):
            sys.exit("ERROR: --cells cannot be combined with --regimes/--families/--shapes/"
                     "--dtypes/--threads; the selector is the exact grid")
        try:
            requested = cell_selector.parse_selector(args.cells)
            declared_full_cells = cell_selector.declared_cells(suite, collector_name or arm, args.profile)
            selected_cells = cell_selector.select_cells(requested, declared_full_cells)
            cell_selector.check_complete_orders(selected_cells, declared_full_cells)
            if rehearsing:
                selected_cells = rehearsal_cells(selected_cells, rehearsal_order)
        except cell_selector.CellSelectionError as exc:
            sys.exit(f"ERROR: {exc}")
        covered = []
        ordered_regimes = list(dict.fromkeys(p["regime"] for p in declared))
        for regime in ordered_regimes:
            chosen = [c for c in selected_cells if c["regime"] == regime]
            if not chosen:
                continue
            families, shapes, batches = [], [], []
            for pop in declared:
                if pop["regime"] != regime:
                    continue
                for family in pop["families"]:
                    if family not in families and any(c["family"] == family for c in chosen):
                        families.append(family)
                for shape in pop["n"]:
                    if shape not in shapes and any(c["shape"] == shape for c in chosen):
                        shapes.append(shape)
                for batch in pop["batch"]:
                    if batch not in batches and any(c.get("batch") == batch for c in chosen):
                        batches.append(batch)
            entry = {"regime": regime, "families": families, "n": shapes, "batch": batches}
            matching = [pop for pop in declared if pop["regime"] == regime]
            if any("threads" in pop for pop in matching):
                entry["threads"] = sorted({int(c["threads"]) for c in chosen})
            covered.append(entry)
        threads = [int(t) for t in declared_threads
                   if any(str(c["threads"]) == str(t) for c in selected_cells)]
        dtypes = [str(v) for v in spec["dtypes"]
                  if any(str(c["dtype"]) == str(v) for c in selected_cells)]
        order = ([str(v) for v in spec.get("order", [])
                  if any(str(c["order"]) == str(v) for c in selected_cells)]
                 if "order" in spec else [])
        selected_keys = {(c["regime"], c["family"], c["shape"], c["dtype"], c["order"],
                          str(c["threads"]), c.get("batch")) for c in selected_cells}
        full_keys = {(c["regime"], c["family"], c["shape"], c["dtype"], c["order"],
                      str(c["threads"]), c.get("batch")) for c in declared_full_cells}
        selector_full = selected_keys == full_keys
    else:
        covered = declared
        if args.regimes:
            wanted = set(args.regimes.split(","))
            covered = [p for p in declared if p["regime"] in wanted]
        if args.families:
            wanted = set(args.families.split(","))
            declared_families = {f for p in declared for f in p["families"]}
            unknown = wanted - declared_families
            if unknown:
                sys.exit(f"ERROR: {sorted(unknown)} are not declared by this suite")
            covered = [dict(p, families=[f for f in p["families"] if f in wanted]) for p in covered]
            covered = [p for p in covered if p["families"]]
        if args.shapes:
            wanted = set(args.shapes.split(","))
            declared_shapes = {s for p in declared for s in p["n"]}
            unknown = wanted - declared_shapes
            if unknown:
                sys.exit(f"ERROR: {sorted(unknown)} are not declared by this suite")
            covered = [dict(p, n=[s for s in p["n"] if s in wanted]) for p in covered]
            covered = [p for p in covered if p["n"]]
        if args.threads:
            threads = [int(t) for t in args.threads.split(",")]
            undeclared = [t for t in threads if t not in declared_threads]
            if undeclared:
                sys.exit(f"ERROR: --threads names {undeclared}, which this suite does not declare "
                         f"for profile {args.profile!r} ({declared_threads}); nothing was built or "
                         f"measured")
        else:
            threads = declared_threads
        # Keep only populations that measure a selected budget, and record the budgets this run
        # actually selected for each of them (a --threads/--regimes run covers only those).
        narrowed, kept_threads = [], set()
        for p in covered:
            selected = [t for t in pop_threads(p) if t in threads]
            if not selected:
                continue
            kept_threads.update(selected)
            entry = dict(p)
            if "threads" in entry:
                entry["threads"] = selected
            narrowed.append(entry)
        covered = narrowed
        threads = [t for t in threads if t in kept_threads]
        dtypes = args.dtypes.split(",") if args.dtypes else spec["dtypes"]
        # A declared case axis -- the memory order, in the campaigns that declare one. It is part
        # of a cell's identity, so it is recorded and it is part of the coverage comparison.
        order = spec.get("order", [])
    if rehearsing and not args.cells:
        covered = [dict(p, n=[smallest_shape(p["n"])], batch=[min(p["batch"], key=int)]) for p in covered]
        if len(dtypes) > 1:
            selected_cells = []
            seen_cells = set()
            for p in covered:
                pop_rehearsal_threads = [t for t in pop_threads(p) if t in threads]
                pop_cells = rehearsal_cells([
                    {"regime": p["regime"], "family": family, "shape": p["n"][0], "dtype": dtype,
                     "order": layout, "threads": t, "batch": int(p["batch"][0])}
                    for family in p["families"] for dtype in dtypes
                    for layout in (order or [""]) for t in pop_rehearsal_threads
                ], rehearsal_order)
                for cell in pop_cells:
                    key = cell_selector.cell_key(cell) + (int(cell.get("batch", 1)),)
                    if key not in seen_cells:
                        seen_cells.add(key)
                        selected_cells.append(cell)
            declared_full_cells = cell_selector.declared_cells(suite, collector_name or arm, args.profile)
            selected_keys = {cell_selector.cell_key(c) + (int(c.get("batch", 1)),) for c in selected_cells}
            full_keys = {cell_selector.cell_key(c) + (int(c.get("batch", 1)),) for c in declared_full_cells}
            selector_full = selected_keys == full_keys
    if not covered or not threads:
        sys.exit("ERROR: the selected regimes/families/shapes leave no population or thread row; "
                 "nothing would be measured")
    # The engines this arm is expected to measure: for an external collector, only its own rows;
    # otherwise the measured provider's rows plus this arm's own vendor row.
    engines = args.engines.split(",") if args.engines else engines_for_arm(suite, vendor=arm, collector=collector_name)
    renamed = [e for e in engines if d.canonical_engine(e) != e]
    if renamed:
        print(f"note: engine(s) {renamed} were renamed; recording under "
              f"{[d.canonical_engine(e) for e in renamed]}", file=sys.stderr)
        engines = [d.canonical_engine(e) for e in engines]
    if collector_name is not None:
        bad_engines = [e for e in engines if provider_of(e) != collector_name]
        if bad_engines:
            sys.exit(f"ERROR: --collector {collector_name!r} can only record engines provided by "
                     f"{collector_name!r}, not {bad_engines}")
    else:
        col_in_engines = collector_engines(engines)
        if col_in_engines:
            sys.exit(f"ERROR: engines {engines} include external collector(s) {col_in_engines}; "
                     f"record them with --collector")
    external = (load_external_providers(args.external_provider_json)
                if args.external_provider_json else [])
    require_external_identities(engines, external)
    verify_arm_overrides = parse_verify_arm_overrides(args.verify_arm)
    verify_arm_plan = resolve_verify_arm_plan(suite, verify_arm_overrides, d.root)
    # Before anything that takes minutes -- the CPU checks, the lock, the build, any timing: every
    # library this arm links has to link and load on this host, with the build's own search paths.
    # A missing `-liomp5` otherwise surfaces at the build step of whichever unit reaches it first.
    # External-collector arms do not build or link the measured binary, so link_preflight does not apply.
    link_report = (None if collector_name is not None or rehearsing else
                   link_preflight.for_run(d.root, vendor=arm, features=build_features(suite, arm, d),
                                          loader_paths=d.loader_paths))
    if link_report is not None:
        print(link_report["text"], file=sys.stderr)
        if not link_report["ok"]:
            sys.exit(f"ERROR: the link preflight failed ({link_preflight.CONFIG}); nothing was built or measured")
    check_cpu_sets(suite, profiles)
    profile = next(p for p in profiles if p["name"] == args.profile)
    is_pinned = profile.get("pinned", True)
    if is_pinned and not can_pin():
        sys.exit(f"ERROR: profile {args.profile!r} is pinned, but this host has no CPU affinity "
                 f"interface (no os.sched_getaffinity, {platform.system()}); a run here cannot be "
                 f"pinned, so record it under a profile that declares `pinned: false`")
    cpu_sets, cpu_source = cpu_sets_for(suite, profile, threads)
    print(f"cpu sets from {cpu_source}: "
          + ", ".join(f"{t}T {c}" for t, c in cpu_sets.items()), file=sys.stderr)
    observer_record = None
    if is_pinned:
        ancestor_sampling = None
        if not rehearsing:
            warn_if_measured_cpus_span_l3_domains(cpu_sets)
            require_observer_off_measured_cpus(cpu_sets, unobserved_rows(profile, cpu_sets))
            if observer_cpus(cpu_sets) or not unobserved_rows(profile, cpu_sets):
                ancestor_sampling = require_quiet_ancestors(cpu_sets)
            require_quiet_observing_side(cpu_sets)
        observer_record = observer_affinity(cpu_sets)
        if ancestor_sampling is not None:
            observer_record["ancestor_sampling"] = ancestor_sampling
    else:
        print(f"warning: profile {args.profile!r} is unpinned: no CPU affinity, observer split or "
              f"idle gate applies, and the manifest records threads.pinned: false", file=sys.stderr)
    require_boost_disabled()
    cpu_root = pathlib.Path(frequency.SYSFS_ROOT) / frequency.CPU
    missing_cpufreq = is_pinned and not (any(cpu_root.glob('cpu[0-9]*/cpufreq')) or (cpu_root / 'cpufreq').exists())
    if bool(args.mode) != missing_cpufreq:
        ap.error('--mode unrecorded-cpufreq is required for (and only for) pinned hosts without cpufreq sysfs')
    diagnostic_only = False
    if args.mode:
        refusals, diagnostic = power_gate(frequency.SYSFS_ROOT)
        if refusals:
            sys.exit('ERROR: --mode unrecorded-cpufreq refuses a measurement row: '
                     + '; '.join(refusals))
        if diagnostic:
            diagnostic_only = True
            print('warning: --mode unrecorded-cpufreq records a diagnostic_only row: '
                  + '; '.join(diagnostic), file=sys.stderr)
    require_numa_recorded(profile)
    if rehearsing:
        # One short repetition; v2 keeps the least its validator accepts (two calls, one full
        # engine-order rotation of at least two process sets).
        args.reps, args.aa, args.prime_ms = (2, max(2, len(engines)), 1) if v2 else (1, 1, 1)
    if args.reps < 1 or args.aa < 1 or args.prime_ms < 1:
        sys.exit('ERROR: repetitions, process sets and priming must be positive')
    # Quiet-cell harness configuration: opt-in via CLI flags or env vars.
    # Validated before build/lock so an unconfigured/missing RAM root or SLURM_JOB_ID fails fast.
    quiet_env = quiet_cell.env_flag("CAMPAIGN_QUIET_CELL")
    use_bench_ram = bool(args.bench_ram) or quiet_env or quiet_cell.env_flag("CAMPAIGN_BENCH_RAM")
    outer_services = quiet_cell.env_flag("CAMPAIGN_QUIET_SERVICES_OUTER")
    svc_mode = (args.quiet_services
                or (os.environ.get("CAMPAIGN_QUIET_SERVICES") or "").strip().lower()
                or ("auto" if (quiet_env or use_bench_ram) else "never"))
    if svc_mode not in ("auto", "always", "never"):
        sys.exit(f"ERROR: invalid quiet-services mode {svc_mode!r} (expected auto|always|never)")
    manage_services = False if outer_services else (
        svc_mode == "always" or (svc_mode == "auto" and quiet_cell.includes_16t(threads))
    )
    if rehearsing or args.rehearse_only:
        # A rehearsal stages nothing in RAM and leaves the services to the real run.
        use_bench_ram = manage_services = outer_services = False
    use_quiet_session = use_bench_ram or manage_services or outer_services
    quiet_ram_root = (
        quiet_cell.resolve_ram_root(args.ram_root, profile=profile) if use_bench_ram else None
    )
    quiet_job_id = quiet_cell.resolve_job_id(args.job_id) if use_bench_ram else (
        quiet_cell.resolve_job_id(args.job_id)
        if (args.job_id or os.environ.get("SLURM_JOB_ID")) else None
    )
    quiet_max_bytes = (
        quiet_cell.resolve_max_bytes(profile=profile)
        if use_quiet_session else quiet_cell.DEFAULT_MAX_BYTES
    )
    quiet_units = quiet_cell.resolve_units(profile=profile) if manage_services else None
    if use_bench_ram:
        quiet_cell.check_ram_budget(quiet_ram_root, max_bytes=quiet_max_bytes)
    toolkit = None
    harness = {'commit': git(d.root, 'rev-parse', 'HEAD'), **harness_source_state(d)}
    if v2:
        if args.reps < 2 or args.aa < 2 or not engines or args.aa % len(engines):
            sys.exit('ERROR: v2 needs >=2 calls, >=2 process sets and complete engine-order rotation cycles')
        toolkit_root = pathlib.Path(__file__).resolve().parent.parent
        toolkit = toolkit_identity(toolkit_root)
        if toolkit['dirty'] or harness['dirty']:
            sys.exit('ERROR: v2 requires clean, committed toolkit and harness source')
    # Before the lock, the build and any timing: every source commit the manifest will record has
    # to be one CI can fetch. The harness's own outputs are committed afterwards, which is fine;
    # what is checked is the source commit.
    if rehearsing or preflight:
        pass  # the invocation being rehearsed has already asked the remotes
    elif not args.allow_local_commits:
        remote_sources = [('library', pathlib.Path(args.checkout), 'library'),
                          ('harness', d.root, 'harness')]
        if d.has_upstream:
            remote_sources.append(('upstream', pathlib.Path(args.upstream), 'upstream'))
        if v2:
            remote_sources.append(('toolkit', toolkit_root, 'toolkit'))
        require_commits_on_remote(remote_sources, args.label)
    else:
        print('warning: --allow-local-commits: recorded commits may exist only locally; this run '
              'will not be published', file=sys.stderr)

    # One measurement at a time, and no build while a measurement runs. Taken
    # before the build and held for the whole run.
    # A rehearsal runs inside the invocation that already holds the lock.
    nested = rehearsing or preflight is not None
    lock_path = pathlib.Path(os.devnull) if nested else d.root / "target/campaign.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = open(lock_path, "w")
    if stack is not None:
        stack.callback(lock.close)
    try:
        if not nested:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit("ERROR: another campaign run holds target/campaign.lock; "
                 "the campaign is one measurement at a time")

    if not rehearsing and not args.rehearse_only:
        preflight_arms(argv, root, [name for name in job_arms if name != (collector_name or arm)])

    checkout = pathlib.Path(args.checkout)
    upstream = pathlib.Path(args.upstream) if d.has_upstream else None
    if rehearsing:
        pin = rehearsal["pin"]
    elif collector_name is not None:
        pin = collector_pin(checkout, d, upstream)
    else:
        pin = build(checkout, arm, upstream, build_features(suite, arm, d))
    rev, dirty = pin[pin_env["rev"]], pin[pin_env["dirty"]] == "true"
    if v2 and (dirty or (d.has_upstream and pin[d.upstream['pin_env']['dirty']] == 'true')):
        sys.exit('ERROR: v2 requires clean committed library checkouts')
    if dirty:
        print("WARNING: the measured checkout is dirty; this cell will be marked dirty", file=sys.stderr)
    upstream_block = None
    if d.has_upstream:
        up_env = d.upstream["pin_env"]
        upstream_block = {
            "url": d.upstream["url"],
            "commit": pin[up_env["rev"]],
            "version": pin.get(up_env.get("version", "")) or None,
            "ref": pin.get(up_env.get("ref", "")) or None,
            "dirty": pin[up_env["dirty"]] == "true",
            "measured_path": pin[up_env["dir"]],
        }

    # A preflight (another arm of the job, or `--rehearse-only` on a cross-checked suite) also runs
    # the full-grid verify and the cross-arm comparison: a narrowed rehearsal cannot see those.
    check_only = args.rehearse_only and not rehearsing
    if check_only and preflight is None and verify_arm_plan is None:
        rehearse(argv, root, pin)
        return 0

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"{stamp}-{args.label}" if args.label else stamp
    if rehearsing:
        dest_run_dir = rehearsal["run_dir"]
    elif check_only:
        (d.root / "target").mkdir(parents=True, exist_ok=True)
        dest_run_dir = pathlib.Path(tempfile.mkdtemp(prefix="preflight-", dir=d.root / "target"))
    else:
        dest_run_dir = d.data_dir / args.profile / args.suite_id / name
    quiet_session = None
    if use_quiet_session:
        own_stage_root = not bool(os.environ.get("CAMPAIGN_QUIET_RUN_DIRS_FILE"))
        quiet_session = quiet_cell.QuietCellSession(
            job_id=quiet_job_id,
            ram_root=quiet_ram_root,
            profile=profile,
            max_bytes=quiet_max_bytes,
            enable_ram=use_bench_ram,
            manage_services=manage_services,
            units=quiet_units,
            systemctl=os.environ.get("CAMPAIGN_QUIET_SYSTEMCTL", "systemctl"),
            own_stage_root=own_stage_root,
            stage_subdir=None if own_stage_root else f"run-{name}",
        )
        if stack is not None:
            stack.enter_context(quiet_session)
        else:
            quiet_session.__enter__()
        if use_bench_ram and ram_active is not None:
            ram_active[0] = True
    if quiet_session is not None and quiet_session.enable_ram:
        run_dir = quiet_session.stage_work_dir
    else:
        run_dir = dest_run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
    if link_report is not None:
        # The evidence that the linked libraries were the ones checked, kept with the run.
        (run_dir / "link-preflight.json").write_text(json.dumps(link_report, indent=2) + "\n")

    if collector_name is not None:
        cmd_prefix = resolve_collector_command(collector_cfg, d.root)
        binary = collector_hash_target(collector_cfg, cmd_prefix, d.root)
        harness_args = list(collector_cfg.get("args") or [])
    else:
        bin_dir = pathlib.Path(pin[pin_env.get("bin_dir", "BIN_DIR")])
        binary = bin_dir / d.measured["binary"]
        cmd_prefix = [str(binary)]
        harness_args = list(d.measured.get("harness_args") or [])
    # Arguments that belong to a verify and not to a timing pass. A campaign whose single row has
    # no sibling to compare against hands its harness another arm's diagnostics here; the timing
    # invocation must not see them, or a measurement would depend on the reference it was
    # checked against. A suite may declare its own, because two strategies of one campaign are
    # checked against two different references and one descriptor cannot say both.
    verify_args = list(suite.get("verify_args") or d.measured.get("verify_args") or [])
    binary_sha256 = hashlib.sha256(binary.read_bytes()).hexdigest() if v2 else None
    if v2:
        if collector_name is not None:
            (run_dir / 'build-info.json').write_text(json.dumps({
                'pin': pin,
                'collector': {'name': collector_name, 'command': cmd_prefix,
                              'env': dict(collector_cfg.get('env') or {})},
                'admission': {'harness': harness, 'toolkit': toolkit, 'argv': list(sys.argv)},
                'binary': {'path': str(binary), 'sha256': binary_sha256},
                'python': sys.version,
            }, indent=2) + '\n')
        else:
            (run_dir / 'build-info.json').write_text(json.dumps({
                'pin': pin,
                'admission': {'harness': harness, 'toolkit': toolkit, 'argv': list(sys.argv)},
                'binary': {'path': str(binary), 'sha256': binary_sha256},
                'rustc': sh(['rustc', '-vV']).stdout,
                'cargo': sh(['cargo', '-vV']).stdout,
                'env': {key: value for key, value in os.environ.items()
                        if key in ('RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS', 'CARGO_BUILD_TARGET', 'CC', 'CFLAGS')
                        or key.startswith('CARGO_PROFILE_')},
            }, indent=2) + '\n')
    pinned = protocol_script(checkout, "pinned.sh")
    idle = protocol_script(checkout, "idle_cpus.py")
    if not pinned.exists() or not idle.exists():
        sys.exit(f"ERROR: {pinned} or {idle} missing; the timing protocol must be present")

    pinned_identity = None
    if is_pinned:
        try:
            pinned_identity = frequency.script_identity(pinned)
        except ValueError as exc:
            detail = str(exc)
            prefix = f"{pinned.resolve()}: "
            sys.exit(f"ERROR: {detail}" if detail.startswith(prefix) else f"ERROR: {prefix}{detail}")
        except OSError as exc:
            sys.exit(f"ERROR: {pinned.resolve()}: cannot read pinned script for boundary protocol "
                     f"{frequency.BOUNDARY_PROTOCOL}: {exc}")

    # The thread budget is the measurement's, not the environment's. The vendor
    # library is set from the row's budget by the harness and read back, so an
    # ambient value must not be inherited as if it were a declaration.
    env = dict(os.environ)
    if quiet_session is not None and quiet_session.enable_ram and quiet_session.stage_tmp_dir is not None:
        env["TMPDIR"] = str(quiet_session.stage_tmp_dir)
        env["PINNED_EVIDENCE_DIR"] = str(quiet_session.stage_root / "failed-evidence")
    if profile.get("placement"):
        env["PINNED_PLACEMENT"] = profile["placement"]  # the label, the launcher and the check share one source (#176)
    for variable in d.vendor_env:
        env.pop(variable, None)
    # The harness takes no layout argument. A campaign that names the variable its harness reads for
    # one (`measured.order_env`) has the rehearsal run one layout; otherwise it runs all declared.
    if rehearsing and rehearsal_order is not None:
        order = [rehearsal_order]
        env[d.measured["order_env"]] = str(rehearsal_order)
    env.setdefault("CARGO_BUILD_JOBS", str(max(1, (os.cpu_count() or 4) // 4)))
    # A library the harness loads but was not built into the measured checkout needs its
    # directory on the loader path. The directories are the campaign's declaration, expanded
    # from the environment; whatever `LD_LIBRARY_PATH` the recorder inherited is kept after them.
    loader_paths = [os.path.expandvars(path) for path in d.loader_paths]
    if loader_paths:
        inherited = env.get("LD_LIBRARY_PATH")
        env["LD_LIBRARY_PATH"] = os.pathsep.join(loader_paths + ([inherited] if inherited else []))

    # What the harness or external collector reports it loaded decides the manifest, not what was
    # asked for: the arm and the binary have to agree, or the run is not recorded at all.
    info_env = collector_env_for_threads(env, collector_cfg, threads[0]) if collector_cfg else env
    identity = vendor_identity(cmd_prefix, info_env, threads[0] if v2 else None)
    if v2:
        (run_dir / 'binary-info.txt').write_text('\n'.join(f'{k}={v}' for k, v in identity.items()) + '\n')
    if arm is not None and identity.get("vendor.name") != arm:
        sys.exit(f"ERROR: this run records the {arm} arm, but the harness built for it reports "
                 f"{identity.get('vendor.name')!r}; a page may not name a vendor the binary did "
                 f"not link")
    # A suite with no vendor engine is not comparing against a vendor: what the binary happens
    # to link is a build detail, not a comparison subject, and a manifest that named it would
    # claim an arm the declaration never asked for (validate_run refuses exactly that).
    vendor_record = (vendor_block(identity, pin.get(pin_env.get("env", "BUILD_ENV")))
                     if arm is not None else None)

    guards = []
    csvs = []
    verification_files = []
    # The CSV of every measured cell by thread count; the harness's `<csv>.affinity` beside each is the
    # CPU set the measured process reported about itself (#172).
    cell_csvs = {}

    # 1. correctness first. A suite may declare the grid its verify runs on (`verify:` with `n`
    # and/or `threads`), because a verify recomputes every case and one expensive shape must not
    # decide whether a publication happens at all: the timing grid stays what the declaration
    # says, and the check is stated rather than implied. Without the block the verify covers the
    # whole declared grid, which is what every campaign did before.
    if rehearsing:
        rehearsal["step"] = "verify"
        verify_arm_plan = None  # the invocation being rehearsed compared the arms on the full grid
    verify_cfg = suite.get("verify") or {}
    verify_grid = {k: verify_cfg[k] for k in ("n", "threads") if k in verify_cfg}
    cross_arm = verify_arm_plan is not None
    full_tensor_below = verify_arm_plan[1] if cross_arm else 0
    write_verify_csv = v2 or cross_arm
    # `verify.n` and `verify.threads` name values from the suite declaration; an exact
    # subset intersects them with what it selected instead of rejecting a declared value it
    # did not select.  Thus the declaration is the bound for `verify.n` (never widen), while
    # a selected shape/thread outside the narrowing keeps the selection's own values.
    declared_n = {str(n) for population in declared for n in population["n"]}
    # `verify.threads` names the one budget the verify runs at (#28): correctness does not need
    # every measured budget, and the widest one covers the most threaded code paths. The cells at
    # the other budgets are timed only, and the run records and prints that.
    verify_budget = verify_grid.get("threads")
    if verify_budget is not None and str(verify_budget) not in {str(t) for t in declared_threads}:
        sys.exit(f"ERROR: verify.threads is {verify_budget}, which is not a declared thread budget "
                 f"({', '.join(str(t) for t in declared_threads)}); a check may narrow the grid, "
                 f"never widen it")
    try:
        verify_budget = timing_evidence.apply_verify_grid_threads(
            verify_grid, threads, exact_subset=selected_cells is not None)
    except ValueError as exc:
        sys.exit(f"ERROR: {exc} "
                 f"({', '.join(str(t) for t in threads)}); a check cannot run at a budget the run "
                 f"does not measure")
    recorded_verify_grid = dict(verify_grid)
    if verify_budget is None:
        recorded_verify_grid.pop("threads", None)
    narrow_n = {str(v) for v in verify_grid.get("n", [])}
    if narrow_n:
        unknown = narrow_n - declared_n
        if unknown:
            sys.exit(f"ERROR: verify.n names {sorted(unknown)}, which the declaration does not "
                     f"cover; a check may narrow the grid, never widen it")
    verify_threads = [t for t in threads if str(t) == str(verify_budget)] if verify_budget is not None else threads
    harness_env = {name: env.get(name) for name in d.recorded_env} if d.recorded_env else {}
    verify_ref_env = {**harness_env, **(dict(collector_cfg.get("env") or {}) if collector_cfg else {})}
    collector_skips = dict(collector_cfg.get("skipped_families") or {}) if collector_cfg else {}
    # Use the covered-list position to distinguish populations sharing a regime,
    # even when filters have narrowed them to identical axes.
    regimes = [p["regime"] for p in covered]
    population_suffixes = [f"-p{i}" if regimes.count(regime) > 1 else ""
                           for i, regime in enumerate(regimes)]
    verified_n = []
    for population, suffix in zip(covered, population_suffixes):
        if selected_cells is not None:
            pop_cells = _cells_for_population(selected_cells, population)
            selected_shapes = list(dict.fromkeys(c["shape"] for c in pop_cells))
            population_n = timing_evidence.narrow_verify_shapes(selected_shapes, narrow_n)
        else:
            pop_cells = None
            population_n = verify_population_shapes(population, narrow_n)
        verified_n.append({"regime": population["regime"], "shapes": [str(n) for n in population_n]})
        if selected_cells is not None:
            pop_verify_threads = [t for t in verify_threads
                                  if any(str(c["threads"]) == str(t) for c in pop_cells)]
        else:
            pop_verify_threads = [t for t in pop_threads(population)
                                  if str(t) in {str(v) for v in verify_threads}]
        if selected_cells is None and verify_budget is not None and not pop_verify_threads:
            sys.exit(f"ERROR: verify.threads is {verify_budget}, which population "
                     f"{population['regime']!r} does not measure; it would be timed but never "
                     f"verified")
        for t in pop_verify_threads:
            # A check-only pass times nothing and publishes nothing, and its rehearsal verifies the
            # narrowed grid. A cross-arm comparison needs the whole grid, so it is never narrowed.
            if check_only and not cross_arm:
                if selected_cells is not None:
                    census = len(timing_evidence.expected_cells({
                        "run_spec": {"cells": [c for c in pop_cells
                                               if str(c["threads"]) == str(t) and c["shape"] in population_n],
                                     "engines": list(engines)},
                        "threads": {"counts": [t]}}))
                else:
                    census = len(declared_verify_cells(population, population_n, dtypes, engines, t, order=order))
                if census > PREFLIGHT_FULL_VERIFY_CELLS:
                    print(f"preflight: full-grid verify of {population['regime']} {t}T skipped ({census} cells); "
                          f"the rehearsal verifies its narrowed grid", file=sys.stderr)
                    continue
            stem = f"verify-{population['regime']}-{t}t{suffix}"
            out = run_dir / f"{stem}.txt"
            guard = run_dir / f"{stem}.guard"
            if selected_cells is not None:
                cells_group = [c for c in pop_cells
                               if str(c["threads"]) == str(t)
                               and c["shape"] in population_n]
                if not cells_group:
                    continue
                invocations = cell_selector.group_for_invocation(cells_group)
                part_paths = []
                stdout_parts, stderr_parts = [], []
                first_bad = None
                for index, invocation in enumerate(invocations):
                    part_csv = run_dir / f".{stem}.part{index}.csv"
                    if write_verify_csv:
                        part_paths.append(part_csv)
                    verify_env = collector_env_for_threads(
                        {**env, 'PINNED_CSV': str(part_csv) if write_verify_csv else ''},
                        collector_cfg, t)
                    if cross_arm and full_tensor_below > 0:
                        verify_env['BENCH_FULL_TENSOR_BELOW'] = str(full_tensor_below)
                    part = subprocess.run(
                        [str(pinned), cpu_sets[str(t)], "--", *cmd_prefix, "verify",
                         *harness_args, *verify_args,
                         "--threads", str(t),
                         "--n", ",".join(invocation["shapes"]),
                         "--batch", str(invocation["batch"]),
                         "--dtype", ",".join(invocation["dtypes"]),
                         "--family", ",".join(invocation["families"]),
                         "--rows", ",".join(engines),
                         *(['--regime', population['regime'], '--csv', str(part_csv)]
                           if write_verify_csv else [])],
                        env=verify_env, capture_output=True, text=True)
                    stdout_parts.append(part.stdout or "")
                    stderr_parts.append(part.stderr or "")
                    if part.returncode != 0 or "MISMATCH" in (part.stdout or ""):
                        if first_bad is None or first_bad.returncode == 0:
                            first_bad = part
                r = subprocess.CompletedProcess(
                    first_bad.args if first_bad is not None else [],
                    first_bad.returncode if first_bad is not None else 0,
                    "".join(stdout_parts), "".join(stderr_parts))
                out.write_text(r.stdout)
                guard.write_text(r.stderr)
                guards.append(guard.name)
                if r.returncode != 0 or "MISMATCH" in r.stdout:
                    sys.exit(f"ERROR: verify failed for {population['regime']} {t}T (see {out}); nothing published")
                if write_verify_csv:
                    csv_path = run_dir / f'{stem}.csv'
                    if not _merge_csv_parts(part_paths, csv_path, cells_group):
                        if cross_arm:
                            lock.close()
                            sys.exit(f"ERROR: verify did not write {csv_path}; nothing published")
                    else:
                        _consolidate_sidecars(part_paths, csv_path)
                    expected = timing_evidence.expected_cells({
                        "run_spec": {"cells": cell_selector.selected_record_cells(cells_group),
                                     "engines": list(engines)},
                        "threads": {"counts": [t]},
                    })
                else:
                    expected = declared_verify_cells(population, population_n, dtypes, engines, t, order=order)
            else:
                verify_env = collector_env_for_threads(
                    {**env, 'PINNED_CSV': str(run_dir / f'{stem}.csv') if write_verify_csv else ''},
                    collector_cfg, t)
                if cross_arm and full_tensor_below > 0:
                    verify_env['BENCH_FULL_TENSOR_BELOW'] = str(full_tensor_below)
                r = subprocess.run([str(pinned), cpu_sets[str(t)], "--", *cmd_prefix, "verify",
                                    *harness_args, *verify_args,
                                    "--threads", str(t),
                                    "--n", ",".join(population_n),
                                    "--batch", ",".join(str(b) for b in population["batch"]),
                                    "--dtype", ",".join(dtypes),
                                    "--family", ",".join(population["families"]),
                                    "--rows", ",".join(engines),
                                    *(['--regime', population['regime'], '--csv', str(run_dir / f'{stem}.csv')]
                                      if write_verify_csv else [])],
                                   env=verify_env,
                                   capture_output=True, text=True)
                out.write_text(r.stdout)
                guard.write_text(r.stderr)
                guards.append(guard.name)
                if r.returncode != 0 or "MISMATCH" in r.stdout:
                    sys.exit(f"ERROR: verify failed for {population['regime']} {t}T (see {out}); nothing published")
                expected = declared_verify_cells(population, population_n, dtypes, engines, t, order=order)
            problem = verify_gate_problem(
                r.stdout, verify_args, harness_args,
                run_dir / f'{stem}.csv' if write_verify_csv else None,
                expected,
                recorded_env=verify_ref_env,
                collector_skips=collector_skips,
                harness_env=harness_env)
            if problem is not None:
                sys.exit(f"ERROR: verify did not report a clean grid for "
                         f"{population['regime']} {t}T: {problem}")
            if write_verify_csv:
                csv_path = run_dir / f'{stem}.csv'
                if cross_arm and not csv_path.exists():
                    lock.close()
                    sys.exit(f"ERROR: verify did not write {csv_path}; nothing published")
                verification_files.append(f'{stem}.csv')
                if v2:
                    cell_csvs.setdefault(t, []).append(csv_path)
            if quiet_session is not None and quiet_session.enable_ram:
                quiet_session.check_budget()

    # Cross-implementation diagnostic check (#29): runs before timing when the suite declares more
    # than one arm in `verify.arms`. A disagreement, malformed diagnostic, missing key column or
    # duplicate cell aborts the run before any timing pass and publishes nothing.
    cross_verification = rehearsal["cross"] if rehearsing else None
    if cross_arm:
        arm_plan, full_tensor_below, verify_key, checked = verify_arm_plan
        arm_sources = {
            arm_name: ([run_dir / name for name in verification_files] if src is None else src)
            for arm_name, src in arm_plan
        }
        try:
            cross_verification = diagnostics.compare_arms(
                arm_sources,
                key=verify_key,
                tolerance=diagnostics.TOLERANCE,
                full_tensor_below=full_tensor_below,
                rtol=diagnostics.FULL_RTOL,
                atol=diagnostics.FULL_ATOL,
                prechecked=checked,
            )
        except ValueError as exc:
            lock.close()
            sys.exit(f"ERROR: cross-implementation verification refused: {exc}; nothing published")
        if not cross_verification["ok"]:
            (run_dir / "verification.yaml").write_text(yaml.safe_dump(cross_verification, sort_keys=False))
            lock.close()
            sys.exit(f"ERROR: cross-implementation verification failed: "
                     f"{diagnostics.format_failures(cross_verification)}; nothing published")

    rehearsal_record = None
    if rehearsing:
        rehearsal["step"] = "timing"
    else:
        duration = rehearse(argv, root, pin, cross_verification, preflight=preflight)
        if check_only:
            shutil.rmtree(dest_run_dir)
            lock.close()
            return 0
        if duration is not None:
            rehearsal_record = {"toolkit_commit": measuring_commit, "suite_id": args.suite_id,
                                "arm": collector_name or arm, "profile": args.profile, "rows": list(threads),
                                "duration_seconds": duration}

    def sources_moved():
        """(source, why) for a measured source that changed since the recording started.

        The end check is the authority; this is the same test run between process sets so a
        mid-run edit stops the recording in minutes instead of after hours of timing.
        """
        moved = []
        if v2:
            if hashlib.sha256(binary.read_bytes()).hexdigest() != binary_sha256:
                moved.append(('the measured binary', 'its SHA-256 changed'))
            for source, commit in sources:
                if source_changed(source, commit, d):
                    moved.append((source, 'HEAD moved or the tree is dirty'))
        return moved

    sources = []
    if v2:
        sources = [(d.root, harness['commit']), (toolkit_root, toolkit['commit']),
                   (pin[pin_env['dir']], rev)]
        if upstream_block:
            sources.append((upstream_block['measured_path'], upstream_block['commit']))

    # 2. timing, one CSV per (repeat, population, threads).
    failed_cells = []
    unannotated_csvs = []

    def warn_unannotated():
        """Print the collected row-sample annotation skips once, naming each CSV once.

        A skipped annotation keeps the cell (an unannotated CSV is still a measurement). The
        cell's CSV exists by the time the skip is collected (existence is asserted above), so a
        skip is an empty or ragged file, never a missing one. Count distinct names,
        not the number of appends.
        """
        names = sorted(set(unannotated_csvs))
        if names:
            print(f"WARNING: skipped row-sample annotation for {len(names)} cell CSV(s) "
                  f"(empty or ragged); declared row_samples.columns were not added: "
                  + ", ".join(names), file=sys.stderr)

    frequency_rows = {}
    sampling_interval = None
    all_frequency_samples = []
    below_floor_cells = []
    used_aperf_mperf = False
    row_sample_columns = d.row_sample_columns
    for rep in range(args.aa):
        for population, suffix in zip(covered, population_suffixes):
            if selected_cells is not None:
                pop_cells_all = _cells_for_population(selected_cells, population)
                run_threads = [t for t in threads
                               if any(str(c["threads"]) == str(t) for c in pop_cells_all)]
            else:
                run_threads = [t for t in pop_threads(population) if t in threads]
            for t in run_threads:
                stem = f"run{rep}-{population['regime']}-{t}t{suffix}"
                cells_group = None
                if selected_cells is not None:
                    cells_group = [c for c in _cells_for_population(selected_cells, population)
                                   if str(c["threads"]) == str(t)]
                    if not cells_group:
                        continue
                measured_spec = cpu_sets[str(t)]
                observer = frequency_observer(profile, t, measured_spec) if is_pinned else None
                sampler = None
                sampler_options = {"mode": args.mode} if args.mode else {}
                if selected_cells is None:
                    sampler = (frequency.Sampler(parse_cpu_list(measured_spec), observer=observer["cpus"],
                                                 **sampler_options) if is_pinned else None)
                    # Every sampler in one run is constructed with the same interval; the last one is
                    # the interval the manifest records (last wins, and they agree today).
                    if sampler:
                        sampling_interval = sampler.interval
                    run_env = collector_env_for_threads(
                        {**env, 'PINNED_CSV': str(run_dir / f'{stem}.csv')},
                        collector_cfg, t)
                    try:
                        r = frequency.run_pinned(
                            [str(pinned), measured_spec, "--", *cmd_prefix, "run", *harness_args,
                             "--threads", str(t),
                             "--n", ",".join(population["n"]),
                             "--batch", ",".join(str(b) for b in population["batch"]),
                             "--dtype", ",".join(dtypes),
                             "--family", ",".join(population["families"]),
                             "--regime", population["regime"],
                             "--rows", ",".join(engines),
                             "--reps", str(args.reps), "--prime-ms", str(args.prime_ms),
                             *(['--statistic', 'median', '--rotate-rows', str(rep % len(engines))]
                               if v2 else []),
                             "--csv", str(run_dir / f"{stem}.csv")],
                            sampler=sampler, env=run_env, capture_output=True, text=True)
                    except RuntimeError as exc:
                        sys.exit(f"ERROR: cell {stem}, {pinned.resolve()}: {exc}; "
                                 "boundary evidence is invalid, run aborted without publication")
                    except OSError as exc:
                        sys.exit(f"ERROR: cell {stem}, {pinned.resolve()}: {exc}; "
                                 "run aborted without publication")
                else:
                    invocations = cell_selector.group_for_invocation(cells_group)
                    part_paths = []
                    stdout_parts, stderr_parts = [], []
                    collected_samples = []
                    first_bad = None
                    combined_pin_error = None
                    used_any_aperf = False
                    for index, invocation in enumerate(invocations):
                        part_csv = run_dir / f".{stem}.part{index}.csv"
                        part_paths.append(part_csv)
                        run_env = collector_env_for_threads(
                            {**env, 'PINNED_CSV': str(part_csv)}, collector_cfg, t)
                        invocation_sampler = (
                            frequency.Sampler(parse_cpu_list(measured_spec), observer=observer["cpus"],
                                              **sampler_options) if is_pinned else None)
                        if invocation_sampler is not None:
                            sampling_interval = invocation_sampler.interval
                        try:
                            part = frequency.run_pinned(
                                [str(pinned), measured_spec, "--", *cmd_prefix, "run", *harness_args,
                                 "--threads", str(t),
                                 "--n", ",".join(invocation["shapes"]),
                                 "--batch", str(invocation["batch"]),
                                 "--dtype", ",".join(invocation["dtypes"]),
                                 "--family", ",".join(invocation["families"]),
                                 "--regime", population["regime"],
                                 "--rows", ",".join(engines),
                                 "--reps", str(args.reps), "--prime-ms", str(args.prime_ms),
                                 *(['--statistic', 'median', '--rotate-rows', str(rep % len(engines))]
                                   if v2 else []),
                                 "--csv", str(part_csv)],
                                sampler=invocation_sampler, env=run_env, capture_output=True, text=True)
                        except RuntimeError as exc:
                            sys.exit(f"ERROR: cell {stem}, {pinned.resolve()}: {exc}; "
                                     "boundary evidence is invalid, run aborted without publication")
                        except OSError as exc:
                            sys.exit(f"ERROR: cell {stem}, {pinned.resolve()}: {exc}; "
                                     "run aborted without publication")
                        if invocation_sampler is not None:
                            collected_samples.extend(invocation_sampler.samples)
                            if invocation_sampler.pin_error and combined_pin_error is None:
                                combined_pin_error = invocation_sampler.pin_error
                            if getattr(invocation_sampler, "used_aperf_mperf", False):
                                used_any_aperf = True
                            sampler = invocation_sampler
                        stdout_parts.append(part.stdout or "")
                        stderr_parts.append(part.stderr or "")
                        if (on_post_measure_discard is not None and part.returncode == 75 and
                                any(line.startswith("pinned.sh: cpus ") and " busy after run (" in line
                                    for line in (part.stderr or "").splitlines())):
                            on_post_measure_discard()
                        if part.returncode != 0 and first_bad is None:
                            first_bad = part
                    if sampler is not None:
                        sampler.samples = collected_samples
                        sampler.pin_error = combined_pin_error
                        sampler.used_aperf_mperf = used_any_aperf
                    r = subprocess.CompletedProcess(
                        first_bad.args if first_bad is not None else [],
                        first_bad.returncode if first_bad is not None else 0,
                        "".join(stdout_parts), "".join(stderr_parts))
                    if r.returncode == 0:
                        final_csv = run_dir / f"{stem}.csv"
                        _merge_csv_parts(part_paths, final_csv, cells_group)
                        _consolidate_sidecars(part_paths, final_csv)
                    else:
                        for part_path in part_paths:
                            try:
                                part_path.unlink()
                            except FileNotFoundError:
                                pass
                        _drop_sidecars(part_paths)
                cell_frequency = frequency.summarise(sampler.samples) if sampler else None
                sample_file = run_dir / f"{stem}.freq.csv"
                if sampler:
                    frequency.write_samples(sample_file, sampler.samples, mode=args.mode)
                if is_pinned:
                    row = frequency_rows.setdefault(str(t), {
                        "cpus": measured_spec,
                        "observer_cpus": format_cpu_list(observer["cpus"]) or None,
                        "observer_source": observer["source"],
                        "unobserved": not observer["cpus"],
                        "min_freq_khz": profile.get("min_freq_khz"),
                        "samples": [],
                        "cell_measurements": [],
                        "pinned_script": pinned_identity,
                        "cells": 0,
                        "_samples": [],
                        "_pin_error": False,
                    })
                    pin_error = sampler.pin_error if sampler else None
                    if pin_error and not row["_pin_error"]:
                        row["observer_source"] += (f"; the sampling thread could not be pinned: "
                                                   f"{pin_error}")
                        row["_pin_error"] = True
                (run_dir / f"{stem}.guard").write_text(r.stderr)
                guards.append(f"{stem}.guard")
                if on_row is not None:
                    cell_csv = run_dir / f"{stem}.csv"
                    if cell_csv.is_file():
                        with cell_csv.open(newline="") as handle:
                            if any(row.get("status", "ok") == "ok" for row in csv.DictReader(handle)):
                                on_row()
                if r.returncode in (74, 75):
                    # 74: guard/host/allocation refusal; 75: no valid idle run obtained.
                    # Both are guard verdicts, not a single failed cell — fail closed.
                    sys.exit(f"ERROR: run refused (exit {r.returncode}) for {population['regime']} "
                             f"{t}T (repeat {rep}): {r.stderr[-2000:]}")
                if r.returncode != 0:
                    # One failed cell must not cost the run (#163): archive, record, go on. No retry.
                    record = failed_cell(stem, population["regime"], t, rep, r, run_dir)
                    if sample_file.exists():
                        sample_file.replace(run_dir / record["archive"] / sample_file.name)
                    failed_cells.append(record)
                    print(f"WARNING: cell {stem} FAILED (status {record['status']}, {record['kind']}"
                          f"{', ' + record['signal_name'] if 'signal_name' in record else ''}); archived at "
                          f"{record['archive']}; continuing with the next cell", file=sys.stderr)
                    if quiet_session is not None and quiet_session.enable_ram:
                        quiet_session.check_budget()
                    continue
                if not (run_dir / f"{stem}.csv").exists():
                    sys.exit(f"ERROR: no CSV produced for {population['regime']} {t}T")
                csvs.append(str(run_dir / f"{stem}.csv"))
                cell_csvs.setdefault(t, []).append(run_dir / f"{stem}.csv")
                if is_pinned:
                    row["cells"] += 1
                    row["samples"].append(sample_file.name)
                    row["_samples"].extend(sampler.samples)
                    all_frequency_samples.extend(sampler.samples)
                    if sampler and getattr(sampler, "used_aperf_mperf", False):
                        used_aperf_mperf = True
                    status, problems = frequency.guard(row["min_freq_khz"], cell_frequency, cells=1)
                    cell_below_count = frequency.below_floor_count(sampler.samples, row["min_freq_khz"])
                    cell_below_flag = status == "below_min_freq"
                    row["cell_measurements"].append({"sample_file": sample_file.name,
                                                     "cell": stem,
                                                     "round": rep,
                                                     **cell_frequency,
                                                     "freq_khz_samples": frequency.sample_minima(sampler.samples),
                                                     "frequency_below_floor": cell_below_flag,
                                                     "below_floor_count": cell_below_count,
                                                     "status": status, "problems": problems})
                    if cell_below_flag and cell_frequency and cell_frequency.get("freq_khz") is not None:
                        below_floor_cells.append({
                            "cell": stem,
                            "round": rep,
                            "threads": t,
                            "min_freq_khz": row["min_freq_khz"],
                            "below_floor_count": cell_below_count,
                            "sample_count": cell_frequency["sample_count"],
                            "freq_khz": dict(cell_frequency["freq_khz"]),
                        })
                    cell_csv = run_dir / f"{stem}.csv"
                    # `frequency.wanted_columns` is the same declaration `annotate_csv` reads, so
                    # the two cannot drift. A skip is collected and reported once (below): a
                    # systematic problem would otherwise print one warning per cell.
                    if (args.mode or frequency.wanted_columns(row_sample_columns)) and not (
                            frequency.annotate_csv(cell_csv, cell_frequency, row_sample_columns, mode=args.mode)):
                        if args.mode:
                            sys.exit(f'ERROR: cannot mark diagnostic CSV {cell_csv.name}')
                        unannotated_csvs.append(cell_csv.name)
                if quiet_session is not None and quiet_session.enable_ram:
                    quiet_session.check_budget()
        moved = sources_moved()
        if moved:
            warn_unannotated()
            for source, why in moved:
                print(f'ERROR: recording stopped after process set {rep}: {source}: {why}',
                      file=sys.stderr)
            sys.exit(1)

    # A skipped annotation keeps the cell (an unannotated CSV is still a measurement), but it is
    # said once and names every CSV that got no declared columns; the count is of those distinct
    # names. On an abort the same warning is printed inside the loop, before the abort that
    # `sources_moved()` triggers, and this call is never reached, so the message is not printed
    # twice.
    warn_unannotated()

    # The bound (#163): one failed cell is a hole, recorded and carried on the page; when *every*
    # timing cell of the run failed there is nothing to publish and the cause is the build or the
    # environment, not a cell, so the run stops here with the archives kept.
    if selected_cells is not None:
        cells_total = args.aa * sum(
            1
            for population in covered
            for t in threads
            if any(str(c["threads"]) == str(t) for c in _cells_for_population(selected_cells, population))
        )
    else:
        cells_total = args.aa * sum(
            len([t for t in pop_threads(population) if t in threads])
            for population in covered)
    if failed_cells and len(failed_cells) == cells_total:
        sys.exit(f"ERROR: all {cells_total} timing cell(s) failed; that is a build or environment "
                 f"problem, not one bad cell, so nothing is recorded. Archives: "
                 + ", ".join(c["archive"] for c in failed_cells))
    if rehearsing:
        if failed_cells:
            sys.exit("ERROR: timing cell(s) failed: " + "; ".join(
                f"{c['cell']} (status {c['status']}), archived in {c['archive']}" for c in failed_cells))
        rehearsal["step"] = "manifest"
    # The CPU set each row was actually given, read back from the measured processes and judged
    # against the declaration (#172). Only a campaign that asks for it (`measured.require_allocation`)
    # and only a pinned profile: an unpinned one declares no set to compare with.
    allocation_record = None
    if is_pinned and d.measured.get("require_allocation"):
        numa = hostinfo.numa_layout()
        allocation_record = allocation.judge(
            cpu_sets, {t: [allocation.read_sidecar(c) for c in paths] for t, paths in cell_csvs.items()},
            (numa or {}).get("cpulists"), profile.get("placement", "allocated"))
        if not allocation_record["ok"]:
            print("ERROR: the CPU set the measured processes were given is not the one the rows "
                  "declare; the run is recorded with the finding and will not be published:\n  "
                  + "\n  ".join(allocation.problems_of(allocation_record)), file=sys.stderr)
    # The per-row clock and temperature record (#119, #153). A sample below the profile's
    # optional `min_freq_khz` is recorded (`frequency_below_floor: true`, min/median, offending
    # cells and rounds, and one stderr WARNING line) without failing the cell, affecting exit
    # code or `accepted`, or blocking `--dest` copy / publication. Only missing evidence
    # (`unmeasured`) still fails closed.
    frequency_record = None
    quiet_frequency = None
    if is_pinned and sampling_interval is not None:
        rows = {}
        for key, row in frequency_rows.items():
            samples = row.pop("_samples")
            row.pop("_pin_error", None)
            stats = frequency.summarise(samples)
            row.update(stats)
            cells = row["cell_measurements"]
            row["status"], row["problems"] = frequency.cell_verdict(cells)
            row["frequency_below_floor"] = frequency.row_has_below_floor(row)
            row["below_floor_count"] = sum(cell.get("below_floor_count", 0) for cell in cells)
            rows[key] = row
        overall_stats = frequency.summarise(all_frequency_samples)
        has_unmeasured = any(frequency.row_has_unmeasured(row) for row in rows.values())
        has_below_floor = bool(below_floor_cells)
        total_below_floor_count = sum(entry["below_floor_count"] for entry in below_floor_cells)
        sampling_source = frequency.SOURCE_APERF_MPERF if used_aperf_mperf else frequency.SOURCE
        frequency_record = {
            "interval_s": sampling_interval,
            "source": sampling_source,
            "ok": not has_unmeasured,
            "frequency_below_floor": has_below_floor,
            "below_floor_count": total_below_floor_count,
            "min_freq_khz": profile.get("min_freq_khz"),
            "freq_khz": overall_stats["freq_khz"],
            "below_floor_cells": below_floor_cells,
            "rows": rows,
        }
        quiet_frequency = {
            "frequency_below_floor": has_below_floor,
            "below_floor_count": total_below_floor_count,
            "min_freq_khz": profile.get("min_freq_khz"),
            "freq_khz": overall_stats["freq_khz"],
            "source": sampling_source,
            "sample_count": overall_stats["sample_count"],
            "below_floor_cells": below_floor_cells,
        }
        # A rehearsal cell is shorter than the sampling interval, so "unmeasured" says nothing there.
        if has_unmeasured and not rehearsing:
            details = [
                problem
                for row in rows.values()
                if frequency.row_has_unmeasured(row)
                for problem in row["problems"]
            ]
            if all(row["sample_count"] == 0 for row in rows.values()):
                print("ERROR: no measurement produced: every cell is unmeasured", file=sys.stderr)
            print("ERROR: frequency evidence is missing (unmeasured); the run is "
                  "recorded with the finding and will not be published:\n  "
                  + "\n  ".join(details), file=sys.stderr)
        if has_below_floor:
            overall_freq = overall_stats["freq_khz"] or {}
            offending = ", ".join(
                f"{entry['cell']} (round {entry['round']}: "
                f"{entry['below_floor_count']}/{entry['sample_count']} below, "
                f"min {entry['freq_khz']['min']} kHz)"
                for entry in below_floor_cells
            )
            print(
                f"WARNING: sampled CPU frequency fell below floor {profile.get('min_freq_khz')} kHz "
                f"{total_below_floor_count} time(s) "
                f"(min={overall_freq.get('min')} kHz, median={overall_freq.get('median')} kHz; "
                f"offending: {offending}); recorded without failing the run",
                file=sys.stderr,
            )
    skipped = skipped_of(csvs)
    recorded = []
    for population in covered:
        entry = dict(population)
        if skipped.get(population["regime"]):
            entry["skipped"] = sorted(skipped[population["regime"]])
        recorded.append(entry)

    if v2:
        if hashlib.sha256(binary.read_bytes()).hexdigest() != binary_sha256:
            sys.exit('ERROR: measured binary changed during recording')
        for source, commit in sources:
            if source_changed(source, commit, d):
                sys.exit(f'ERROR: measured source changed during recording: {source}')
    collector_record = ({
        "name": collector_name,
        "command": list(collector_cfg["command"]),
        **({"env": dict(collector_cfg["env"])} if collector_cfg.get("env") else {}),
        **({"skipped_families": dict(collector_cfg["skipped_families"])}
           if collector_cfg.get("skipped_families") else {}),
    } if collector_name is not None else None)
    threads_note = (
        f"ambient vendor_env variables were removed and the external collector {collector_name!r}'s "
        f"declared per-row thread environment was applied for each budget"
        if collector_name is not None else
        "the vendor's budget is set by the harness from the row's thread count and "
        "read back before each measurement; these variables were removed from the "
        "measured process's environment so it cannot inherit a different one"
    )
    quiet_record = None
    if quiet_session is not None:
        quiet_session.restore_services()
        if quiet_session.enable_ram:
            quiet_session.check_budget()
        external_services = None
        if outer_services:
            outer_state = os.environ.get("CAMPAIGN_QUIET_OUTER_STATE")
            if outer_state and pathlib.Path(outer_state).is_file():
                external_services = json.loads(pathlib.Path(outer_state).read_text())
        try:
            copied_label = dest_run_dir.relative_to(d.root).as_posix()
        except ValueError:
            copied_label = str(dest_run_dir)
        quiet_record = quiet_session.build_record(
            copied_to=copied_label if quiet_session.enable_ram else None,
            cleaned=False if quiet_session.enable_ram else True,
            external_services=external_services,
            services_requested=manage_services or outer_services,
            accepted=False if outer_services else quiet_session.restored_ok(),
            cell_exit_code=0,
            cell_outcome=(
                None if outer_services
                else ("accepted" if quiet_session.restored_ok() else "failed")
            ),
            frequency=quiet_frequency,
        )
        if not quiet_record["restored_ok"] and not outer_services:
            print("ERROR: quiet-cell user service restoration could not be verified; "
                  "the run is recorded with the finding and will not be published",
                  file=sys.stderr)

    manifest = {
        "schema_version": 1,
        "target_profile": args.profile,
        "suite_id": args.suite_id,
        "suite_file": f"{d.data['suites_dir']}/{args.suite_id}.yaml",
        "suite_sha256": hashlib.sha256(d.suite_path(args.suite_id).read_bytes()).hexdigest(),
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        "command": " ".join(sys.argv),
        "measured_toolkit_commit": measuring_commit,
        **({"rehearsal": rehearsal_record} if rehearsal_record else {}),
        "library": {
            "url": d.measured["url"],
            "commit": rev,
            "dirty": dirty,
            "features": [f for f in pin[pin_env["features"]].split(",") if f],
            "measured_path": pin[pin_env["dir"]],
            "version": (pin.get(pin_env["version"]) if pin_env.get("version") else None) or None,
        },
        **({"upstream": upstream_block} if upstream_block else {}),
        **({"vendor": vendor_record} if vendor_record else {}),
        **({"collector": collector_record} if collector_record else {}),
        "harness": harness,
        # What the harness read from the environment that decides what it measures (a layout
        # filter, say): without it a manifest describes a grid its command alone cannot reproduce.
        **({"harness_env": {name: env.get(name) for name in d.recorded_env}} if d.recorded_env else {}),
        **({"local_commits_allowed": True} if args.allow_local_commits else {}),
        **({"pre_release": True} if args.pre_release else {}),
        **({"mode": args.mode} if args.mode else {}),
        **({"diagnostic_only": True} if diagnostic_only else {}),
        **({'toolkit': toolkit,
            'binary': {'path': str(binary), 'sha256': binary_sha256}} if v2 else {}),
        # Under v2 this is the timing_evidence successful-verification census; under v1 it is
        # recorded only for cross-arm runs (this arm's verify-*.csv diagnostics) and is not a v2 census.
        **({'verification_files': verification_files} if verification_files else {}),
        "host": host_info(args.profile, profiles),
        "build": {"toolchain": hostinfo.toolchain()},
        "threads": {
            "counts": threads,
            "cpu_sets": cpu_sets,
            "pinned": is_pinned,
            **({"allocation": allocation_record} if allocation_record else {}),
            **({"frequency": frequency_record} if frequency_record else {}),
            **({"observer": observer_record} if observer_record else {}),
            "env": {k: os.environ.get(k) for k in d.vendor_env},
            "note": threads_note,
        },
        "timing_policy": {
            "version": 2 if v2 else 1,
            "minimum_untimed_priming_ms": args.prime_ms,
            "statistic": "median" if v2 else "best",
            **({'row_rotation_step': 1} if v2 else {}),
            "repetitions": args.reps,
            "notes": ("descriptive process medians under a rotating engine-order schedule; "
                      "raw samples and the verification census are retained" if v2 else
                      "priming is time-based, not a call count: after an idle gate this host "
                      "reads low for the first second or two of sustained work"),
        },
        # Off a pinned profile the protocol script runs the command unpinned and ungated, so no
        # idle policy is recorded as if it had applied.
        "guards": {
            **({"idle_window_seconds": int(os.environ.get("PINNED_IDLE_SECONDS", 3)),
                "max_busy_percent": round(float(os.environ.get("PINNED_MAX_BUSY", 0.05)) * 100, 3),
                "attempts": int(os.environ.get("PINNED_RETRIES", 3))} if is_pinned else {}),
            "sibling_aware": True if is_pinned else None,
            "logs": sorted(set(guards)),
        },
        "providers": providers_for(engines, identity,
                                   lock_providers(pathlib.Path(pin[pin_env["dir"]]) / "Cargo.lock"),
                                   external),
        **({"verification": {
            **({
                "grid": recorded_verify_grid,
                **({"threads": int(verify_budget)} if verify_budget is not None else {}),
                "populations": verified_n,
                "timed_only": sorted({str(n) for population in covered for n in population["n"]}
                                     - {str(n) for v in verified_n for n in v["shapes"]},
                                     key=lambda v: [int(x) if x.isdigit() else 0 for x in v.split("x")]),
                "status": "clean",
            } if recorded_verify_grid else {}),
            **(cross_verification or {}),
        }} if (recorded_verify_grid or cross_verification) else {}),
        "invalidated_by": suite.get("invalidated_by", d.default_invalidated_by),
        "result_files": [pathlib.Path(c).name for c in csvs],
        **({"failed_cells": failed_cells} if failed_cells else {}),
        **({"quiet_cell": quiet_record} if quiet_record is not None else {}),
        "run_spec": {
            "populations": recorded,
            "dtypes": dtypes,
            **({"order": order} if "order" in spec else {}),
            "engines": engines,
            "aa": args.aa,
            **({"cells": cell_selector.selected_record_cells(selected_cells)}
               if selected_cells is not None else {}),
            "covers_declared_suite": (threads == declared_threads
                                      and dtypes == spec["dtypes"]
                                      and order == spec.get("order", [])
                                      and covers_declared_engines(engines, suite, arm, collector_name)
                                      and same_populations(covered, declared)
                                      and (selector_full if selected_cells is not None else True)),
        },
    }

    if quiet_record is not None:
        quiet_cell.write_sidecar(run_dir, quiet_record)
    manifest_path = run_dir / "run.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False))
    if quiet_session is not None and quiet_session.enable_ram:
        quiet_session.check_budget()
        quiet_record["ram_stage"]["peak_bytes"] = quiet_session.peak_bytes
        manifest["quiet_cell"] = quiet_record
        quiet_cell.write_sidecar(run_dir, quiet_record)
        manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False))
        quiet_session.copy_to(dest_run_dir, label=quiet_record["ram_stage"]["copied_to"])
        quiet_session.cleanup_ram()
        if ram_active is not None:
            ram_active[0] = False
        run_dir = dest_run_dir
        manifest_path = run_dir / "run.yaml"
        # Persist the verified post-cleanup `cleaned` state into the final destination files.
        quiet_record["ram_stage"]["cleaned"] = quiet_session.cleaned
        manifest["quiet_cell"] = quiet_record
        quiet_cell.write_sidecar(run_dir, quiet_record)
        manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False))
    defer_outer_publish = bool(
        quiet_session is not None
        and outer_services
        and os.environ.get("CAMPAIGN_QUIET_RUN_DIRS_FILE")
    )
    want_publish = not (args.no_publish or args.allow_local_commits or args.mode)
    if quiet_session is not None and os.environ.get("CAMPAIGN_QUIET_RUN_DIRS_FILE"):
        with open(os.environ["CAMPAIGN_QUIET_RUN_DIRS_FILE"], "a") as handle:
            publish_flag = "1" if (defer_outer_publish and want_publish) else "0"
            handle.write(f"{d.root}\t{dest_run_dir}\t{publish_flag}\n")

    def finish(code):
        # This arm's own status, for the outer wrapper: the job's status may be another arm's.
        registry = os.environ.get("CAMPAIGN_QUIET_RUN_DIRS_FILE")
        if quiet_session is not None and registry:
            with open(f"{registry}.rc", "a") as handle:
                handle.write(f"{dest_run_dir}\t{code}\n")
        lock.close()
        return code

    if rehearsing:
        problems = ([p for p in run_state.publication_problems(manifest) if "allocation" in p])
        try:
            run_state.accept_artifacts(run_dir, d.root, publish=False, pre_release=args.pre_release,
                                       problems=problems, rehearsal=True)
        except run_state.NotAccepted as exc:
            rehearsal["step"] = "allocation" if exc.step == "publication" else exc.step
            sys.exit(f"ERROR: {exc.error}")
        lock.close()
        return 0
    # The timing is complete: from here on a refusal is "measured, not accepted", never a failed run.
    publish = want_publish and not defer_outer_publish
    try:
        run_state.accept_artifacts(run_dir, d.root, publish=publish, pre_release=args.pre_release,
                                   problems=run_state.publication_problems(manifest, outer_services=outer_services))
    except run_state.NotAccepted as exc:
        if not run_state.timing_complete(manifest):
            # A hole in the grid: not a complete measurement, so no state that would block a retry.
            print(run_state.incomplete_message(run_dir, manifest, exc.step, exc.error), file=sys.stderr)
            return finish(1)
        run_state.write_state(run_dir, run_state.state_record(manifest, publish=want_publish, step=exc.step,
                                                             error=exc.error))
        print(run_state.not_accepted_message(run_dir, d.root, exc.step, exc.error), file=sys.stderr)
        return finish(run_state.EXIT_MEASURED_NOT_ACCEPTED)
    return finish(0)


if __name__ == "__main__":
    sys.exit(main())
