#!/usr/bin/env python3
"""Pick idle CPUs inside one L3 domain, or check that given CPUs are idle.

Adapted from `tensor4all/tprims-rs` `benchmarks/scripts/idle_cpus.py`
(MIT, Copyright (c) 2026 Lukas Devos and tensor4all contributors). The one
deliberate difference is in `check`: it expands the given CPUs with their SMT
siblings, because a busy sibling contends with the physical core that is being
measured. Upstream checked only the listed logical CPUs.

PERFORMANCE_TIPS.md (Performance-Sensitive Tests And Benchmarks) requires the
measured process to be pinned to cores of one L3 domain that are idle
immediately before and after each measurement; "idle" is a `/proc/stat` busy
fraction over a few seconds. This script implements that observation on
Linux with the standard library only.

    idle_cpus.py pick N [--seconds S] [--max-busy F]   # prints e.g. 8,9,10,11
    idle_cpus.py check CPUS [--seconds S] [--max-busy F] [--profile P] [--dry-run]
    idle_cpus.py check CPUS --phase post [--slurm-job-id ID] [--pid-tree-root PID] [--record-json FILE]
    idle_cpus.py resolve (CPUS | --profile P --threads N) [--json]
    idle_cpus.py validate-record FILE

`pick` exits 2 when no L3 domain has N idle CPUs; `check` exits 1 when a CPU
or one of its siblings is busy. Both exit 3 off Linux (CPU affinity is
Linux-only): record that pinning was unavailable instead.

A `check --phase post` window that is busy after our measured command exits is
judged against Slurm accounting/queue state first (a neighbour job overlapping
the window is `post=excluded`, carrying its job id and our own PID-tree CPU over
the window); overlap with our own job/load or an unidentifiable neighbour stays
`post=failed` (exit 1). A bare `excluded` record without a neighbour job id is
refused.

SMT siblings and the observer's CPUs are never hard-coded. They come from the
hardware profile when one is given (`--profile NAME`, resolved from the toolkit's
`campaign_toolkit/profiles/`, or a YAML path): `smt.sibling_offset` says CPU n's
siblings are n+offset, n+2*offset..., and a thread row's `observer` is the CPU set
to keep the rest of the machine on. Without a profile they come from the live
topology (`thread_siblings_list`, `cache/index3/shared_cpu_list`): the observer
is every CPU outside the L3 domains the measured CPUs touch. `check --profile`
also compares the profile's siblings with the live ones where the host exposes
them and exits 4 on a difference. `resolve` and `check --dry-run` only print what
would be measured, checked and left to the observer, and read neither /proc/stat
nor anything that needs Linux.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

DEFAULT_SECONDS = 3.0
DEFAULT_MAX_BUSY = 0.05


def parse_cpu_list(text: str) -> list[int]:
    """`0-3,8,10-11` -> [0, 1, 2, 3, 8, 10, 11]."""
    cpus: list[int] = []
    for part in text.strip().split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-")
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(part))
    return cpus


def read_times(root: Path) -> dict[int, tuple[int, int]]:
    """Per-CPU (busy, total) jiffies from `proc/stat`."""
    out: dict[int, tuple[int, int]] = {}
    for line in (root / "proc/stat").read_text().splitlines():
        head, *fields = line.split()
        if not head.startswith("cpu") or head == "cpu":
            continue
        v = [int(x) for x in fields]
        idle = v[3] + (v[4] if len(v) > 4 else 0)  # idle + iowait
        total = sum(v[:8])  # guest time is already inside user/nice
        out[int(head[3:])] = (total - idle, total)
    return out


def busy_fractions(root: Path, seconds: float, sleep=time.sleep) -> dict[int, float]:
    a = read_times(root)
    sleep(seconds)
    b = read_times(root)
    frac: dict[int, float] = {}
    for cpu, (busy1, tot1) in b.items():
        busy0, tot0 = a.get(cpu, (busy1, tot1))
        dt = tot1 - tot0
        frac[cpu] = (busy1 - busy0) / dt if dt > 0 else 0.0
    return frac


TERMINAL_STATES = {
    "COMPLETED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL",
    "PREEMPTED", "BOOT_FAIL", "DEADLINE",
}


def parse_pid_stat(text: str) -> tuple[int, int]:
    """`/proc/<pid>/stat` -> (ppid, cpu ticks of the process plus waited-for children)."""
    after = text.rsplit(")", 1)[1].split()
    ppid = int(after[1])
    utime = int(after[11])
    stime = int(after[12])
    cutime = int(after[13]) if len(after) > 13 else 0
    cstime = int(after[14]) if len(after) > 14 else 0
    return ppid, utime + stime + cutime + cstime


def read_pid_tree_cpu(root: Path, root_pid: int) -> int:
    """CPU ticks consumed so far by `root_pid` and every descendant under `root/proc`."""
    proc_dir = root / "proc"
    if not proc_dir.is_dir():
        return 0
    procs: dict[int, tuple[int, int]] = {}
    for entry in proc_dir.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            procs[int(entry.name)] = parse_pid_stat((entry / "stat").read_text())
        except (OSError, ValueError, IndexError):
            continue
    if root_pid not in procs:
        return 0
    children: dict[int, list[int]] = {}
    for pid, (ppid, _ticks) in procs.items():
        children.setdefault(ppid, []).append(pid)
    total = 0
    seen: set[int] = set()
    stack = [root_pid]
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        total += procs[pid][1]
        stack.extend(children.get(pid, []))
    return total


def parse_timestamp(value) -> float | None:
    if value is None:
        return None
    value = str(value).strip()
    if not value or value.lower() in ("unknown", "n/a", "none", "not_set"):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        pass
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(value, fmt).timestamp()
        except ValueError:
            continue
    return None


def _run_command(cmd: str, args: list[str]) -> str:
    try:
        out = subprocess.run([cmd, *args], capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout if out.returncode == 0 else ""


def parse_jobs(text: str, source: str) -> dict[str, dict]:
    """Parse `JobID|User|State|Start|End` lines from sacct/squeue into one job map."""
    jobs: dict[str, dict] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 5:
            continue
        jid, user, state, start, end = parts[:5]
        base = jid.split(".")[0]
        if not base or base.lower() in ("jobid", "jobidraw"):
            continue
        # A line without an owner or state is not an identifiable job.
        if not user or not state:
            continue
        jobs[base] = {
            "job_id": base,
            "user": user,
            "state": state,
            "start": parse_timestamp(start),
            "end": parse_timestamp(end),
            "source": source,
        }
    return jobs


def read_slurm_jobs(squeue_cmd: str, sacct_cmd: str) -> dict[str, dict]:
    jobs: dict[str, dict] = {}
    sacct_text = _run_command(sacct_cmd, ["-P", "-n", "-X", "-o", "JobID,User,State,Start,End"])
    jobs.update(parse_jobs(sacct_text, "sacct"))
    squeue_text = _run_command(squeue_cmd, ["-h", "-o", "%i|%u|%T|%S|%E"])
    jobs.update(parse_jobs(squeue_text, "squeue"))
    return jobs


def job_overlaps(job: dict, window_start: float, window_end: float) -> bool:
    state = job["state"].upper()
    start = job["start"]
    end = job["end"]
    if start is None:
        if state in TERMINAL_STATES or state.startswith("CANCELLED"):
            return False
        start = float("-inf")
    if end is None:
        if state in TERMINAL_STATES or state.startswith("CANCELLED"):
            return False
        end = float("inf")
    return start <= window_end and end >= window_start


def find_overlap(jobs: dict[str, dict], own_job_id: str | None,
                 window_start: float, window_end: float) -> tuple[list[dict], list[dict]]:
    """Return (own overlapping jobs, neighbour overlapping jobs)."""
    overlapping = [j for j in jobs.values() if job_overlaps(j, window_start, window_end)]
    own_id = str(own_job_id or "").strip()
    if not own_id:
        # Without our own job id, an overlapping job cannot be proven to be a neighbour.
        return overlapping, []
    own = [j for j in overlapping if j["job_id"] == own_id]
    neighbours = [j for j in overlapping if j["job_id"] != own_id]
    neighbours.sort(key=lambda j: (j["start"] if j["start"] is not None else float("inf"), j["job_id"]))
    return own, neighbours


def validate_record(record: dict) -> tuple[bool, str | None]:
    """Return (ok, reason); a bare excluded record without a neighbour id is refused."""
    rec = record
    if isinstance(record.get("post_window"), dict):
        rec = record["post_window"]
    post = rec.get("post", rec.get("verdict"))
    if post == "excluded":
        jid = rec.get("neighbour_job_id")
        if jid is None or str(jid).strip().lower() in ("", "none", "null"):
            return False, "bare excluded without neighbour_job_id"
        if "own_pid_tree_cpu_pct" not in rec:
            return False, "excluded record missing own_pid_tree_cpu_pct"
    return True, None


def write_post_record(path: str, record: dict) -> None:
    if not path:
        return
    p = Path(path)
    if p.exists():
        try:
            data = json.loads(p.read_text())
        except (OSError, ValueError):
            data = {}
        if not isinstance(data, dict):
            data = {}
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {}
    data["post"] = record["post"]
    data["post_window"] = record
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(p)


def _post_line(worst_cpu, worst_busy: float, max_busy: float, record: dict) -> str:
    line = (f"idle_check(post): worst_cpu={worst_cpu} worst_busy_pct={worst_busy:.2f}% "
            f"limit={max_busy:.2f}% post={record['post']}")
    if record["post"] == "excluded":
        line += (f" neighbour_job_id={record['neighbour_job_id']}"
                 f" neighbour_user={record['neighbour_user']}"
                 f" neighbour_state={record['neighbour_state']}"
                 f" own_pid_tree_cpu_pct={record['own_pid_tree_cpu_pct']:.2f}%")
    elif record.get("reason"):
        line += f" reason={record['reason']} own_pid_tree_cpu_pct={record['own_pid_tree_cpu_pct']:.2f}%"
    else:
        line += f" own_pid_tree_cpu_pct={record['own_pid_tree_cpu_pct']:.2f}%"
    return line


def _post_check(a, root: Path, sleep, clock, out) -> int:
    requested = parse_cpu_list(a.arg)
    profile = load_profile(a.profile) if a.profile else None
    if profile is not None:
        disagree = profile_disagrees(root, profile, requested)
        if disagree:
            print("idle_cpus: the profile's SMT siblings differ from this host's:\n  " + "\n  ".join(disagree),
                  file=sys.stderr)
            return 4
    cpus = with_siblings(root, requested, profile)
    root_pid = a.pid_tree_root if a.pid_tree_root > 0 else os.getppid()

    t0 = clock()
    stat0 = read_times(root)
    own0 = read_pid_tree_cpu(root, root_pid)
    sleep(a.seconds)
    t1 = clock()
    stat1 = read_times(root)
    own1 = read_pid_tree_cpu(root, root_pid)

    frac: dict[int, float] = {}
    for c in cpus:
        if c not in stat1:
            frac[c] = 1.0
        else:
            busy1, tot1 = stat1[c]
            busy0, tot0 = stat0.get(c, (busy1, tot1))
            dt = tot1 - tot0
            frac[c] = (busy1 - busy0) / dt if dt > 0 else 0.0
    worst_cpu, worst_busy = None, -1.0
    for c in cpus:
        mark = "" if c in requested else " (sibling)"
        print(f"cpu{c} busy={frac.get(c, 1.0):.3f}{mark}", file=out)
        if frac.get(c, 1.0) > worst_busy:
            worst_busy, worst_cpu = frac[c], c
    if worst_cpu is None:
        worst_busy = 0.0

    window_secs = a.seconds if a.seconds > 0 else max(t1 - t0, 1e-9)
    try:
        clk_tck = os.sysconf("SC_CLK_TCK")
    except (ValueError, OSError):
        clk_tck = 100
    own_ticks = max(0, own1 - own0)
    own_pct = own_ticks / clk_tck / window_secs * 100.0
    record = {
        "post": "ok",
        "worst_cpu": worst_cpu,
        "worst_busy_pct": round(worst_busy * 100.0, 4),
        "limit_pct": round(a.max_busy * 100.0, 4),
        "window_seconds": a.seconds,
        "own_pid_tree_cpu_pct": round(own_pct, 4),
        "neighbour_job_id": None,
        "neighbour_user": None,
        "neighbour_state": None,
        "reason": None,
    }
    if worst_busy > a.max_busy:
        # Neighbour lookup first (cheap, definitive), then our own PID-tree CPU over
        # the same window.
        jobs = read_slurm_jobs(a.squeue_cmd, a.sacct_cmd)
        own_jobs, neighbours = find_overlap(jobs, a.slurm_job_id, t0, t1)
        own_pct = own_ticks / clk_tck / window_secs * 100.0
        record["own_pid_tree_cpu_pct"] = round(own_pct, 4)
        if own_jobs:
            record["post"] = "failed"
            record["reason"] = "own_cell_overlap"
        elif own_pct / 100.0 > a.max_busy:
            record["post"] = "failed"
            record["reason"] = "own_cell_overlap"
        elif not neighbours:
            record["post"] = "failed"
            record["reason"] = "neighbour_unidentified"
        else:
            neighbour = neighbours[0]
            record["post"] = "excluded"
            record["neighbour_job_id"] = neighbour["job_id"]
            record["neighbour_user"] = neighbour["user"]
            record["neighbour_state"] = neighbour["state"]
    ok, reason = validate_record(record)
    if not ok:
        record["post"] = "failed"
        record["reason"] = reason
    print(_post_line(worst_cpu, worst_busy * 100.0, a.max_busy * 100.0, record), file=out)
    write_post_record(a.record_json, record)
    if record["post"] == "failed":
        print(f"idle_cpus: busy CPUs {sorted(c for c in cpus if frac.get(c, 1.0) > a.max_busy)}", file=sys.stderr)
        return 1
    return 0


def l3_domains(root: Path, cpus: list[int]) -> list[list[int]]:
    """Distinct L3 domains (cache index3 shared_cpu_list), lowest CPU first."""
    seen: dict[tuple[int, ...], None] = {}
    for cpu in cpus:
        p = root / f"sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list"
        dom = tuple(parse_cpu_list(p.read_text())) if p.exists() else (cpu,)
        seen.setdefault(dom, None)
    return sorted((list(d) for d in seen), key=lambda d: d[0])


def format_cpu_list(cpus) -> str:
    """[0, 1, 2, 3, 12] -> `0-3,12`."""
    out: list[list[int]] = []
    for cpu in sorted(set(cpus)):
        if out and cpu == out[-1][1] + 1:
            out[-1][1] = cpu
        else:
            out.append([cpu, cpu])
    return ",".join(str(lo) if lo == hi else f"{lo}-{hi}" for lo, hi in out)


def find_profile(spec: str) -> Path:
    """A profile by YAML path, or by name from the toolkit's library."""
    if os.sep in spec or spec.endswith((".yaml", ".yml")):
        return Path(spec)
    dirs = [Path(d) for d in os.environ.get("IDLE_PROFILE_DIRS", "").split(os.pathsep) if d]
    dirs.append(Path(__file__).resolve().parent.parent.parent / "campaign_toolkit" / "profiles")
    try:
        from campaign_toolkit import descriptor
        dirs.append(descriptor.profiles_dir())
    except ImportError:
        pass
    for d in dirs:
        if (d / f"{spec}.yaml").exists():
            return d / f"{spec}.yaml"
    raise SystemExit(f"idle_cpus: no profile {spec!r} (looked in {', '.join(map(str, dirs))})")


def load_profile(spec: str) -> dict:
    try:
        import yaml
    except ImportError:
        raise SystemExit("idle_cpus: reading a profile needs pyyaml")
    return yaml.safe_load(find_profile(spec).read_text())


def profile_siblings(profile: dict, cpu: int) -> list[int]:
    """CPU `cpu` and its SMT siblings by the profile's `smt: {threads_per_core, sibling_offset}`."""
    smt = profile.get("smt")
    if not smt:
        return [cpu]
    offset = smt["sibling_offset"]
    return [cpu % offset + k * offset for k in range(smt["threads_per_core"])]


def profile_row(profile: dict, threads: int) -> dict:
    for row in profile.get("thread_rows") or []:
        if row["threads"] == threads:
            return row
    raise SystemExit(f"idle_cpus: profile {profile.get('name')!r} has no {threads}-thread row")


def online_cpus(root: Path) -> list[int]:
    p = root / "sys/devices/system/cpu/online"
    return parse_cpu_list(p.read_text()) if p.exists() else []


def live_observer(root: Path, measured: list[int]) -> list[int]:
    """Every online CPU outside the L3 domains (and SMT siblings) the measured CPUs touch."""
    touched: set[int] = set(with_siblings(root, measured))
    for dom in l3_domains(root, measured):
        touched.update(dom)
    return [c for c in online_cpus(root) if c not in touched]


def resolve(root: Path, cpus: list[int] | None = None, profile: dict | None = None,
            threads: int | None = None) -> dict:
    """What a pinned run measures, what its idle gate checks and where the observer belongs."""
    if profile is not None and threads is not None:
        row = profile_row(profile, threads)
        cpus = parse_cpu_list(row["measured"])
        observer = parse_cpu_list(row.get("observer", ""))
    elif profile is not None:
        observer = None
    else:
        observer = live_observer(root, cpus)
    checked = with_siblings(root, cpus, profile)
    if observer is None:
        observer = [c for c in range(profile["logical_cpus"]) if c not in checked]
    return {"measured": cpus, "siblings_checked": [c for c in checked if c not in cpus],
            "idle_gate": checked, "observer": observer,
            "source": f"profile {profile['name']}" if profile is not None else "live topology"}


def print_resolution(res: dict, out=sys.stdout) -> None:
    print(f"measured cpus:   {format_cpu_list(res['measured'])}", file=out)
    print(f"idle gate:       {format_cpu_list(res['idle_gate'])} "
          f"(SMT siblings checked: {format_cpu_list(res['siblings_checked']) or 'none'})", file=out)
    print(f"observer cpus:   {format_cpu_list(res['observer']) or '(none on this host)'}", file=out)
    print(f"derived from:    {res['source']}", file=out)


def siblings(root: Path, cpu: int) -> list[int]:
    """The hardware threads sharing `cpu`'s physical core, `cpu` itself included."""
    p = root / f"sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    return parse_cpu_list(p.read_text()) if p.exists() else [cpu]


def with_siblings(root: Path, cpus: list[int], profile: dict | None = None) -> list[int]:
    """`cpus` expanded with every sibling, so a busy sibling is not invisible.

    The siblings are the profile's when one is given, else the live topology's."""
    out: set[int] = set()
    for cpu in cpus:
        out.update(profile_siblings(profile, cpu) if profile is not None else siblings(root, cpu))
    return sorted(out)


def profile_disagrees(root: Path, profile: dict, cpus: list[int]) -> list[str]:
    """CPUs whose live siblings differ from the profile's (CPUs the host does not expose are skipped)."""
    bad = []
    for cpu in cpus:
        p = root / f"sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
        if p.exists() and sorted(parse_cpu_list(p.read_text())) != sorted(profile_siblings(profile, cpu)):
            bad.append(f"cpu{cpu}: profile {format_cpu_list(profile_siblings(profile, cpu))}, "
                       f"host {p.read_text().strip()}")
    return bad


def primary_threads(root: Path, cpus: list[int]) -> list[int]:
    """One hardware thread per physical core (the lowest sibling)."""
    keep = []
    for cpu in cpus:
        p = root / f"sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
        sib = parse_cpu_list(p.read_text()) if p.exists() else [cpu]
        if cpu == min(sib):
            keep.append(cpu)
    return keep


def pick(root: Path, n: int, frac: dict[int, float], max_busy: float) -> list[int] | None:
    """The first n idle primary CPUs of the L3 domain with the most idle ones."""
    best: list[int] | None = None
    for dom in l3_domains(root, sorted(frac)):
        idle = [c for c in primary_threads(root, dom) if frac.get(c, 1.0) <= max_busy]
        if len(idle) >= n and (best is None or len(idle) > len(best)):
            best = idle
    return None if best is None else best[:n]


def main(argv: list[str] | None = None, root: Path = Path("/"), sleep=time.sleep, clock=time.time) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pick", "check"):
        p = sub.add_parser(name)
        p.add_argument("arg", help="number of CPUs (pick) or a CPU list (check)")
        p.add_argument("--seconds", type=float, default=DEFAULT_SECONDS)
        p.add_argument("--max-busy", type=float, default=DEFAULT_MAX_BUSY)
        if name == "check":
            p.add_argument("--profile", help="take SMT siblings from this hardware profile, not the live topology")
            p.add_argument("--dry-run", action="store_true", help="only print what would be checked")
            p.add_argument("--phase", choices=("pre", "post"), default="pre")
            p.add_argument("--slurm-job-id", default=os.environ.get("SLURM_JOB_ID", ""))
            p.add_argument("--pid-tree-root", type=int, default=0)
            p.add_argument("--record-json", default="")
            p.add_argument("--squeue-cmd", default=os.environ.get("IDLE_SQUEUE_CMD", "squeue"))
            p.add_argument("--sacct-cmd", default=os.environ.get("IDLE_SACCT_CMD", "sacct"))
    v = sub.add_parser("validate-record", help="validate a post-window JSON record")
    v.add_argument("record_json")
    p = sub.add_parser("resolve", help="print the measured, checked and observer CPU sets without measuring")
    p.add_argument("arg", nargs="?", help="a CPU list (live topology, or the profile's siblings with --profile)")
    p.add_argument("--profile")
    p.add_argument("--threads", type=int, help="with --profile: the thread row to resolve")
    p.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "validate-record":
        try:
            record = json.loads(Path(a.record_json).read_text())
        except (OSError, ValueError) as exc:
            print(f"POST_RECORD_REFUSED: {exc}", file=sys.stderr)
            return 1
        ok, reason = validate_record(record)
        if not ok:
            print(f"POST_RECORD_REFUSED: {reason}", file=sys.stderr)
            return 1
        print("POST_RECORD_OK")
        return 0
    if a.cmd == "resolve":
        if a.arg is None and not (a.profile and a.threads):
            ap.error("resolve needs a CPU list, or --profile with --threads")
        profile = load_profile(a.profile) if a.profile else None
        res = resolve(root, parse_cpu_list(a.arg) if a.arg else None, profile, None if a.arg else a.threads)
        if a.json:
            print(json.dumps({k: (format_cpu_list(v) if isinstance(v, list) else v) for k, v in res.items()}))
        else:
            print_resolution(res)
        return 0
    if a.cmd == "check" and a.dry_run:
        profile = load_profile(a.profile) if a.profile else None
        print_resolution(resolve(root, parse_cpu_list(a.arg), profile))
        return 0
    if not (root / "proc/stat").exists() or (root == Path("/") and not sys.platform.startswith("linux")):
        print("idle_cpus: not Linux; CPU pinning is unavailable on this host", file=sys.stderr)
        return 3
    if a.cmd == "check" and a.phase == "post":
        return _post_check(a, root, sleep, clock, sys.stderr)
    frac = busy_fractions(root, a.seconds, sleep)
    if a.cmd == "pick":
        got = pick(root, int(a.arg), frac, a.max_busy)
        if got is None:
            print(f"idle_cpus: no L3 domain has {a.arg} idle CPUs (max busy {a.max_busy})", file=sys.stderr)
            return 2
        print(",".join(map(str, got)))
        return 0
    requested = parse_cpu_list(a.arg)
    profile = load_profile(a.profile) if a.profile else None
    if profile is not None:
        disagree = profile_disagrees(root, profile, requested)
        if disagree:
            print("idle_cpus: the profile's SMT siblings differ from this host's:\n  " + "\n  ".join(disagree),
                  file=sys.stderr)
            return 4
    cpus = with_siblings(root, requested, profile)
    busy = {c: frac.get(c, 1.0) for c in cpus if frac.get(c, 1.0) > a.max_busy}
    for c in cpus:
        mark = "" if c in requested else " (sibling)"
        print(f"cpu{c} busy={frac.get(c, 1.0):.3f}{mark}", file=sys.stderr)
    if busy:
        print(f"idle_cpus: busy CPUs {sorted(busy)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
