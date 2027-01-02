"""First-run smoke comparison for a new bench host.

Runs the same small cells (GEMM, QR, small vector operations) at 1, 8 and 16
threads, five launches each, on two hosts from the bench host table and prints
the ratio per cell. Both machines run the same self-contained C program compiled
on the target with the same flags, so the first check does not depend on a
benchmark repository's harness being set up yet.

Each host's smoke is submitted through the toolkit's Slurm argv builder as one
short ``--exclusive`` job on the default ``perf`` partition (<= 60 minutes).
Inside the job the program is compiled in a temporary directory and each launch
is a separate process pinned with ``taskset`` behind an idle gate; every row
records the hostname, CPU MHz, nproc, boost state and governor read at that
launch. The job writes its rows to a temporary file that is read back over SSH
and removed afterwards.

    python3 scripts/new_host_smoke.py --host-a evo2 --host-b <new-host>
    python3 scripts/new_host_smoke.py --rehearse        # local compile/run check
"""
from __future__ import annotations

import argparse
import base64
import dataclasses
import pathlib
import shlex
import statistics
import subprocess
import sys
import tempfile
import uuid

from . import hosts, submit

DEFAULT_CELLS = ("gemm", "qr", "small_ops")
DEFAULT_THREADS = (1, 8, 16)
DEFAULT_LAUNCHES = 5
SMOKE_TIME = "00:30:00"  # <= 60 minutes: default perf partition, no --partition flag
SOURCE_PATH = pathlib.Path(__file__).resolve().with_name("new_host_smoke.c")

# Runs inside the Slurm job: pick the first N online CPUs and check that those
# CPUs (and their SMT siblings) are idle over a short /proc/stat window.
_CPUS_HELPER = r"""import os, pathlib, sys, time

def parse(text):
    cpus = []
    for part in text.strip().split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(part))
    return cpus

def read(path, default=None):
    try:
        return pathlib.Path(path).read_text().strip()
    except OSError:
        return default

def online():
    text = read("/sys/devices/system/cpu/online")
    if text:
        return parse(text)
    return list(range(os.cpu_count() or 1))

def siblings(cpus):
    out = set(cpus)
    for cpu in cpus:
        text = read(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        if text:
            try:
                out.update(parse(text))
            except ValueError:
                pass
    return sorted(out)

def times():
    out = {}
    for line in pathlib.Path("/proc/stat").read_text().splitlines():
        if not line.startswith("cpu") or line.startswith("cpu "):
            continue
        fields = [int(x) for x in line.split()[1:]]
        idle = fields[3] + (fields[4] if len(fields) > 4 else 0)
        total = sum(fields[:8])
        out[int(line.split()[0][3:])] = (total - idle, total)
    return out

def check(cpus):
    watch = siblings(cpus)
    a = times()
    time.sleep(float(os.environ.get("SMOKE_IDLE_SECONDS", "1")))
    b = times()
    busy = []
    max_busy = float(os.environ.get("SMOKE_MAX_BUSY", "0.05"))
    for cpu in watch:
        if cpu not in a or cpu not in b:
            continue
        dt = b[cpu][1] - a[cpu][1]
        if dt <= 0:
            continue
        frac = (b[cpu][0] - a[cpu][0]) / dt
        if frac > max_busy:
            busy.append((cpu, round(frac, 3)))
    if busy:
        print("busy cpus: " + ", ".join(f"{c}={f}" for c, f in busy), file=sys.stderr)
        return 1
    return 0

if len(sys.argv) < 2:
    sys.exit(2)
mode = sys.argv[1]
if mode == "pick":
    n = int(sys.argv[2])
    cpus = online()
    if n > len(cpus):
        sys.exit(f"requested {n} threads but only {len(cpus)} online CPUs")
    print(",".join(str(c) for c in cpus[:n]))
elif mode == "check":
    sys.exit(check(parse(sys.argv[2])))
else:
    sys.exit(2)
"""


@dataclasses.dataclass
class SmokeResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""


@dataclasses.dataclass
class SmokeRow:
    cell: str
    threads: int
    launch: int
    ms: float
    hostname: str
    mhz: str
    nproc: str
    boost: str
    governor: str


def _default_runner(cmd: list[str], stdin: str | None = None) -> SmokeResult:
    proc = subprocess.run(cmd, input=stdin, text=True, capture_output=True)
    return SmokeResult(proc.returncode, proc.stdout, proc.stderr)


def _source() -> str:
    return SOURCE_PATH.read_text()


def _parse_rows(text: str, cells, threads, launches) -> dict[tuple[str, int], list[SmokeRow]]:
    out: dict[tuple[str, int], list[SmokeRow]] = {}
    for line in text.splitlines():
        parts = line.strip().split(",")
        if len(parts) != 9 or parts[0] not in cells:
            continue
        try:
            threads_n = int(parts[1])
            launch_n = int(parts[2])
            ms = float(parts[3])
        except ValueError:
            continue
        if threads_n not in threads or not all(parts[4:]):
            continue
        row = SmokeRow(parts[0], threads_n, launch_n, ms, *parts[4:])
        out.setdefault((parts[0], threads_n), []).append(row)
    expected = len(cells) * len(threads) * launches
    got = sum(len(v) for v in out.values())
    if got != expected:
        raise RuntimeError(f"expected {expected} timing rows, got {got}")
    for key, rows in out.items():
        if len(rows) != launches:
            raise RuntimeError(f"cell {key[0]} at {key[1]}T produced {len(rows)} launches, "
                               f"expected {launches}")
        if sorted(row.launch for row in rows) != list(range(1, launches + 1)):
            raise RuntimeError(f"cell {key[0]} at {key[1]}T did not produce launches 1..{launches}")
    return out


def _remote_script(source: str, cells, threads, launches: int) -> str:
    source_encoded = base64.b64encode(source.encode("utf-8")).decode("ascii")
    helper_encoded = base64.b64encode(_CPUS_HELPER.encode("utf-8")).decode("ascii")
    lines = [
        "set -eu",
        'd=$(mktemp -d "${TMPDIR:-/tmp}/new-host-smoke.XXXXXX")',
        'trap \'rm -rf "$d"\' EXIT',
        'base64 -d > "$d/cpus.py" <<\'CTK_CPUS_EOF\' || { echo "base64 decode of cpus.py failed" >&2; exit 73; }',
        helper_encoded,
        "CTK_CPUS_EOF",
        'base64 -d > "$d/smoke.c" <<\'CTK_SMOKE_EOF\' || { echo "base64 decode of smoke.c failed" >&2; exit 73; }',
        source_encoded,
        "CTK_SMOKE_EOF",
        'cc -O3 -fopenmp "$d/smoke.c" -o "$d/smoke" -lm || { echo "compile of smoke.c failed" >&2; exit 74; }',
        ': > "$SMOKE_OUT"',
        'meta_mhz() { awk \'/^cpu MHz/ {print $4; exit}\' /proc/cpuinfo 2>/dev/null || true; }',
        'meta_nproc() { nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || true; }',
        'meta_boost() { if [ -r /sys/devices/system/cpu/cpufreq/boost ]; then '
        'cat /sys/devices/system/cpu/cpufreq/boost; elif [ -r /sys/devices/system/cpu/intel_pstate/no_turbo ]; '
        'then cat /sys/devices/system/cpu/intel_pstate/no_turbo; else echo unknown; fi; }',
        'meta_governor() { cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown; }',
    ]
    for cell in cells:
        for t in threads:
            lines.append(f'cpus=$(python3 "$d/cpus.py" pick {int(t)})')
            lines.append(f'for launch in $(seq 1 {int(launches)}); do')
            lines.append("  placed=0")
            lines.append("  launch_rc=0")
            lines.append("  for attempt in 1 2 3; do")
            lines.append('    if ! python3 "$d/cpus.py" check "$cpus" >/dev/null 2>&1; then sleep 5; continue; fi')
            lines.append('    mhz=$(meta_mhz); nproc=$(meta_nproc); boost=$(meta_boost); governor=$(meta_governor)')
            lines.append("    launch_rc=0")
            lines.append(f'    out=$(taskset -c "$cpus" "$d/smoke" {shlex.quote(cell)} {int(t)} "$launch") || launch_rc=$?')
            lines.append('    if [ "$launch_rc" != 0 ]; then '
                         'echo "smoke launch failed for ' + cell + ' at ' + str(int(t)) + 'T launch $launch: '
                         'rc=$launch_rc" >&2; sleep 5; continue; fi')
            lines.append('    if python3 "$d/cpus.py" check "$cpus" >/dev/null 2>&1; then placed=1; break; fi')
            lines.append("    sleep 5")
            lines.append("  done")
            lines.append('  if [ "$placed" != 1 ]; then '
                         'if [ "$launch_rc" != 0 ]; then '
                         'echo "smoke launch failed for ' + cell + ' at ' + str(int(t)) + 'T launch $launch: '
                         'rc=$launch_rc" >&2; exit 76; fi; '
                         'echo "idle gate failed for ' + cell + ' at ' + str(int(t)) + 'T" >&2; exit 75; fi')
            lines.append('  printf \'%s,%s,%s,%s,%s,%s\\n\' "$out" "$(hostname)" '
                         '"${mhz:-unknown}" "${nproc:-unknown}" "${boost:-unknown}" "${governor:-unknown}" '
                         '>> "$SMOKE_OUT"')
            lines.append("done")
    return "\n".join(lines)


def _check_host(host, *, ssh_bin: str, runner) -> str:
    route = hosts.ssh_route(host)
    check = runner([ssh_bin, "-o", "BatchMode=yes", route, "hostname"])
    if check.returncode != 0:
        detail = (check.stderr or check.stdout or f"exit {check.returncode}").strip()
        raise RuntimeError(f"ssh hostname check on {host.name} ({route}) failed: {detail}")
    hosts.check_hostname(host, check.stdout.strip())
    return route


def _run_on_host(host, route: str, *, ssh_bin: str, source: str, cells, threads, launches: int,
                 runner) -> dict[tuple[str, int], list[SmokeRow]]:
    out_path = f"/tmp/new-host-smoke-{host.name}-{uuid.uuid4().hex}.csv"
    script = _remote_script(source, cells, threads, launches)
    spec = submit.JobSpec(
        host=route,
        host_name=host.name,
        ssh_bin=ssh_bin,
        time=SMOKE_TIME,
        exclusive=True,
        parsable=True,
        job_class="A",
        job_name=f"new-host-smoke-{host.name}",
        env=(("SMOKE_OUT", out_path),),
        wrap=script,
    )
    submit.validate_caller_sbatch_args(spec)
    submit.verify_script_directives(spec, {"entries": []})
    sbatch_argv = submit.build_sbatch_argv(spec, resolved=None)
    sbatch_argv[1:1] = ["--wait", "--kill-on-invalid-dep=yes"]
    export_kv = submit._job_export_env(spec, None)
    sbatch_exec_argv = submit._sbatch_exec_argv(sbatch_argv, export_kv)
    remote_cmd = submit._remote_shell_cmd(spec, submit.format_sbatch_line(sbatch_exec_argv))
    result = runner(remote_cmd)
    if result.returncode != 0 or not result.stdout.strip():
        detail = (result.stderr or result.stdout or f"exit {result.returncode}").strip()
        job_id = result.stdout.strip().splitlines()[-1].split(";")[0].strip() if result.stdout.strip() else ""
        hint = f"; see slurm-{job_id}.out on {host.name}" if job_id.isdigit() else ""
        raise RuntimeError(f"smoke Slurm job on {host.name} ({route}) failed: {detail}{hint}")
    read = runner(submit.build_read_file_cmd(spec, out_path))
    try:
        if read.returncode != 0:
            detail = (read.stderr or read.stdout or f"exit {read.returncode}").strip()
            raise RuntimeError(f"cannot read smoke output on {host.name} ({route}): {detail}")
        rows = _parse_rows(read.stdout, cells, threads, launches)
    finally:
        runner(submit._remote_shell_cmd(spec, f"rm -f {shlex.quote(out_path)}"))
    for values in rows.values():
        for row in values:
            hosts.check_hostname(host, row.hostname)
    return rows


def _metadata_line(host, rows: dict[tuple[str, int], list[SmokeRow]]) -> str:
    all_rows = [row for values in rows.values() for row in values]

    def unique(field: str) -> str:
        return ",".join(sorted({str(getattr(row, field)) for row in all_rows})) or "unknown"

    return (f"# {host.name}: hostname={unique('hostname')} mhz={unique('mhz')} "
            f"nproc={unique('nproc')} boost={unique('boost')} governor={unique('governor')}")


def _rehearse_local(source: str, cells, threads, launches: int, runner) -> int:
    with tempfile.TemporaryDirectory(prefix="new-host-smoke-") as directory:
        directory = pathlib.Path(directory)
        c_file = directory / "smoke.c"
        binary = directory / "smoke"
        c_file.write_text(source)
        build = runner(["cc", "-O3", "-fopenmp", str(c_file), "-o", str(binary), "-lm"])
        if build.returncode != 0:
            detail = (build.stderr or build.stdout or f"exit {build.returncode}").strip()
            print(f"ERROR: local compile failed: {detail}", file=sys.stderr)
            return 1
        output = []
        for cell in cells:
            for t in threads:
                for launch in range(1, launches + 1):
                    done = runner([str(binary), cell, str(t), str(launch)])
                    if done.returncode != 0:
                        detail = (done.stderr or done.stdout or f"exit {done.returncode}").strip()
                        print(f"ERROR: local run {cell} {t}T launch {launch} failed: {detail}",
                              file=sys.stderr)
                        return 1
                    for line in done.stdout.splitlines():
                        output.append(line.strip() + ",local,unknown,unknown,unknown,unknown")
    rows = _parse_rows("\n".join(output), cells, threads, launches)
    print(f"# new-host smoke local rehearsal: {len(cells)} cells x {len(threads)} thread rows "
          f"x {launches} launches")
    print("| cell | threads | median ms |")
    print("|---|---:|---:|")
    for cell in cells:
        for t in threads:
            values = [row.ms for row in rows[(cell, t)]]
            print(f"| {cell} | {t} | {statistics.median(values):.3f} |")
    return 0


def main(argv=None, *, runner=_default_runner) -> int:
    ap = argparse.ArgumentParser(
        prog="new_host_smoke",
        description="Run the same small cells on two bench hosts and print the ratio per cell.")
    ap.add_argument("--host-a", default=None,
                    help="first bench host (default: the host table default, evo2)")
    ap.add_argument("--host-b", default=None,
                    help="second bench host from campaign_toolkit/hosts.yaml")
    ap.add_argument("--cells", default=",".join(DEFAULT_CELLS),
                    help=f"comma-separated cells (default: {','.join(DEFAULT_CELLS)})")
    ap.add_argument("--threads", default=",".join(str(t) for t in DEFAULT_THREADS),
                    help=f"comma-separated thread counts (default: {','.join(map(str, DEFAULT_THREADS))})")
    ap.add_argument("--launches", type=int, default=DEFAULT_LAUNCHES,
                    help=f"launches per cell and thread row (default: {DEFAULT_LAUNCHES})")
    ap.add_argument("--ssh-bin", default="ssh", help="ssh executable (default: ssh)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the planned cells and hosts without contacting either machine")
    ap.add_argument("--rehearse", action="store_true",
                    help="compile and run the program locally to check the script and the cell set")
    args = ap.parse_args(argv)
    cells = tuple(c.strip() for c in args.cells.split(",") if c.strip())
    try:
        threads = tuple(int(t) for t in args.threads.split(",") if t.strip())
    except ValueError:
        print("ERROR: --threads must be comma-separated integers", file=sys.stderr)
        return 2
    if not cells or not threads or args.launches < 1:
        print("ERROR: cells, threads and launches must be non-empty/positive", file=sys.stderr)
        return 2
    try:
        source = _source()
        if args.rehearse:
            return _rehearse_local(source, cells, threads, args.launches, runner)
        host_a = hosts.resolve_host(args.host_a)
        if not args.host_b:
            print("ERROR: --host-b is required (the new bench host to compare with the default)",
                  file=sys.stderr)
            return 2
        host_b = hosts.resolve_host(args.host_b)
        if host_a.name == host_b.name:
            print("ERROR: --host-a and --host-b must be different hosts", file=sys.stderr)
            return 2
        if host_a.hostname.strip().casefold() == host_b.hostname.strip().casefold():
            print(
                f"ERROR: --host-a ({host_a.name}) and --host-b ({host_b.name}) resolve to the same "
                f"hostname {host_a.hostname!r}",
                file=sys.stderr,
            )
            return 2
        if args.dry_run:
            print(f"# new-host smoke dry run: {host_a.name} vs {host_b.name}")
            print(f"# cells: {','.join(cells)}; threads: {','.join(map(str, threads))}; "
                  f"launches: {args.launches}")
            print(f"# {host_a.name}: ssh {hosts.ssh_route(host_a)} (expect hostname {host_a.hostname}); "
                  f"sbatch --exclusive, default perf partition, {args.launches} separate launches")
            print(f"# {host_b.name}: ssh {hosts.ssh_route(host_b)} (expect hostname {host_b.hostname}); "
                  f"sbatch --exclusive, default perf partition, {args.launches} separate launches")
            return 0
        route_a = _check_host(host_a, ssh_bin=args.ssh_bin, runner=runner)
        route_b = _check_host(host_b, ssh_bin=args.ssh_bin, runner=runner)
        rows_a = _run_on_host(host_a, route_a, ssh_bin=args.ssh_bin, source=source, cells=cells,
                              threads=threads, launches=args.launches, runner=runner)
        rows_b = _run_on_host(host_b, route_b, ssh_bin=args.ssh_bin, source=source, cells=cells,
                              threads=threads, launches=args.launches, runner=runner)
    except (OSError, RuntimeError, hosts.HostError, submit.SubmitError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"# new-host smoke: {host_a.name} vs {host_b.name}")
    print(f"# cells: {','.join(cells)}; threads: {','.join(map(str, threads))}; "
          f"launches: {args.launches}")
    print(_metadata_line(host_a, rows_a))
    print(_metadata_line(host_b, rows_b))
    print(f"| cell | threads | {host_a.name} median ms | {host_b.name} median ms | "
          f"{host_b.name}/{host_a.name} |")
    print("|---|---:|---:|---:|---:|")
    for cell in cells:
        for t in threads:
            a = statistics.median(row.ms for row in rows_a[(cell, t)])
            b = statistics.median(row.ms for row in rows_b[(cell, t)])
            ratio = b / a if a > 0 else float("nan")
            print(f"| {cell} | {t} | {a:.3f} | {b:.3f} | {ratio:.3f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
