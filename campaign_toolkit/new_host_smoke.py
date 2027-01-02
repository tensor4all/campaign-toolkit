"""First-run smoke comparison for a new bench host.

Runs the same small cells (GEMM, QR, small vector operations) at 1, 8 and 16
threads, five launches each, on two hosts from the bench host table and prints
the ratio per cell. Both machines run the same self-contained C program compiled
on the target with the same flags, so the first check does not depend on a
benchmark repository's harness being set up yet.

    python3 scripts/new_host_smoke.py --host-a evo2 --host-b <new-host>
    python3 scripts/new_host_smoke.py --rehearse        # local compile/run check

Nothing is installed on either host: the source is sent to a temporary directory
over ssh, compiled there, run, and removed by the shell trap.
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

from . import hosts

DEFAULT_CELLS = ("gemm", "qr", "small_ops")
DEFAULT_THREADS = (1, 8, 16)
DEFAULT_LAUNCHES = 5
SOURCE_PATH = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "new_host_smoke.c"


@dataclasses.dataclass
class SmokeResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""


def _default_runner(cmd: list[str], stdin: str | None = None) -> SmokeResult:
    proc = subprocess.run(cmd, input=stdin, text=True, capture_output=True)
    return SmokeResult(proc.returncode, proc.stdout, proc.stderr)


def _source() -> str:
    return SOURCE_PATH.read_text()


def _parse_rows(text: str, cells, threads, launches) -> dict[tuple[str, int], list[float]]:
    out: dict[tuple[str, int], list[float]] = {}
    for line in text.splitlines():
        parts = line.strip().split(",")
        if len(parts) != 4 or parts[0] not in cells:
            continue
        try:
            threads_n = int(parts[1])
            float(parts[2])
            ms = float(parts[3])
        except ValueError:
            continue
        if threads_n in threads:
            out.setdefault((parts[0], threads_n), []).append(ms)
    expected = len(cells) * len(threads) * launches
    got = sum(len(v) for v in out.values())
    if got != expected:
        raise RuntimeError(f"expected {expected} timing rows, got {got}")
    for key, values in out.items():
        if len(values) != launches:
            raise RuntimeError(f"cell {key[0]} at {key[1]}T produced {len(values)} launches, "
                               f"expected {launches}")
    return out


def _remote_script(source: str, cells, threads, launches: int) -> str:
    encoded = base64.b64encode(source.encode("utf-8")).decode("ascii")
    lines = [
        "set -eu",
        'd=$(mktemp -d "${TMPDIR:-/tmp}/new-host-smoke.XXXXXX")',
        'trap \'rm -rf "$d"\' EXIT',
        'base64 -d > "$d/smoke.c" <<\'CTK_SMOKE_EOF\'',
        encoded,
        "CTK_SMOKE_EOF",
        'cc -O3 -fopenmp "$d/smoke.c" -o "$d/smoke" -lm',
    ]
    for cell in cells:
        for t in threads:
            lines.append(f'"$d/smoke" {shlex.quote(cell)} {int(t)} {int(launches)}')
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
                 runner) -> dict[tuple[str, int], list[float]]:
    script = _remote_script(source, cells, threads, launches)
    result = runner([ssh_bin, "-o", "BatchMode=yes", route, script])
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or f"exit {result.returncode}").strip()
        raise RuntimeError(f"smoke run on {host.name} ({route}) failed: {detail}")
    return _parse_rows(result.stdout, cells, threads, launches)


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
                done = runner([str(binary), cell, str(t), str(launches)])
                if done.returncode != 0:
                    detail = (done.stderr or done.stdout or f"exit {done.returncode}").strip()
                    print(f"ERROR: local run {cell} {t}T failed: {detail}", file=sys.stderr)
                    return 1
                output.append(done.stdout)
    rows = _parse_rows("".join(output), cells, threads, launches)
    print(f"# new-host smoke local rehearsal: {len(cells)} cells x {len(threads)} thread rows "
          f"x {launches} launches")
    print("| cell | threads | median ms |")
    print("|---|---:|---:|")
    for cell in cells:
        for t in threads:
            values = rows[(cell, t)]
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
        if args.dry_run:
            print(f"# new-host smoke dry run: {host_a.name} vs {host_b.name}")
            print(f"# cells: {','.join(cells)}; threads: {','.join(map(str, threads))}; "
                  f"launches: {args.launches}")
            print(f"# {host_a.name}: ssh {hosts.ssh_route(host_a)} (expect hostname {host_a.hostname})")
            print(f"# {host_b.name}: ssh {hosts.ssh_route(host_b)} (expect hostname {host_b.hostname})")
            return 0
        route_a = _check_host(host_a, ssh_bin=args.ssh_bin, runner=runner)
        route_b = _check_host(host_b, ssh_bin=args.ssh_bin, runner=runner)
        rows_a = _run_on_host(host_a, route_a, ssh_bin=args.ssh_bin, source=source, cells=cells,
                              threads=threads, launches=args.launches, runner=runner)
        rows_b = _run_on_host(host_b, route_b, ssh_bin=args.ssh_bin, source=source, cells=cells,
                              threads=threads, launches=args.launches, runner=runner)
    except (OSError, RuntimeError, hosts.HostError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"# new-host smoke: {host_a.name} vs {host_b.name}")
    print(f"# cells: {','.join(cells)}; threads: {','.join(map(str, threads))}; "
          f"launches: {args.launches}")
    print(f"| cell | threads | {host_a.name} median ms | {host_b.name} median ms | "
          f"{host_b.name}/{host_a.name} |")
    print("|---|---:|---:|---:|---:|")
    for cell in cells:
        for t in threads:
            a = statistics.median(rows_a[(cell, t)])
            b = statistics.median(rows_b[(cell, t)])
            ratio = b / a if a > 0 else float("nan")
            print(f"| {cell} | {t} | {a:.3f} | {b:.3f} | {ratio:.3f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
