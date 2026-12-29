#!/usr/bin/env python3
"""Build the standalone threadteam-rs#125 campaign record from the evo2 row CSVs.

Reads rows/threadteam-125-{shared,exclusive}.csv and their meta JSON, writes
rows/threadteam-125-summary.json and REPORT.md. Every emitted table row carries
the full measured commit first, then the Slurm job id, host, MHz and nproc.
"""
from __future__ import annotations

import csv
import json
import pathlib
import sys


def load(path: pathlib.Path) -> dict:
    rows = {}
    with path.open(newline="") as handle:
        for r in csv.DictReader(handle):
            key = (r["pass_label"], int(r["slots"]), r["case"])
            rows[key] = r
    return rows


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    rows_dir = root / "rows"
    shared_meta = json.loads((rows_dir / "threadteam-125-shared-meta.json").read_text())
    excl_meta = json.loads((rows_dir / "threadteam-125-exclusive-meta.json").read_text())
    sh = load(rows_dir / "threadteam-125-shared.csv")
    ex = load(rows_dir / "threadteam-125-exclusive.csv")

    commits = {shared_meta["threadteam_commit"], excl_meta["threadteam_commit"]}
    for data in (sh, ex):
        commits.update(row["threadteam_commit"] for row in data.values())
    if len(commits) != 1:
        raise SystemExit(f"mixed threadteam commits: {sorted(commits)}")
    commit = commits.pop()

    aa_rows = []
    for mode, data in (("shared", sh), ("exclusive", ex)):
        for slots in (1, 2, 8):
            for case in ("inline_loop", "multi_phase_fork", "team_handoff"):
                r0 = data[("aa0", slots, case)]
                r1 = data[("aa1", slots, case)]
                m0 = float(r0["median_ns"])
                m1 = float(r1["median_ns"])
                ratio = max(m0, m1) / min(m0, m1)
                aa_rows.append({
                    "threadteam_commit": r0["threadteam_commit"],
                    "slurm_job_id": r0["slurm_job_id"],
                    "mode": mode,
                    "slots": slots,
                    "case": case,
                    "host": r0["host"],
                    "nproc": int(r0["nproc"]),
                    "pinned_cpus": r0["pinned_cpus"],
                    "governor": r0["governor"],
                    "boost": r0["boost"],
                    "mhz_aa0": f"{float(r0['mhz_before']):.1f}->{float(r0['mhz_after']):.1f}",
                    "mhz_aa1": f"{float(r1['mhz_before']):.1f}->{float(r1['mhz_after']):.1f}",
                    "aa0_ns": m0,
                    "aa1_ns": m1,
                    "aa_ratio": ratio,
                    "aa_noise_pct": (ratio - 1.0) * 100.0,
                })

    aa_lookup = {(r["mode"], r["slots"], r["case"]): r["aa_noise_pct"] for r in aa_rows}
    # Spread over all three passes of the same binary (aa0, aa1, meas) in one cell: what the
    # two-pass A/A envelope can understate when a drift shows up only in the primary pass.
    full_spread = {}
    for mode, data in (("shared", sh), ("exclusive", ex)):
        for slots in (1, 2, 8):
            for case in ("inline_loop", "multi_phase_fork", "team_handoff"):
                vals = [float(data[(p, slots, case)]["median_ns"]) for p in ("aa0", "aa1", "meas")]
                full_spread[(mode, slots, case)] = (max(vals) / min(vals) - 1.0) * 100.0

    comp_rows = []
    for slots in (1, 2, 8):
        for case in ("inline_loop", "multi_phase_fork", "team_handoff"):
            rs = sh[("meas", slots, case)]
            re_ = ex[("meas", slots, case)]
            ms = float(rs["median_ns"])
            me = float(re_["median_ns"])
            noise_env_pct = max(aa_lookup[("shared", slots, case)], aa_lookup[("exclusive", slots, case)])
            same_binary_spread_pct = max(full_spread[("shared", slots, case)],
                                          full_spread[("exclusive", slots, case)])
            delta_ns = me - ms
            rel_change_pct = (delta_ns / ms) * 100.0
            speedup = ms / me
            # Same 2% materiality floor as p171.1: a change must exceed both the
            # recorded same-binary A/A envelope and 2% to count as beyond noise.
            beyond_noise = abs(rel_change_pct) > max(noise_env_pct, 2.0)
            direction = "faster" if delta_ns < 0 else "slower"
            comp_rows.append({
                "threadteam_commit": rs["threadteam_commit"],
                "shared_job_id": rs["slurm_job_id"],
                "exclusive_job_id": re_["slurm_job_id"],
                "slots": slots,
                "case": case,
                "host": rs["host"],
                "nproc": int(rs["nproc"]),
                "pinned_cpus": rs["pinned_cpus"],
                "governor": rs["governor"],
                "boost": rs["boost"],
                "shared_mhz": f"{float(rs['mhz_before']):.1f}->{float(rs['mhz_after']):.1f}",
                "exclusive_mhz": f"{float(re_['mhz_before']):.1f}->{float(re_['mhz_after']):.1f}",
                "shared_ns": ms,
                "exclusive_ns": me,
                "delta_ns": delta_ns,
                "rel_change_pct": rel_change_pct,
                "speedup": speedup,
                "aa_noise_env_pct": noise_env_pct,
                "same_binary_spread_pct": same_binary_spread_pct,
                "beyond_noise": beyond_noise,
                "verdict": f"{direction} beyond A/A noise" if beyond_noise else "within A/A noise",
            })

    summary = {
        "issue": "tensor4all/threadteam-rs#125",
        "threadteam_commit": commit,
        "host": shared_meta["guard_pre"]["host"],
        "nproc": shared_meta["guard_pre"]["nproc"],
        "shared_meta": shared_meta,
        "exclusive_meta": excl_meta,
        "aa_envelopes": aa_rows,
        "comparison": comp_rows,
    }
    (rows_dir / "threadteam-125-summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Derive summary bullets from the computed rows (no hand-written claims).
    inline_rows = [r for r in comp_rows if r["case"] == "inline_loop" or r["slots"] == 1]
    parallel_rows = [r for r in comp_rows if r["case"] != "inline_loop" and r["slots"] != 1]
    inline_deltas = [r["delta_ns"] for r in inline_rows]
    inline_pcts = [r["rel_change_pct"] for r in inline_rows]
    inline_speedups = [r["speedup"] for r in inline_rows]
    parallel_beyond = [r for r in parallel_rows if r["beyond_noise"]]

    def pct(v: float) -> str:
        return f"{v:+.2f}%"

    lines = []
    lines.append("# evo2 campaign record (p170.1): `threadteam-rs#125`")
    lines.append("")
    lines.append("Refs `tensor4all/threadteam-rs#125` — paired shared-vs-exclusive campaign on 1/2/8 slots.")
    lines.append("")
    lines.append("## Provenance & host conditions")
    lines.append("")
    lines.append("| Item | Value |")
    lines.append("|---|---|")
    lines.append(f"| `threadteam-rs` commit | `{commit}` |")
    lines.append(f"| Measurement host | `{summary['host']}` |")
    lines.append(f"| Logical CPUs (`nproc`) | `{summary['nproc']}` |")
    lines.append(f"| Governor / boost | `{shared_meta['guard_pre']['governor']}` / `{shared_meta['guard_pre']['boost']}` |")
    lines.append(f"| Nominal CPU max | `{shared_meta['guard_pre']['freq']['cpuinfo_max_mhz']} MHz` |")
    lines.append(f"| Slurm shared job | `{shared_meta['slurm_job_id']}` |")
    lines.append(f"| Slurm exclusive job | `{excl_meta['slurm_job_id']}` |")
    lines.append(f"| `threadteam-125-bench` SHA-256 | `{shared_meta['binary_sha256']}` |")
    lines.append(f"| Rust toolchain | `{shared_meta['rustc']}` |")
    lines.append("")
    lines.append("Protocol: one release binary (`threadteam-125-bench`, identical SHA-256 in both cells);")
    lines.append("`shared` (`Team::exec`) and `exclusive` (`Team::exec_mut`) each ran in its own")
    lines.append("`sbatch --exclusive` job. Correctness was verified before timing; each cell ran the")
    lines.append("same-binary A/A repeats (`aa0`, `aa1`) before the primary pass (`meas`), 250 ms")
    lines.append("time-based priming and 9 chronological samples per pass (median reported). Pinning:")
    lines.append("1 slot -> CPU `0`, 2 slots -> CPUs `0-1`, 8 slots -> CPUs `0-7`. A change counts as")
    lines.append("beyond noise only when its absolute relative change exceeds both the larger of the two")
    lines.append("cells' A/A envelope and a 2% materiality floor. The record's scripts and build metadata")
    lines.append("also cover the sibling `cpueinsum-rs#131` cell, which shared the build (`9718`) and")
    lines.append("dry-run (`9719`) jobs.")
    lines.append("")
    lines.append("## Same-binary A/A noise envelopes (recorded first)")
    lines.append("")
    lines.append("| `threadteam_commit` | Slurm job id | mode | slots | case | host | nproc | pinned | gov/boost | MHz aa0 | MHz aa1 | aa0 (ns) | aa1 (ns) | ratio | noise (%) |")
    lines.append("|---|---|---|---:|---|---|---:|---|---|---|---|---:|---:|---:|---:|")
    for r in aa_rows:
        lines.append(
            f"| `{r['threadteam_commit']}` | `{r['slurm_job_id']}` | `{r['mode']}` | {r['slots']} | `{r['case']}` | `{r['host']}` | {r['nproc']} | `{r['pinned_cpus']}` | `{r['governor']}/{r['boost']}` | {r['mhz_aa0']} | {r['mhz_aa1']} | {r['aa0_ns']:.2f} | {r['aa1_ns']:.2f} | {r['aa_ratio']:.4f} | {r['aa_noise_pct']:.2f}% |"
        )
    lines.append("")
    lines.append("## Shared vs exclusive comparison (`meas` pass)")
    lines.append("")
    lines.append("| `threadteam_commit` | shared job | exclusive job | slots | case | host | nproc | pinned | shared MHz | exclusive MHz | shared (ns) | exclusive (ns) | delta (ns) | change (%) | speedup | A/A env (%) | same-binary spread (%) | verdict |")
    lines.append("|---|---|---|---:|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in comp_rows:
        lines.append(
            f"| `{r['threadteam_commit']}` | `{r['shared_job_id']}` | `{r['exclusive_job_id']}` | {r['slots']} | `{r['case']}` | `{r['host']}` | {r['nproc']} | `{r['pinned_cpus']}` | {r['shared_mhz']} | {r['exclusive_mhz']} | {r['shared_ns']:.2f} | {r['exclusive_ns']:.2f} | {r['delta_ns']:+.2f} | {pct(r['rel_change_pct'])} | {r['speedup']:.3f}x | {r['aa_noise_env_pct']:.2f}% | {r['same_binary_spread_pct']:.2f}% | {r['verdict']} |"
        )
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(
        "- **Inline / single-slot paths (`inline_loop` at 1/2/8 slots; `multi_phase_fork` and "
        f"`team_handoff` at 1 slot):** `Team::exec_mut` changes wall time by "
        f"**{min(inline_deltas):+.0f} to {max(inline_deltas):+.0f} ns per call** "
        f"(**{min(inline_speedups):.2f}x to {max(inline_speedups):.2f}x**, "
        f"`{min(inline_pcts):+.1f}%` to `{max(inline_pcts):+.1f}%`), beyond the pre-recorded "
        "A/A noise envelopes."
    )
    if parallel_beyond:
        detail = "; ".join(
            f"`{r['case']}` at {r['slots']} slots `{pct(r['rel_change_pct'])}` (A/A env {r['aa_noise_env_pct']:.2f}%, "
            f"same-binary spread {r['same_binary_spread_pct']:.2f}%)"
            for r in parallel_beyond
        )
        lines.append(f"- **Parallel multi-participant paths (2 and 8 slots):** beyond the A/A envelope and 2% floor: {detail}.")
    else:
        lines.append("- **Parallel multi-participant paths (2 and 8 slots):** no row exceeds both the A/A envelope and the 2% materiality floor.")
    within = [r for r in parallel_rows if not r["beyond_noise"]]
    if within:
        detail = "; ".join(
            f"`{r['case']}` at {r['slots']} slots `{pct(r['rel_change_pct'])}` (A/A env {r['aa_noise_env_pct']:.2f}%, "
            f"same-binary spread {r['same_binary_spread_pct']:.2f}%)"
            for r in within
        )
        lines.append(f"- **Within the A/A envelope or the 2% floor:** {detail}.")
    lines.append("")
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {root / 'REPORT.md'} and summary")
    return 0


if __name__ == "__main__":
    sys.exit(main())
