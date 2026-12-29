# evo2 campaign record (p170.1): `threadteam-rs#125`

Refs `tensor4all/threadteam-rs#125` — paired shared-vs-exclusive campaign on 1/2/8 slots.

## Provenance & host conditions

| Item | Value |
|---|---|
| `threadteam-rs` commit | `39c5970636c13d28d8250f6b2f3a9340935d3de1` |
| Measurement host | `EVO-X2` |
| Logical CPUs (`nproc`) | `16` |
| Governor / boost | `performance` / `0` |
| Nominal CPU max | `3000.0 MHz` |
| Slurm shared job | `9720` |
| Slurm exclusive job | `9721` |
| `threadteam-125-bench` SHA-256 | `a342380c97a81fa91ccf58b25ee08070091156a47f9c6b10215a714391951ab0` |
| Rust toolchain | `rustc 1.100.0 (0ef1bc386 2026-11-09)` |

Protocol: one release binary (`threadteam-125-bench`, identical SHA-256 in both cells);
`shared` (`Team::exec`) and `exclusive` (`Team::exec_mut`) each ran in its own
`sbatch --exclusive` job. Correctness was verified before timing; each cell ran the
same-binary A/A repeats (`aa0`, `aa1`) before the primary pass (`meas`), 250 ms
time-based priming and 9 chronological samples per pass (median reported). Pinning:
1 slot -> CPU `0`, 2 slots -> CPUs `0-1`, 8 slots -> CPUs `0-7`. A change counts as
beyond noise only when its absolute relative change exceeds both the larger of the two
cells' A/A envelope and a 2% materiality floor. The record's scripts and build metadata
also cover the sibling `cpueinsum-rs#131` cell, which shared the build (`9718`) and
dry-run (`9719`) jobs.

## Same-binary A/A noise envelopes (recorded first)

| `threadteam_commit` | Slurm job id | mode | slots | case | host | nproc | pinned | gov/boost | MHz aa0 | MHz aa1 | aa0 (ns) | aa1 (ns) | ratio | noise (%) |
|---|---|---|---:|---|---|---:|---|---|---|---|---:|---:|---:|---:|
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9720` | `shared` | 1 | `inline_loop` | `EVO-X2` | 16 | `0` | `performance/0` | 2981.7->2977.2 | 2980.5->2976.0 | 248.72 | 249.58 | 1.0034 | 0.34% |
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9720` | `shared` | 1 | `multi_phase_fork` | `EVO-X2` | 16 | `0` | `performance/0` | 2977.2->2976.8 | 2976.0->2977.1 | 570.60 | 578.74 | 1.0143 | 1.43% |
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9720` | `shared` | 1 | `team_handoff` | `EVO-X2` | 16 | `0` | `performance/0` | 2976.8->2977.8 | 2977.1->2975.5 | 304.05 | 303.68 | 1.0012 | 0.12% |
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9720` | `shared` | 2 | `inline_loop` | `EVO-X2` | 16 | `0-1` | `performance/0` | 2490.2->2490.2 | 2970.6->2489.0 | 249.68 | 243.27 | 1.0263 | 2.63% |
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9720` | `shared` | 2 | `multi_phase_fork` | `EVO-X2` | 16 | `0-1` | `performance/0` | 2490.2->2975.2 | 2489.0->2971.4 | 4995.74 | 5169.10 | 1.0347 | 3.47% |
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9720` | `shared` | 2 | `team_handoff` | `EVO-X2` | 16 | `0-1` | `performance/0` | 2975.2->2972.1 | 2971.4->2974.2 | 4663.33 | 4650.60 | 1.0027 | 0.27% |
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9720` | `shared` | 8 | `inline_loop` | `EVO-X2` | 16 | `0-7` | `performance/0` | 2481.8->2122.2 | 2956.2->2122.3 | 245.65 | 245.59 | 1.0002 | 0.02% |
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9720` | `shared` | 8 | `multi_phase_fork` | `EVO-X2` | 16 | `0-7` | `performance/0` | 2122.2->2965.1 | 2122.3->2964.1 | 6351.62 | 6228.57 | 1.0198 | 1.98% |
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9720` | `shared` | 8 | `team_handoff` | `EVO-X2` | 16 | `0-7` | `performance/0` | 2965.1->2964.7 | 2964.1->2966.3 | 7217.74 | 7177.85 | 1.0056 | 0.56% |
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9721` | `exclusive` | 1 | `inline_loop` | `EVO-X2` | 16 | `0` | `performance/0` | 2976.1->2974.2 | 2977.2->2976.6 | 121.96 | 121.01 | 1.0078 | 0.78% |
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9721` | `exclusive` | 1 | `multi_phase_fork` | `EVO-X2` | 16 | `0` | `performance/0` | 2974.2->2975.8 | 2976.6->2975.3 | 446.94 | 446.64 | 1.0007 | 0.07% |
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9721` | `exclusive` | 1 | `team_handoff` | `EVO-X2` | 16 | `0` | `performance/0` | 2975.8->2977.6 | 2975.3->2976.7 | 170.02 | 169.31 | 1.0042 | 0.42% |
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9721` | `exclusive` | 2 | `inline_loop` | `EVO-X2` | 16 | `0-1` | `performance/0` | 2490.1->2975.6 | 2974.4->2487.6 | 109.19 | 105.89 | 1.0311 | 3.11% |
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9721` | `exclusive` | 2 | `multi_phase_fork` | `EVO-X2` | 16 | `0-1` | `performance/0` | 2975.6->2972.4 | 2487.6->2974.0 | 5048.94 | 4822.33 | 1.0470 | 4.70% |
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9721` | `exclusive` | 2 | `team_handoff` | `EVO-X2` | 16 | `0-1` | `performance/0` | 2972.4->2973.6 | 2974.0->2971.7 | 4505.33 | 4460.69 | 1.0100 | 1.00% |
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9721` | `exclusive` | 8 | `inline_loop` | `EVO-X2` | 16 | `0-7` | `performance/0` | 2720.9->2122.1 | 2970.8->2122.2 | 109.08 | 109.17 | 1.0008 | 0.08% |
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9721` | `exclusive` | 8 | `multi_phase_fork` | `EVO-X2` | 16 | `0-7` | `performance/0` | 2122.1->2975.4 | 2122.2->2958.4 | 6289.97 | 6318.30 | 1.0045 | 0.45% |
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9721` | `exclusive` | 8 | `team_handoff` | `EVO-X2` | 16 | `0-7` | `performance/0` | 2972.6->2967.3 | 2958.4->2967.2 | 7079.26 | 6980.31 | 1.0142 | 1.42% |

## Shared vs exclusive comparison (`meas` pass)

| `threadteam_commit` | shared job | exclusive job | slots | case | host | nproc | pinned | shared MHz | exclusive MHz | shared (ns) | exclusive (ns) | delta (ns) | change (%) | speedup | A/A env (%) | same-binary spread (%) | verdict |
|---|---|---|---:|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9720` | `9721` | 1 | `inline_loop` | `EVO-X2` | 16 | `0` | 2976.1->2976.5 | 2977.7->2976.4 | 250.72 | 120.28 | -130.44 | -52.03% | 2.084x | 0.78% | 1.40% | faster beyond A/A noise |
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9720` | `9721` | 1 | `multi_phase_fork` | `EVO-X2` | 16 | `0` | 2976.5->2978.4 | 2976.4->2975.4 | 577.31 | 440.94 | -136.38 | -23.62% | 1.309x | 1.43% | 1.43% | faster beyond A/A noise |
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9720` | `9721` | 1 | `team_handoff` | `EVO-X2` | 16 | `0` | 2978.4->2977.0 | 2975.4->2978.0 | 304.26 | 170.01 | -134.24 | -44.12% | 1.790x | 0.42% | 0.42% | faster beyond A/A noise |
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9720` | `9721` | 2 | `inline_loop` | `EVO-X2` | 16 | `0-1` | 2977.8->2489.3 | 2979.0->2488.2 | 242.90 | 105.72 | -137.18 | -56.48% | 2.298x | 3.11% | 3.28% | faster beyond A/A noise |
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9720` | `9721` | 2 | `multi_phase_fork` | `EVO-X2` | 16 | `0-1` | 2489.3->2974.4 | 2488.2->2973.1 | 5075.20 | 4940.89 | -134.31 | -2.65% | 1.027x | 4.70% | 4.70% | within A/A noise |
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9720` | `9721` | 2 | `team_handoff` | `EVO-X2` | 16 | `0-1` | 2974.4->2972.9 | 2973.1->2974.2 | 4588.74 | 4431.98 | -156.77 | -3.42% | 1.035x | 1.00% | 1.66% | faster beyond A/A noise |
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9720` | `9721` | 8 | `inline_loop` | `EVO-X2` | 16 | `0-7` | 2962.4->2122.0 | 2948.5->2122.1 | 245.00 | 109.12 | -135.87 | -55.46% | 2.245x | 0.08% | 0.27% | faster beyond A/A noise |
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9720` | `9721` | 8 | `multi_phase_fork` | `EVO-X2` | 16 | `0-7` | 2122.0->2965.2 | 2122.1->2959.3 | 6332.88 | 6445.82 | +112.94 | +1.78% | 0.982x | 1.98% | 2.48% | within A/A noise |
| `39c5970636c13d28d8250f6b2f3a9340935d3de1` | `9720` | `9721` | 8 | `team_handoff` | `EVO-X2` | 16 | `0-7` | 2965.2->2967.8 | 2959.3->2967.2 | 7252.12 | 7169.40 | -82.73 | -1.14% | 1.012x | 1.42% | 2.71% | within A/A noise |

## Summary

- **Inline / single-slot paths (`inline_loop` at 1/2/8 slots; `multi_phase_fork` and `team_handoff` at 1 slot):** `Team::exec_mut` changes wall time by **-137 to -130 ns per call** (**1.31x to 2.30x**, `-56.5%` to `-23.6%`), beyond the pre-recorded A/A noise envelopes.
- **Parallel multi-participant paths (2 and 8 slots):** beyond the A/A envelope and 2% floor: `team_handoff` at 2 slots `-3.42%` (A/A env 1.00%, same-binary spread 1.66%).
- **Within the A/A envelope or the 2% floor:** `multi_phase_fork` at 2 slots `-2.65%` (A/A env 4.70%, same-binary spread 4.70%); `multi_phase_fork` at 8 slots `+1.78%` (A/A env 1.98%, same-binary spread 2.48%); `team_handoff` at 8 slots `-1.14%` (A/A env 1.42%, same-binary spread 2.71%).

