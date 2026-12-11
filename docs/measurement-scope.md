# What a run measured, and what its numbers cannot show

Every published page used to repeat the same paragraphs: what a cell is, how the `vs` marks are
decided, what the suite's workload is, and what it cannot show. The pages that carried them were
mostly explanation, the text drifted between pages of the same campaign, and a reader had to scroll
past it to reach a table. It lives here now, once, and each page links it.

This document is about every campaign the toolkit renders; it is not about one workload. What is
specific to a workload - its description, its known blind spots, and one paragraph per engine row
(what the row is, its identity, its caveat) - is declared in the campaign's own suite file
(`benchmarks/suites/<suite>.yaml`: `workloads.description`, `workloads.known_blind_spots`,
`engines_doc`). A page links that declaration instead of quoting it, so the two cannot disagree:
the declaration is the source, the page is the reading.

## A page, top to bottom

1. **Summary** - the hardware, the date, the revision of the measured library, the vendor arm it
   linked, and the host role. Four or five lines; a page recorded on a `development` host carries
   a **provisional** badge there, because its dataset will be superseded by the measurement host's.
2. **Charts** - the profile's chart page for this dataset, or a statement that the campaign
   declares none. A page without charts says so rather than looking like a page that lost them.
3. **Results** - one folded block per family, one table per (family, regime, dtype, order), with
   the **thread budgets as columns** so a row can be read across the budgets the run measured. The
   `f64` and forward-order blocks are open; the other variants are one click away. A short legend
   sits beside the first table, the paragraph on how the numbers were verified and repeated is one
   fold under it, and the CPU set each budget ran on is in the table's own conditions. A verify the
   run narrowed is stated above the tables, not folded, because it changes what they may claim.
4. **Measurement conditions and provenance** - folded at the end: the toolkit and harness
   revisions, the binary hash, the hardware, the guards, the command, and the raw-data path.

Order and grouping are all that changes between a page and its data: every number a run recorded is
still on its page, and the Markdown page remains the source of truth (`check_generated` compares
it, not the HTML).

## A cell

On v2 pages (`timing_policy` version 2), each cell is the median of process medians, ± the sample
SD of those medians; `W` is the median within-process sample SD. All values are milliseconds. These
are descriptive spreads, not confidence intervals. The between-process spread includes the
rotating-order schedule. Legacy v1 pages (`timing_policy` version 1) print each cell as the best
wall time in milliseconds across repeats, with no `±`, `W`, `vs`, or `notes` columns.

Repeated process sets describe observed repeatability under the recorded order schedule; they are
not a paired baseline/candidate experiment and do not establish equal performance between engines.
The numbers describe the revisions that were recorded: they are not a regression claim.

## The `vs` columns

The `vs <row>` column is the rotation-averaged ratio `exp(mean over starts of log(engine median /
<row> median))`, with the per-start ratios beside it: `R > 1` means the engine was slower than that
first-declared row in that start. It removes a row-position effect only under one position effect
shared by the engines and stable across starts, and only where every declared engine has a measured
row (`*` marks a cell where one has no row, so no ratio there is position-balanced). `!` marks a
cell where some engine's own per-start median range exceeds 5% of its median, and `p` a balanced
cell whose estimated position-effect ratio exceeds 1.05. Flagged cells are retained, not discarded;
the between-start variation can exceed the difference being compared.

The `vs` columns mark only differences larger than the spread the run recorded for those two rows
(combined between-start SD, floored at 5%), larger than the sum of the two rows' `±`, larger than
each compared row's `W` and between-start range (max - min of the per-start medians in the run
CSVs, the magnitude behind `!` and `p`), always with the measured library as the subject:

- `🔵 <subject> X faster than <row>` / `🔴 <subject> X slower than <row>` - the subject is the
  first column of the table and the compared row is named in the cell, not only in the column
  header, so a BLAS row and an upstream row cannot be confused when columns are read apart;
- `·` - inside the band, within the rows' `±` or either compared row's between-start range;
- `?` - a row's `W` is as large as the difference: not evidence either way, rerun the cell;
- `(marginal: …)` - a verdict whose largest spread is at least `report_run.MARGINAL` (60%) of its
  difference;
- `-` - that row is not measured in this arm.

The `notes` column carries the cell's warnings: `*` a declared row has no measurement, `!` a
between-start range over 5%, `p` a position effect over 5%, and dispatch-dominated, which means the
row is under 20 us, so 4T/8T pay thread-region start-up. A run recorded below the campaign's timing
baseline reads `·` more generously: there it also covers a ratio within
`timing.baseline.min_verdict_ratio` (see the page's legend for the factor it used).

Per-start ratios and every chronological sample are in the run directory named on the page
(`run*.csv`).

## What these numbers cannot show

- **One host, one moment.** A page compares the rows of one run on one machine. Nothing on it is a
  claim about another host, and a difference between two pages of two hosts is not a measurement
  of either.
- **What was not measured is not printed.** `-` is a row with no measurement, `skipped` is the
  harness saying the case does not apply, and a failed cell is listed in its own table. A table
  that lacks a cell lacks it for one of those reasons, and a page with a failed cell says its
  coverage is incomplete.
- **Unpinned and shared cores.** A profile that declares `pinned: false` ran with no CPU set, so the
  scheduler placed the process; a host with no CPU outside the measured L3 domains has no observer
  side, so the observer audit was not run. Such a page says so in its conditions, and its cells are
  comparable only with runs recorded the same way.
- **Small rows are dominated by dispatch.** Below 20 us a row measures thread-region start-up and
  timer granularity as much as the kernel; the notes say so per cell.
- **Verification is of the output, not of the speed.** A verified cell was shown to compute the
  same thing by the campaign's own criterion (see
  [cross-implementation-verification.md](cross-implementation-verification.md)). Verification says
  nothing about how stable a timing is, and a timed-only cell (a budget or shape outside the
  verification grid) had no such check.
- **The blind spots of a workload are the workload's.** They are declared in the suite file, with
  the workload, and are not restated here: this document would drift from them.
