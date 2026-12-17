# Cross-implementation verification

A campaign page says "this implementation is faster than that one". That sentence is only worth
something if both implementations were shown to compute **the same thing**. Today every campaign
gets that from a comparison *inside one run*: the suite carries two rows and the harness compares
them. Once a table's rows are independent implementations - einsum against OMEinsum.jl, tlinalg
against torch - the rows live in different processes and that comparison does not exist.

This document is the contract for the substitute. It is what the Julia arms
(`cpueinsum-benchmark#3`) and the torch arm (`tlinalg-benchmark#17`) will emit, and what
`campaign-toolkit#29` implements. When a suite declaration names more than one arm under
`verify.arms`, `record_run` collects each arm's `verify-*.csv` (and row-major full-tensor dumps
for outputs below `verify.full_tensor_below`), compares cells with `diagnostics.compare_arms` /
`compare_csvs`, records the outcome under `verification:` in `run.yaml`, aborts before timing on
any disagreement, and `publish_report` refuses a failed verification. A single-arm run behaves
exactly as before (no cross-arm claim, no `verification.diagnostics`).

## The five columns

Each arm computes these from its **own output buffer**, outside the timed region, and writes them
to `verify-*.csv` (never to the timing CSV):

| column | definition | what it catches | what it misses |
| --- | --- | --- | --- |
| `sum` | `Σ x_i` | missing terms, scale errors, NaN/Inf | any permutation of the output |
| `sum_sq` | `Σ x_i²` (Frobenius² for a matrix) | the same, without cancellation | any permutation |
| `max_abs` | `max |x_i|` | uninitialised or extreme entries | small errors |
| `weighted` | `Σ w_i x_i` | **element position**: transposes, stride and padding bugs | - |
| `status` | `ok` / `skipped` (reason in `note`) | a case that did not run | - |

`w_i` is a fixed weight in `[0, 1)` derived from the **linear index** `i` in row-major order:

```
h = splitmix64(i * 0x9E3779B97F4A7C15)
w = (h >> 11) * 2^-53
```

`splitmix64(x)` is the standard generator step from state `x` (`z = x + 0x9E3779B97F4A7C15`, then
the two xor-shift-multiply rounds with `0xBF58476D1CE4E5B9` and `0x94D049BB133111EB`, all mod 2^64);
`splitmix64(0) = 0xE220A8397B1DCDAF`. `campaign_toolkit/diagnostics.py` is the reference
implementation (weights, the four scalars, the agreement rule, `compare_csvs`).

`compare_csvs` matches two arms' cells by key columns (`regime family dtype order m n k batch
threads` by default) and reports, per cell, `status` (in one file only, or not `ok`),
`malformed:<name>` (a diagnostic that is absent, blank or not a number - reported, never raised)
or the name of every value that disagrees. A file whose header lacks a key column, or that has
two rows for one cell, is refused: either would merge distinct cells and lose their disagreements.
Comparing a file against itself (identical path, symlink, or hardlink) is also refused; `compare_arms`
enforces the same rule across all arms' `verify-*.csv` files, and refuses a full-tensor dump two
arms share for each cell it actually reads (see the identical-source refusal below). A path that
does not exist, a broken symlink or a symlink loop is not refused by `compare_csvs` itself: the
read raises `FileNotFoundError`/`OSError`, and `compare_arms`, which validates its arm sources
first, refuses it as a `ValueError`.

The constants and the shift are part of the contract: every arm must produce the same `w_i` for
the same `i`, or the comparison is meaningless. Position matters here precisely because these
benchmarks are about strides, layouts, batch axes and transposes - a plain `sum` is invariant
under exactly the mistakes the benchmarks are looking for.

## Agreement

```
|a - b| / max(|a|, |b|, 1) <= 1e-9      for each of the four values
```

Any disagreement fails the verify, and the comparison names the value and the cell. The `1` in the
denominator keeps a near-zero value from making the tolerance infinite.

## The full comparison, for small outputs

Four scalars are a diagnostic, not a proof: an error that preserves them all (a permutation that
happens to preserve the weighted sum, a sign pattern) passes. So for outputs below a declared size
(`verify.full_tensor_below`) the arms additionally dump the full tensor in **row-major order**
(little-endian IEEE-754 `f64` `.f64`, or `.json`/`.txt`, named relative to the arm's verify
directory in the `tensor_file` column of `verify-*.csv`) and compare it entry by entry at
`rtol = 1e-8`, `atol = 1e-10`.

A suite enables cross-implementation verification under `verify:`:

```yaml
verify:
  full_tensor_below: 65536
  arms:
    - name: rust
    - name: omeinsum
      verify_dir: data/verify/omeinsum
```

The arm without `verify_dir` is the arm the current `record_run` records; `--verify-arm NAME=PATH`
overrides or supplies a declared arm's `verify-*.csv` directory (or file) on the command line for a
multi-arm suite. Three hard failures guard this contract:

* **Single-arm / undeclared override refusal:** `--verify-arm` is refused when `NAME` is not
  declared in `suite.verify.arms` or when `suite.verify.arms` declares at most one arm (passing an
  override on a single-arm suite fails instead of being ignored). Every declared `verify_dir` and
  `--verify-arm` path is also checked at plan resolution before building or running `verify`.
* **Identical-source refusal:** `compare_csvs` refuses a file against itself (same path, symlink,
  or hardlink), and `compare_arms` refuses two arms whose `verify-*.csv` files resolve to one file
  (same path, symlink, or hardlink). Two arms sharing one **full-tensor dump** are refused only
  where that dump is read: the dump identity check runs per cell that takes the full-tensor path
  (`full_tensor_below > 0`, both rows `ok`, both `tensor_file`s resolvable, `elements <
  full_tensor_below`), so arms that name one dump under `full_tensor_below: 0` are compared under
  `scalars` and are not refused.
* **`full_tensor:unknown_size` and the `output_elements` escape hatch:** `compare_arms` derives a
  cell's element count from an explicit `output_elements` column in `verify-*.csv` if present, else
  `m * n * batch` (`batch` defaulting to `1`). When `full_tensor_below > 0` and neither is
  available (e.g., `m` and `n` are blank and `output_elements` is absent/blank), the cell fails
  with `full_tensor:unknown_size` rather than silently downgrading to `scalars` (and `validate_run`
  rejects any manifest that omits `full_tensor:unknown_size` or claims `comparison: full` for an
  `elements: null` cell, or omits `full_tensor_rtol`/`full_tensor_atol` when `full_tensor_below > 0`
  or any cell claims `comparison: full`). Non-matrix or contraction suites whose `m`/`n` columns
  are blank should emit the non-negative integer `output_elements` column on each row of
  `verify-*.csv`; when `output_elements < full_tensor_below`, the full-tensor gate runs and also
  verifies that the tensor dump length equals `output_elements`, and when
  `output_elements >= full_tensor_below` the cell passes under `scalars`.

`run.yaml` records what was done:

```yaml
verification:
  diagnostics: [sum, sum_sq, max_abs, weighted]
  tolerance: 1.0e-9
  full_tensor_below: 65536
  full_tensor_rtol: 1.0e-8
  full_tensor_atol: 1.0e-10
  arms: [rust, omeinsum]
  key: [regime, family, dtype, order, m, n, k, batch, threads]
  ok: true
  status: clean
  cells:
    - cell: small/mul/f64/c/4x4/b1/1t
      key: {regime: small, family: mul, dtype: f64, order: c, m: "4", n: "4", k: "", batch: "1", threads: "1"}
      elements: 16
      comparison: full
      agreed: true
      problems: []
```

## What a page may claim

* every timed cell matched a successful verification census **within its own arm** - the existing
  claim, unchanged;
* a page may add that an **independent implementation** agreed on the four diagnostics only when
  the other arm's values were actually compared. The page must not say "verified against
  OMEinsum.jl" when OMEinsum's output was never checked;
* when a case used the full comparison rather than the scalars, the page says so per cell rather
  than in a footnote.

## Why not a hash

Julia, Rust and torch do not produce bit-identical floats for the same contraction, so a hash of
the output is either too strict (exact bytes) or fragile (quantised bytes near a rounding
boundary). Sums with a relative tolerance are order-independent, which is the property a
cross-language comparison needs.

## Test the contract itself

`tests/test_diagnostics.py` carries a unit test: two fake arms whose outputs differ by a permutation
must agree on `sum` and `sum_sq` and disagree on `weighted`. A contract that cannot fail is not a
check.

## The verify grid (#28)

A verify recomputes every case it covers, so its cost is a real constraint on a publication: at
batch 1024 one shape took forty-five minutes on this host, which is longer than the timing pass it
guards and enough to make a whole campaign's shape grid look unaffordable. A suite can therefore
declare the grid its verify runs on, separately from the grid it times:

```yaml
verify:
  n: ["4", "8", "16"]
```

The block **narrows** the declared grid - the recorder refuses a value the declaration itself does
not cover - and the validator compares the census with the cells the run claims to have checked
rather than with the whole timing grid. A population the block does not name (a canary with one
shape) keeps its own shapes.

`verify.threads` names **one** thread budget (it must be one of the measured budgets). The
recorder then runs one verify per population at that budget instead of one per budget; the widest
budget covers the most threaded code paths. The cells at the other budgets are timed only: they
must still appear and succeed, but nothing checked them, and the page says so
("Verification ran at 8T only ... cells at 1T, 4T were timed ... but no verification checked them").
This replaces the earlier rule that refused `verify.threads`: an unchecked number on a page is
acceptable when the page states it, and not acceptable when it is implied to be checked.

```yaml
verify:
  threads: 8
  n: ["32", "64", "512"]
```

`run.yaml` records what was verified under `verification`: `grid` (the declaration), `threads`,
`populations` (the shapes each population's verify ran), `timed_only` (declared shapes no verify
covered) and `status: clean`. The census CSVs stay in `verification_files`. The `verify.families`
axis proposed in #28 is not implemented. Leaving the block out keeps the old behaviour, which is
what every campaign did before.

### The pre-timing verify gate

After each `verify` invocation finishes with exit code 0 and without `MISMATCH` on stdout, the
recorder applies one gate before any timing pass starts:

* **Arms with a declared reference comparison** (`--reference-csv PATH` or `--reference-csv=PATH`
  in `verify_args` / `harness_args`, or a `REFERENCE_CSV` / `*_REFERENCE_CSV` variable in
  `recorded_env` / collector `env`) must print `all comparisons within tolerance`. A clean census
  without that verdict line is refused, so a reference check that did not run cannot pass silently.
* **Arms without a reference comparison** (for example, external collector arms verified across
  arms or checked on their own grid) have no verdict line to print; the recorder instead checks the
  written `verify-<regime>-<t>t.csv` census against the canonical `timing_evidence.expected_cells`
  grid (`regime`, `family`, `dtype`, `order`, `m`, `n`, `k`, `batch`, `row`, `threads`, after
  `verify.n` / `verify.threads` narrowing):
  * no duplicate `(base, note)` rows, no absent declared cells, and no undeclared cells;
  * `status` must be `ok` (with finite values in any diagnostic column `sum`/`sum_sq`/`max_abs`/
    `weighted` that is present and non-blank) or a declared `skipped` row carrying its declared
    reason in `note` per `timing_evidence`'s rules (`collector.skipped_families` must be `skipped`
    with its declared reason; `*_CELL_OMIT` in `harness_env` allows a `skipped` row carrying the
    omission reason; undeclared skips and all other statuses are refused).
