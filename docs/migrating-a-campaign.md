# Migrating an existing campaign onto the toolkit (and starting a new one)

Survey of the sibling campaigns on 2026-10-16, and the steps that bring each of them onto the same
timing-v2 system as `colmat-benchmark` (named `faer-benchmark` until 2026-11-13). Written so a fresh session can execute it without re-surveying.

## Where the sibling campaigns are today

| campaign | harness | scripts | toolkit | newest page |
| --- | --- | --- | --- | --- |
| `colmat-benchmark` | `fbench` **in the campaign**, links both libraries by path | thin shims over `campaign_toolkit` | pinned in `requirements.txt` | 2026-10-16, timing v2 |
| `tlinalg-benchmark` | `tlbench` **in the measured repo** (`tlinalg-rs/crates/tlinalg-bench`), vendor chosen with `BENCH_VENDOR` | its own copies of `record_run.py`, `report_run.py`, `validate_run.py`, `gen_index.py`, `compare_runs.py`, `publish_report.py`, `campaign.py` | none (`requirements.txt` = jsonschema, pyyaml) | 2026-10-11, v1 |
| `tcontract-benchmark` | same shape (`build_for_tprims_rev.sh`, harness in `tcontract-rs`) | same copied scripts, smaller set | none | 2026-10-09, v1 |
| `cpueinsum-rs` | none yet | none | none | none |
| `tenferro-benchmark`, `tenferro-einsum-benchmark`, `strided-rs-benchmark-suite` | exist on GitHub, not cloned here | own pipelines | none | - |

Both sibling campaigns already declare suites in the shape the toolkit's suite schema expects
(`schema_version`, `id`, `invalidated_by`, `stale_after`, `required_profiles`, `family_groups`,
`workloads`, `runs[0].populations`), because they were written from the same template. What they lack is
the descriptor, the toolkit pin, the v2 evidence contract and the measurement preconditions.

## Status, 2026-10-19

The table above was the state on 2026-10-16; three things have moved since.

- **`tlinalg-benchmark` is migrated.** It has `benchmarks/campaign.yaml`, every script is a thin shim
  over the toolkit, and its pin is on the shared revision. What it lacked was the adoption discipline:
  its `docs/merge-procedure.md` now instantiates `docs/merge-procedure.md` here and its `AGENTS.md`
  links it.
- **`cpueinsum-benchmark` is migrated and has no runs yet.** Its two pin files moved together to the
  revision that carries the median control gate and the ancestor pin check, so its first recording
  starts from the current contract rather than from a stale one.
- **`tcontract-benchmark` is still vendored**: `scripts/record_run.py` is a 380-line copy with no
  `campaign_toolkit` import, so bumping its pin changes nothing and none of the shared behaviour
  (control gate, observer record, pin check, refusal on an unverified grid) applies there. It is the
  one campaign that still needs the migration, and it needs it before it can make any of the claims
  the other two make.

The work for `tcontract-benchmark`, in the order the gap matters: descriptor
(`benchmarks/campaign.yaml` with `build_env: {BENCH_VENDOR: "{vendor}"}` for its vendor selection),
shims in place of the copies, the pin, then a dry `record_run --no-publish` to exercise the build argv
and the harness's v2 surface (`tcbench verify`/`run`), and only then a real run of the newest commit.
Its harness lives in the measured repository, so the v2 CLI has to be extended there first; that is
the same shape the guide's last section describes for `tlbench`.

## Frequency boundary protocol b1

The selected `pinned.sh` must carry the exact line `# boundary-protocol: b1` and implement the
protocol in this repository's `benchmarks/scripts/pinned.sh`. Update it in its owning repository,
keeping its attribution. Each frequency row records the selected absolute path, SHA-256 and `b1`.

The recorder supplies `PINNED_BOUNDARY_FD`, a private duplex descriptor. The shell sends newline
terminated `start` immediately before the measured command, `stop` immediately afterwards (also
on command failure), then `accept` after a successful post-idle gate or `discard` otherwise.
Each marker requires an `ok` acknowledgement. The shell closes this descriptor in the measured
child. Without the descriptor, standalone and verification invocations keep their normal behavior.
A requested boundary channel cannot silently fall back to unpinned execution.

The observer thread waits for `start`, reads periodically only while that window is active, and
acknowledges `stop` only after sampling has ceased. Neither idle gate nor retry waits are sampled;
only accepted attempts are retained. This channel keeps sysfs reading, observer affinity and
sidecar/manifest ownership in Python instead of duplicating that machinery in the shell. It also
avoids parsing delayed or interleaved diagnostic output as control messages. Direct sampler callers
must use `frequency.run_pinned(..., sampler=..., env=...)`; the ungated `Sampler.start()` and
context-manager entry points have been removed so there is only one background sampling loop.

There is no forced initial/final sample: the first read is one sampling interval after `start`.
A cell shorter than the interval can have zero samples. Such a cell is `unmeasured` with a reason,
even without a floor; another cell's statistics cannot make it pass. Every new row includes
`cell_measurements` alongside its aggregate statistics. If every cell has zero samples, the report
says **no measurement produced** and publication is refused. `min_freq_khz` remains strict for
all collected in-cell readings, including startup dips; no warm-up exclusion or grace band applies.

## Steps per campaign

1. **Descriptor** `benchmarks/campaign.yaml` (model: `colmat-benchmark`): `measured` (name, url, pin file,
   extern dir, build script, binary, features or build env, `build_argv`, `pin_env`, `protocol`),
   `identities`, `profiles_file`, `suites_dir`, `data_dir`, `result_dir`, `engines`, `vendor_providers`,
   `external_providers` (a separately built baseline, when the campaign records one),
   `vendor_env`, `csv_columns`, `case_axes`/`case_label`, `page_name` (add `{timing}`), `report`,
   `default_invalidated_by`, `timing: {version: 2}`.
2. **Shims**: replace each copied script with a three-line shim over the toolkit, as
   `colmat-benchmark/scripts/*.py` does (`from campaign_toolkit.record_run import main`), and keep the
   campaign's own `benchmarks/scripts/{pinned.sh,idle_cpus.py}` (the toolkit looks for the protocol in
   the measured checkout or the campaign through `descriptor.measured.protocol`). For pinned
   recording, update that selected copy to boundary protocol **b1** (see below); the recorder
   refuses a legacy copy before any cell and never substitutes the toolkit's script.
3. **Pin** the toolkit in `requirements.txt`
   (`-e git+https://github.com/tensor4all/campaign-toolkit@<commit>#egg=campaign-toolkit`).
4. **Admission and measurement**: the toolkit already derives the measured CPU sets from sysfs, refuses
   a build whose path patch was ignored, refuses to record with CPU boost on or with the observer pinned
   onto the measured L3 domains, and prints the page-to-raw-data mapping. Nothing machine-specific has to
   be copied into the campaign; the profile states the machine facts.
5. **Record the latest commit** of the measured library, both arms where the campaign has vendor arms,
   with the frozen contract (`--prime-ms 250 --reps 5 --aa 3 --statistic median`), then publish. The
   pages carry `-timing-v2`, so the v1 history stays where it is.
6. **CI**: declarations, `validate_run.py` over every manifest, `gen_index.py --check`, and the
   measured repo's own tests.
7. **PR, hosted CI green, merge** - per repository, batching the whole migration of that repository into
   one pull request.

## Toolkit gaps to close first (small, and they belong in the toolkit)

- **Vendor by environment**: `tlinalg` and `tcontract` select the vendor arm with `BENCH_VENDOR` rather
  than a cargo feature. Give `measured` an optional `build_env: {BENCH_VENDOR: "{vendor}"}` that the
  recorder exports for the build, instead of adapting each build script.
- **Harness in the measured checkout**: both campaigns build the harness out of the measured checkout;
  `measured.protocol: measured` already covers the protocol lookup, but the build-argv template should be
  exercised once per campaign in a dry run (`record_run --no-publish`) before the real run.
- **Instances instead of a hand-written grid** (cpueinsum): the suite schema takes an explicit shape
  list, so a campaign whose cases are `tenferro-einsum-benchmark`'s portable JSON instances (168 einsum
  problems, 7 categories, shapes/dtypes/contraction paths, tensors generated zero-filled at run time)
  needs either a generator that writes the population list from those files or a small suite-level
  include. Decide once, then reuse for `strided-rs-benchmark-suite`-style campaigns.

## cpueinsum

`cpueinsum-rs` has no campaign. Reuse `tenferro-einsum-benchmark`'s instances as the workload set, add
`cpueinsum-rs` as the measured library and one reference implementation (tenferro-einsum or strided-rs)
as the second engine row, and follow the steps above. The benchmark suite is defined by the instance
files, so the suite declaration should be generated from them and committed, not hand-typed.

## Fresh-session reproducibility (the part that must not rely on this session's memory)

- CPU sets come from `idle_cpus.py`/`descriptor` (the L3 domain of the measured CPUs) and the observer's
  affinity is checked, so a new session only has to launch the recorder pinned off the measured domain
  (`taskset -c <free cpus>`) and the toolkit refuses when it is not.
- `host.power` records boost (whole-host and per-CPU values, and the `boost_disabled` decision)/governor/EPP;
  the recorder refuses to measure with boost on.
- Every campaign's `AGENTS.md` points at its `docs/rules.md` equivalent, and `colmat-benchmark/docs/rules.md`
  is the model for the runbook text.

## The harness side: what the timing-v2 contract requires of the measured repo

A campaign can be migrated on the campaign side in an afternoon (descriptor, shims, pin, declarations),
but the *harness* must speak the v2 CLI or the recorder stops at its first verify. Measured on
2026-10-16 with `tlbench` at `tlinalg-rs` `f44d1f5`:

```
usage: tlbench info | verify --threads N --n LIST [--batch LIST] [--dtype LIST] [--family LIST]
```

That is the v1 surface. The v2 contract adds, and `colmat-benchmark/fbench` is the reference
implementation of all of it:

| what | v1 (as found) | v2 contract |
| --- | --- | --- |
| `verify` arguments | `--threads --n --batch --dtype --family` | plus `--regime LABEL --csv PATH`, the census below, and on success either the final `all comparisons within tolerance` line (required whenever the arm declares a reference comparison via `--reference-csv`, `--reference-csv=PATH`, or a `*_REFERENCE_CSV` variable in `recorded_env`) or a v2 census matching the canonical `timing_evidence.expected_cells` grid (`regime`, `family`, `dtype`, `order`, `m`, `n`, `k`, `batch`, `row`, `threads`, after any `verify.n`/`verify.threads` narrowing) with no duplicate `(cell, note)` rows, finite diagnostics when diagnostic columns are present, and every row `ok` or a declared `skipped` row carrying its declared reason (`collector.skipped_families` or `*_CELL_OMIT`) |
| verification census | none | one CSV row per (regime, family, dtype, order, shape, batch, engine row, budget) with `status` and `note`, including declared skips |
| `run` statistics | one reduced number per row | `--statistic best\|median`, `--reps M`, `--prime-ms MS`, and the chronological calls in a `samples_ms` column |
| thread budgets | the harness' own choice | per-row `pool_threads` (the harness's own pool; `rayon_threads` is accepted as the historical name) and `vendor_threads` columns that echo the requested budget |
| row rotation | none | rotate the engine rows per process start (`--rotate-rows K`), which is what makes an acceptance comparison position-balanced |
| CSV columns | campaign-specific | exactly the campaign's `csv_columns` (the toolkit refuses a manifest whose columns are missing) |

Worked example for the two sibling campaigns: add the census + samples + rotation + thread readback to
`tlinalg-rs`'s `tlbench` and to `tcontract-rs`'s harness - a PR in each measured repository, with a test
that the census covers every declared cell and that a skipped family is reported rather than dropped -
then the campaign-side migration is finished by recording and publishing.

Also recorded while doing this: campaigns whose build selects the vendor with `BENCH_VENDOR` need no
`measured.features` (the recorder always exports the variable, and the field is now optional), and a
harness whose `info` takes no `--threads` is accepted through the plain-`info` fallback.
