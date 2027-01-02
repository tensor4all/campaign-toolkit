# `campaign-toolkit`

Shared tooling for the tensor4all benchmark campaigns. Five campaigns each
carried their own copy of the same scripts (`record_run.py`, `validate_run.py`,
`gen_index.py`, `publish_report.py`, `compare_runs.py`, `campaign.py`,
`report_run.py`) and the copies had drifted. This package holds that logic once,
parameterised by a per-campaign **descriptor**; a campaign keeps only a thin
`scripts/*.py` shim per entry point, a `benchmarks/campaign.yaml`, and its data.

## Install

```bash
pip install -e /path/to/campaign-toolkit          # local development
# or, from a campaign's requirements.txt, pinned by revision:
#   campaign-toolkit @ git+https://github.com/tensor4all/campaign-toolkit@<rev>
```

The runtime dependencies are `pyyaml` and `markdown` (the site's page conversion).
JSON Schemas are checked by the small built-in validator (`campaign_toolkit.jsonschema_lite`), not by `jsonschema`.

## Rehearsal, and runs that were measured but not accepted

**Rehearsal.** After the build and the verification, and before the first timed cell, the recorder
runs the whole path once in a scratch directory under `target/`: every thread row and population of
the invocation at its smallest shape, with enough cells to cover every family and dtype without
crossing both axes. When the campaign names `measured.order_env`, the harness uses the first
declared order. Each cell gets one short repetition (a v2 campaign: two calls and the fewest
process sets that give a complete engine-order rotation and satisfy the validator), then the
recorder writes the manifest and runs `validate_run` and
`report_run`. A failure stops the job and names the step. Nothing of it reaches a run directory or a
page; `run.yaml` records that it passed (`rehearsal:` toolkit commit, suite, arm, profile, rows,
duration).

**Output directories before long steps.** Every job script creates its output directories before
its first long step through `campaign_toolkit.outputs.ensure_output_dirs` (from shell scripts:
`python3 -m campaign_toolkit.outputs DIR [DIR...]`, which creates them and prints their absolute
paths). The recorder creates the run directory, `logs/`, the results directory (`data_dir`) and the
published-page directory (`result_dir`) before the build; RAM-staged cells create only `result_dir`
and `logs/` before the build and leave `data_dir` absent until copy-back (a rehearsal inside a
RAM-staged run creates `data_dir` empty). Generated `before_after` chain jobs create `logs/`,
`results/` and every cell's `results/<job>/<step>/` in the rehearsal and build jobs before their
command runs, and each cell job checks its own directories before its first pass. `record_run
--rehearse-only` and the rehearsal call the same function: an output directory that cannot be
created fails at step `outputs` before anything is built or timed and writes no rehearsal record.

**Several arms in one job.** One invocation records one arm, so before it times anything it
preflights every other arm of the job: build, verify, cross-implementation comparison and
rehearsal, in a scratch directory. Its full-grid verify covers only the populations of at most 200
cells per thread row, except on a suite with `verify.arms`, whose comparison needs the whole grid; a
mismatch outside the preflighted cells is found by that arm's own verify, before it times but after
the earlier arms have been timed. A failure there means no cell of this invocation is timed. The job's arms are all
the vendor and collector arms the suite declares (for a collector invocation: all its collectors,
so that it never builds the measured binary); a job that records fewer, or records a collector before
the vendor arms, names them with `--job-arms mkl,aocl`. The preflight repeats in every arm's invocation.
The reduced preflight has not been shown to meet #186's wall-time target on a representative pinned
multi-arm job. For a budget check, retain the logs from every invocation of the same job on the
pinned host, with the normal idle and observer guards enabled. Sum each invocation's
`preflight: … other arm(s) took … in total` and its own `rehearsal passed in …` duration (the latter
also appears in the arm's `run.yaml`). The other-arm subtotal already includes the nested
rehearsals; do not add those a second time. Compare the job total against the larger of two minutes
and 2% of the planned measurement time (14.4 minutes for a 12-hour job). Fixture timings and
shared-host measurements with relaxed guards do not establish compliance.

A job therefore records its arms directly, one invocation per arm, with the same job arm list:

```bash
for arm in mkl aocl; do python3 scripts/record_run.py "$profile" "$suite" --vendor "$arm" --job-arms mkl,aocl || exit; done
```

`--rehearse-only` publishes no measurement: it checks the one arm it names and writes a
single-revision rehearsal record (`revisions.library`) for single-revision `campaign-submit`
jobs, for example
`python3 scripts/record_run.py <profile> <suite> --vendor mkl --rehearse-only`. It cannot
satisfy a paired `before_after` chain, whose record must name both `before` and `after`
revisions (see the paired before/after section). It is optional only for a direct
`record_run` call, which preflights the job's selected arms itself.

**Rehearsal records and the submission gate.** A passed rehearsal writes a JSON record under
`<campaign>/target/rehearsals/<profile>/<suite>/<arm>/<revision>.json` (`none` / `no-revision`
when the run names no arm or revision). The record holds the SHA-256 of the suite declaration,
the campaign descriptor and the campaign scripts (build, collector and protocol scripts
included), the toolkit revision, the measured revisions, the arms, the thread rows, the host
and the time. `campaign-submit` and managed chains refuse to submit unless every named suite and
arm has a record on the target host that matches the current files, the target host name, the
submitted thread rows, the measured revisions and the toolkit revision (both the target toolkit
and the submitting toolkit are compared); the comparison names every changed item, and the
report line names the host and time of the rehearsal (`[rehearsal] passed on <host> at
<time>`). The gate matches records to the suites named by `--suite` (or by
`benchmarks/submit.yaml`), so a submission that names no suite is refused unless
`benchmarks/submit.yaml` names the suite, or an override is given. `campaign-submit`
searches `target/rehearsals/` unless `--rehearsal-record PATH` names a record on the target host
(a relative path is resolved against the campaign root). A missing or stale record is refused;
`--rehearsal-override "<reason>"` overrides it only with a non-blank written reason, which is
exported to the job as `CAMPAIGN_REHEARSAL_OVERRIDE` and stored with the run as
`<run_dir>/rehearsal-override.json`.

A suite whose profile belongs to another host (for example an `evo2-zen5-16c` suite on `evo`)
cannot be faithfully rehearsed elsewhere: its CPU sets name CPUs the other host does not have,
and the record names the host it ran on. Pass `--rehearsal-job` to `campaign-submit` (or to a
chain with `--run-pilot`): it submits one short `record_run --rehearse-only` job per requested
suite and arm on the target host (`--time=00:15:00`) and makes the first real job depend on
them with `afterok` (`--kill-on-invalid-dep=yes`), so a failed rehearsal cancels the real job.
For a paired `before_after` chain, `--rehearsal-job` requires a `rehearsal:` block; without it
the chain is refused, because `record_run --rehearse-only` rehearses only `after` (HEAD). When
that rehearsal job passes on the target host it writes the paired rehearsal record itself (both
revisions, the upstream checkout's HEAD when the campaign has one, host, time and file hashes,
plus the job's evidence and receipt). The submit gate refuses a paired record whose evidence or
receipt is missing, non-numeric, or disagrees with the record. This evidence guards against
mistakes (stale or hand-edited records), not against deliberate forgery.
The target-host-only checks - path resolution and existence, `pinned.sh` boundary protocol,
link preflight, saved-run and dependency checks - stay in the preflight of `campaign-submit`.
In a managed chain the pilot and the following cells share one identity hash over the whole
submission flags, so pass the same `--rehearsal-job` or `--rehearsal-override` flags when
resuming with `--pilot-job-id`. The exported override records the matched record's path, host
and time for the run's `rehearsal-override.json`, but those record fields are left out of the
identity hash, so a pilot that refreshes the rehearsal record does not invalidate the resume;
the override reason and the other submission flags still change the hash.

**Measured, not accepted.** When the timing is complete and `validate_run`, `report_run` or the
publication refuses the run, the recorder writes `<run_dir>/STATE`
(`STATE: measured-not-accepted` and the error) and exits **79**. The measurement is on disk. After
the cause is fixed, accept the saved artifacts; no measured value changes, and `acceptance.json`
names the toolkit commit that measured and the one that accepted (identified from the toolkit's
Git checkout or from a pinned Git installation's `direct_url.json`; an installation without Git
revision metadata is refused, both for recording, before anything is built, and for accepting; so
is a saved run that names no measuring commit):

```bash
python -m campaign_toolkit.accept_run <run_dir>
```

A run with failed timing cells is not a complete measurement: if it is refused, the recorder exits 1,
writes no `STATE` and does not block a new submission.

`campaign-submit` lists such runs under the effective campaign's configured results directory
(`data_dir`, falling back to the effective working directory when no descriptor is present) that
match `--suite`, `--arm` / `--vendor`, `--profile` and `--threads` (an axis not given matches every
run), and refuses to submit unless `--remeasure "<reason>"` is given.

**Rows that are already measured.** Accepted or not, a saved row blocks a new submission of the same
suite, cell, host (the `--profile` hardware profile), library revision and vendor arm, under the same
`--remeasure` override. The refused rows are listed on stdout as `[skipped]`. Name the cells with
`--cell` (the syntax of `record_run.py --cells`) and `--threads`; the revision is `--rev`, else the
HEAD of the library checkout on the target, so pass `--rev` when the job checks out another one. An
axis that is not given or cannot be read matches every row. `campaign-submit` cannot narrow what the
job script runs: to measure only the other cells, name them both to the job and to `--cell`. Rows of
a `diagnostic_only` run and of a directory without `run.yaml` (a killed job) are not counted.

**One arm only.** A check of a single arm narrows the job as well, `--vendor mkl --job-arms mkl`;
narrowing the run alone leaves the other declared arms in the preflight. `run.yaml` keeps the
`--job-arms` value in `command`. A binary that links its vendor library statically is recorded under
that one arm, for example `--vendor openblas --job-arms openblas`; `run.yaml` then says
`vendor.linkage: static`, as read back from the harness.

## The descriptor

Every campaign-specific value lives in `benchmarks/campaign.yaml` at the campaign
root, validated against `schemas/campaign.schema.json`. It declares the measured
project (name, url, pin file, checkout, build script, binary, the feature per
vendor arm), which revisions a run records (`identities: [library]` or
`[library, upstream]`), the profiles/suites/data/result directories, the engine
name -> provider map, the vendor providers (mutually exclusive BLAS/LAPACK arms) and the
external providers (a baseline linked against a separately built library), the published-page
name template, the default invalidated paths, the CSV columns (and, for a campaign whose harness measures
one, the extra `case_axes` that identify a cell and the `case_label` a report and a
comparison print it as), and the strings the index and report headers print. The package
itself holds no campaign's specifics.

A campaign's entry points are its `scripts/*.py` shims:

```python
from campaign_toolkit.gen_index import main
if __name__ == "__main__":
    sys.exit(main(root=pathlib.Path(__file__).resolve().parent.parent))
```

Each is also runnable directly, with `CAMPAIGN_ROOT` naming the campaign:

```bash
CAMPAIGN_ROOT=/path/to/campaign python3 -m campaign_toolkit.gen_index --check
```

Console entry points (`campaign-record-run`, `campaign-validate-run`,
`campaign-gen-index`, `campaign-publish-report`, `campaign-compare-runs`,
`campaign-report-run`, `campaign-descriptor`,
`campaign-validate-declarations`, `campaign-union-index`, `campaign-sync-pins`,
`campaign-stack-status`, `campaign-trend`, `campaign-check-generated`,
`campaign-check-pin-recorded`, `campaign-link-preflight`, `campaign-quiet-cell`,
`campaign-submit`, `campaign-check-suites`, `reclass`, `campaign-reclass`) are declared in
`pyproject.toml`.

## Static check of suites

`campaign-check-suites` (and `python3 -m campaign_toolkit.check_suites`) checks a campaign
repository or one or more suite files in seconds, with no build, measurement or benchmark host:

```bash
campaign-check-suites /path/to/campaign
campaign-check-suites /path/to/campaign/benchmarks/suites/suite.yaml
CAMPAIGN_DESCRIPTOR=benchmarks/campaign-b.yaml campaign-check-suites /path/to/campaign
```

It reports every problem of every suite with its file and key, and exits non-zero if any
fails. The same static functions run in `record_run` before it builds or times anything, so a
suite the check accepts is not refused by the recorder for a file-only reason, with one
deliberate exception: a suite with a measured engine and an external collector but no vendor
entry passes the check (a collector run is accepted), while a default non-collector
`record_run` still refuses it for the missing vendor; a collector-only suite selects its
collector automatically. The shared rules cover suite and descriptor schema, profiles, engines
and vendor arms, `{vendor}` in `measured.build_argv`, external collectors, feature names,
populations, regimes, shapes, dtypes, orders, thread budgets against the profile, `verify`
grids/arm paths, and the campaign paths that must exist.

CI requirement: a campaign repository must run this check on every suite, once per descriptor.
A repository with several descriptors names each one with `CAMPAIGN_DESCRIPTOR` (usually
`benchmarks/campaign-<name>.yaml`; cpueinsum-benchmark keeps `benchmarks/<name>/campaign.yaml`).
Wired today: colmat-benchmark, tlinalg-benchmark, tcontract-benchmark (all four descriptors)
and strided-rs-benchmark-suite. Not wired yet (tracked in #243): cpueinsum-benchmark (5
descriptors, 16 suites; its CI runs only `campaign_toolkit.declarations` at pin e3d315ec),
pencil-benchmark (2 suites, pin 6f2135c9) and tenferro-benchmark (no campaign-toolkit
descriptor; #726 was closed unmerged). tcontract-benchmark's
`benchmarks/suites/{per-shape,tcbench}.yaml` are in no descriptor's `suites_dir` and are not
checked (v1 evidence frozen).

## Recording a run

Campaign briefs and measurement reviews follow the [measurement-acceptance rule](docs/measurement-acceptance.md).

A campaign records a run through `record_run` (its `scripts/record_run.py` shim). A suite that
declares no vendor engine is recorded without a vendor selection, and its manifest omits the
`vendor` block entirely (absence, not null). A suite that measures an engine whose provider is
neither the measured library nor a vendor library is refused unless
`--external-provider-json PATH` supplies that provider's collected identity with a non-empty
`commit`: nothing is published from an arm whose revision cannot be stated. The entries are a JSON
list of `{name, version, commit, path, note, tag, sha256}`, merged into the manifest's `providers`
and printed on the page's provenance section independently of Cargo-dependency provenance, so an
external baseline's revision is visible even when it is not a Cargo dependency. Each accepted cell
in `threads.frequency.rows.<t>.cell_measurements` records its own in-cell frequency readings (the
lowest measured CPU per sample, kHz) in `freq_khz_samples`; older manifests omit the field.

### External-collector arms (`external_collectors` / `--collector`)

An external baseline that runs in its own interpreter or process rather than inside the measured
binary (for example a Python PyTorch runner or a Julia runner) is declared under
`external_collectors` in `benchmarks/campaign.yaml`, keyed by a provider name listed in
`external_providers`:

```yaml
external_collectors:
  torch:
    command: ["python3", "scripts/benchmark_torch.py"]
    env:
      OMP_NUM_THREADS: "{threads}"
      MKL_NUM_THREADS: "{threads}"
    skipped_families:
      full_piv_lu: "PyTorch has no full-pivoting LU API"
    optional: true
```

Recording with `--collector <name>` skips `build_script` and `link_preflight`, resolves `command`
against the campaign root (`{python}` expands to the recorder's Python interpreter), scrubs
ambient `vendor_env`, injects the collector's per-row `env` (substituting `{threads}`), and invokes
`command` through the campaign's pinned/idle protocol with the same `info` / `verify` / `run` CLI
contract as the measured harness. A suite may narrow a collector arm's families with
`runs[].collector_families`; families listed under `skipped_families` must be emitted as
`status=skipped` carrying the declared reason in `note` (and validate as declared skips under
timing v2, including at unverified shapes). The manifest records `collector:` and hashes the
collector script in `binary.sha256`.

### Which CPUs a thread row runs on

A suite's `cpu_sets` pairs each of its `threads` with the measured CPUs, by position. It is
either one list or a mapping from a profile name to a list:

```yaml
runs:
  - threads: [1, 4, 8]
    cpu_sets:
      zen5-cpu: ["4", "4-7", "4-11"]   # this suite's choice on zen5-cpu
    # zen2-cpu is not named, so its own thread_rows decide: 1T 0, 4T 0-3, 8T 0-7
```

`record_run` takes, for the run's profile, the suite's entry for that profile; else, when
`cpu_sets` is one list, that list (on every profile, as before mappings existed); else the
profile's `thread_rows`, and a thread count the profile has no row for is refused. It prints
which of the three decided. One list cannot be right on two machines, so `declarations`
fails a suite whose single list serves more than one profile, and names the mapping to write
instead: the list goes under the profile it was written for, and the CPUs it records there do
not change.

`threads` is the grid every listed profile measures. A row only one machine has - a
whole-machine budget such as evo2's 16T, one thread per physical core - goes in
`profile_threads`, which replaces `threads` for the profile it names and leaves every other
profile's rows where they were:

```yaml
runs:
  - threads: [1, 4, 8]
    profile_threads:
      evo2-zen5-16c: [1, 4, 8, 16]     # evo2's thread_rows pin 1 / 0-3 / 0-7 / 0-15
    cpu_sets:
      zen5-cpu: ["4", "4-7", "4-11"]   # zen5-cpu still measures 1/4/8T here
```

A named profile's budgets are pinned by its own `cpu_sets` entry (paired by position with its
`profile_threads` list, or with the profile's resolved budgets when a population scopes its own
`threads`) or else by its `thread_rows`; `cpu_sets` must then be a mapping, and `declarations`
fails a budget that neither declares. `record_run` measures the profile's own grid by default,
and `validate_run` and the index judge a run's coverage against it, so an earlier run without the
new row stays as a `partial` run rather than being displaced.

A population may also scope itself to some hardware profiles and/or to its own thread budgets.
`profiles` lists the profiles that measure the population (absent means every profile the suite
lists), and `threads` replaces the suite grid for that population (absent means the profile's
grid from `threads`/`profile_threads`):

```yaml
runs:
  - threads: [8]
    cpu_sets:
      zen5-cpu: ["4-11"]
    populations:
      - regime: batch-small
        groups: [factor, decompose]
        n: ["4", "8", "16"]
        batch: [1024]
      - regime: householder-scaling
        groups: [householder]
        n: ["512x256", "1024x256"]
        batch: [1]
        profiles: [evo2-zen5-16c]
        threads: [1, 4, 8, 16]
```

The suite-wide thread grid for a profile is the union of its base grid and the `threads` of the
populations that profile measures; an arm narrowed by `vendor_families`/`collector_families` only
inherits budgets from the populations it still declares. A `cpu_sets` entry for a profile is paired
by position with that same resolved grid, so `check_cpu_sets` refuses a list whose length or CPUs do
not match every budget the profile actually measures. A single shared `cpu_sets` list cannot name
positions for budgets that only a population adds; write `cpu_sets` as a mapping from profile to
list when population `threads` widen the suite grid. A recording writes the effective `threads`
list into each population of `run_spec.populations` (including populations that inherit the grid),
and timing v2 evidence, coverage and joins read it there; a manifest without the field keeps the
older behaviour of timing every population at `threads.counts`. `--threads` and `--regimes` narrow
the recorded populations to the budgets and regimes actually selected, and drop populations left
with none.

### The CPU set a row was actually given (`measured.require_allocation`)

A row's `cpu_sets` entry is a claim about placement, and on a Slurm host the scheduler, not the
profile, decides where `-c <threads>` lands (colmat-benchmark#172). With `require_allocation: true`
in the descriptor's `measured` block the recorder reads the `<csv>.affinity` sidecar the harness
writes beside every CSV (`observed_cpus`: the `Cpus_allowed_list` of `/proc/self/status` read inside
the measured process; `placement`: `declared` if the wrapper pinned the process to the profile's list,
`allocated` if the scheduler placed it) and records `threads.allocation` in the manifest. Per row it
holds the declared list, the recorded list, who placed it, the per-NUMA-node counts (from
`host.numa.cpulists`) and the problems found. A row is a problem when any cell's set differs from the
declaration, when the cells disagree, when a cell reported nothing or did not say who placed it, or
when the recorded set breaks the NUMA symmetry rule (used nodes within one CPU of each other, no empty
node between the first and last used). The page prints the line next to the CPU set and warns on a
bad row. A run with a bad row is recorded, its page is generated, the recorder exits 1 and
`publish_report` refuses it. Without the flag the CPU sets stay claims and the page says "not recorded",
unless the harness's sidecars are committed next to the CSVs: `report_run` rebuilds the judgement from
them, so a dataset recorded by a toolkit older than the judge is still scored instead of re-measured.

`require_allocation: true` also requires *who placed the process* (colmat-benchmark#176): a profile's
`placement` key (`allocated`, the default, or `declared`) is the placement every cell's sidecar must
report, and a cell that says otherwise is a problem, so a campaign cannot publish `declared` rows under
a flag that says they should not. `allocated` means the harness launched the measured command through the
site's placement (`srun -c <threads>`); `declared` is a profile's explicit withdrawal of that guarantee
(it pins with `taskset`) and its page says "declared set". The recorder exports the profile's value as
`PINNED_PLACEMENT` for the protocol script and records it as `threads.allocation.required_placement`.

### Before recording on a new host

Three things the first `zen2-cpu` smoke (tensor4all-meta#76, 3.3) had to learn:

- **Confine the observing side, every thread of it.** The recorder refuses an observing
  process that may run inside a measured L3 domain. `taskset -pc <observer> <pid>` moves one
  thread only: an agent's other threads stay on the measured cores and the audit names them.
  Use `taskset -apc <observer> <pid>` (all threads) on the driving agent, then
  `python3 -m campaign_toolkit.observer_audit --observer <observer> --confine` for the rest.
- **Timing v2 needs `--aa` at least the engine count, and a multiple of it.** One process set
  per engine-order rotation: with three engine rows (`--vendor openblas` in faer) `--aa 2` is
  refused and `--aa 3` passes; with two rows, `--aa 2` or `4`.
- **`--shapes` must cover the suite's `verify` grid.** A suite's `verify.n` may narrow the
  shapes the verify runs on, never widen them, so a `--shapes` filter that leaves out a shape
  `verify.n` names is refused. A smoke asks for the `verify.n` shapes (tlinalg: `4,8,16`), not
  for one shape.

### A host that cannot pin

A host without a CPU affinity interface (macOS) cannot pin a measured process, so a pinned
profile is refused there. Such a host gets a profile declaring `pinned: false` and no
`thread_rows` (`apple-m4max`). Its runs record `threads.pinned: false`, every CPU set as
`unpinned`, no observer block and no idle policy under `guards`, because the protocol script
runs the command unpinned and ungated off Linux. `validate_run` refuses a manifest whose
`threads.pinned` disagrees with its profile. Pages say **unpinned** in their header, the index
marks the profile `(unpinned)`, the site says it is not comparable with the pinned profiles,
`compare_runs` refuses a pinned/unpinned pair and two runs recorded on different hosts (before
and after must be measured on the same machine), and an unpinned run adds no trend point.

### The link preflight: a missing library fails in seconds, not at the build

`campaign-link-preflight` (`python3 -m campaign_toolkit.link_preflight`) checks that every
shared library a campaign links can be **linked** with the build's own search paths and
**loaded** with the runner's own loader path, before anything is built or measured. It is not
an `ldconfig` lookup: for each arm of `benchmarks/link-preflight.yaml` it compiles an empty
`fn main() {}` with the same `rustc`, `RUSTFLAGS` and linker the build uses, the arm's `-L`
directories and its libraries forced into `DT_NEEDED`, then resolves the result with `ldd`
and runs it under the arm's `loader_paths` (or its `-rpath`). One arm takes well under a
second.

```yaml
arms:
  mkl:
    source: harness/build.rs (feature link-mkl)   # the build logic this arm mirrors
    when: {vendor: mkl}                           # record_run checks it for this arm / feature
    env:
      MKLROOT: {required: true, default_glob: "/opt/intel/oneapi/mkl/*"}
      MKL_THREADING_LIB: {required: true, default_glob: "/opt/intel/oneapi/compiler/*/lib/libiomp5.so"}
    search: ["$MKLROOT/lib", "dirname:$MKL_THREADING_LIB"]
    libs: [mkl_intel_lp64, mkl_intel_thread, mkl_core, iomp5]
    rpath: true
    fix: {iomp5: "export MKL_THREADING_LIB={path}"}
```

A failure names the missing soname, every directory searched, where the library actually is
(when it is somewhere on the host), and the one variable to set; the exit code is 1 (2 for an
unusable declaration):

```
  FAIL followup-mwe  [mwe/cpu_followup/build.rs (feature system-mkl)]  (0.041 s)
       missing:  the linker cannot find libiomp5.so (-liomp5)
       searched: /opt/intel/oneapi/mkl/2026.2/lib ($MKLROOT/lib); LIBRARY_PATH=(unset); the linker's default directories
       found:    /opt/intel/oneapi/compiler/2026.2/lib/libiomp5.so
       fix:      export LIBRARY_PATH=/opt/intel/oneapi/compiler/2026.2/lib${LIBRARY_PATH:+:$LIBRARY_PATH}
```

`record_run` runs the arms that apply to the run (`when.vendor` = the vendor arm,
`when.feature` in the build features, or no `when`) before its CPU checks, lock and build,
refuses the run if one fails, and keeps the report as `link-preflight.json` in the run
directory. A campaign without the file is unaffected. A periodic refresh runs the whole file
once per host and profile at its start and keeps `--json`/`--log` with the campaign evidence:

```bash
campaign-link-preflight --config benchmarks/link-preflight.yaml --profile zen5-cpu \
    --json evidence/link-preflight.json --log evidence/link-preflight.txt
```

## Hardware profiles

A profile is a fact about a machine, not about a campaign, so the library lives
here (`campaign_toolkit/profiles/<name>.yaml`) and a campaign names the profiles
it measures in `benchmarks/profiles.yaml`:

```yaml
schema_version: 1
profiles:
  - zen5-cpu                 # resolved from the toolkit
  - evo2-zen5-16c            # resolved from the toolkit, with repository-side overrides below
  - name: some-one-off       # or declared inline, for a machine only this campaign uses
    cpu: ...
    logical_cpus: 8
    l3: "0-7: 8 MiB shared"
overrides:                   # optional; repository wins per top-level field
  evo2-zen5-16c:
    min_freq_khz: 2850000
```

Editing a shared profile therefore reaches every campaign that measures it; the
run manifest still records what the host actually reported, so a recorded run is
unaffected by a later profile edit. When a campaign needs campaign-local fields
(such as `min_freq_khz`) on a profile resolved by name, the optional top-level
`overrides` mapping merges them on top of the shipped profile (repository wins
per top-level field; fields not overridden come from the shipped file; unknown
profile names and unknown override keys are refused).

A profile may also declare `slurm` (class nice bases and the class C begin/end window used by
`campaign-submit` and `reclass`; defaults A/B/C = 10000/20000/30000, C begin 22:00, end 08:00),
`smt` (how SMT siblings are numbered) and `thread_rows` (per
thread count, the measured CPUs and the observer's CPUs). `zen5-cpu`, `zen2-cpu` (EPYC
7702P, 64C/128T, measurement role) and `xeon9242-cpu` (Xeon Platinum 9242, 96C, 4 NUMA nodes,
measurement role) do. A multi-node profile also states its NUMA conditions in `numa`: how a row
is placed (`pin`), the memory-policy wrapper if any (`numactl`) and the automatic NUMA balancing
setting (`numa_balancing`), which every run records beside the node layout
(`host.numa.balancing`). `campaign-validate-declarations` checks the rows (a measured core appears once; the observer shares no CPU with a measured core or its SMT
siblings), and the idle gate, `pinned.sh` and `record_run` (for a suite that does not name
the profile in its `cpu_sets`, above) read them:

```bash
benchmarks/scripts/pinned.sh --dry-run --profile zen2-cpu --threads 4   # prints, runs nothing
benchmarks/scripts/pinned.sh --profile zen2-cpu --threads 4 -- COMMAND  # the measured set from the row
```

The dry run prints the `taskset` line, the measured CPUs, the CPUs the idle gate checks (SMT
siblings included) and the observer's CPUs. Without `--profile` the siblings and the observer
come from the live topology, and `pinned.sh CPUS -- COMMAND` works as before.

## The stack

`stack/stack-pins.yaml` says which revision of each measured library the campaigns measure
(`{crate, version, tag, commit}`, git dependencies by commit) and which benchmark repository
carries which pin. A repository's `pins/*.rev` are generated from it, and CI checks them:

```bash
campaign-sync-pins                # write pins/*.rev of the repository in the cwd (comments are kept)
campaign-sync-pins --check        # write nothing; exit 1 naming each pin that is missing or differs
campaign-stack-status             # the daily patrol: one Markdown row per repository (pins, newest run, CI)
```

A library's revision is the *target* of the next campaign; a repository's pin is what its pages
were measured at, and the pin-recorded gate refuses a pin no publication was measured at. Until a
repository records the target, its `consumes` entry carries `measured: <commit>` and a `note`:
the pin must equal that hold, `campaign-sync-pins` and `campaign-stack-status` print it beside the
target, and the change that records the target and moves the pin drops it.

`campaign_toolkit/stack/stack-pins.yaml` is the copy an installed toolkit reads (`--stack`
overrides it); a test fails if it differs from `stack/stack-pins.yaml`, which is the one to edit.
`campaign-stack-status` looks for the checkouts beside the toolkit checkout (`--checkouts DIR`),
asks `gh` for the CI state of `main`, and fills a cell it cannot with a reason.

## Host information

`python -m campaign_toolkit.hostinfo --json` prints what decides whether two measurements are
comparable: boost, governor, amd-pstate mode, platform profile, SMT, the NUMA layout (a Zen 2
host's NPS setting) and its automatic balancing setting, the SMT sibling map, the L3 domains,
and the toolchain. A missing sysfs file is `null`. `record_run` writes `host.power.smt`, `host.numa` and `build.toolchain` from it
into every new manifest; they are optional in the schema, so older manifests still validate.

Boost is judged by one function, `hostinfo.boost_decision`, which the recorder's refusal, the
index's **boost-on** mark and the pages' power text all call. Every online CPU's own
`cpuN/cpufreq/boost` decides when each online CPU has one: all `0` is boost off, any other value
is boost on and the message names those CPUs. Where an online CPU has no per-CPU file (or the
manifest predates them) the whole-host `cpufreq/boost` decides, `1` being on, as before; the two
are never mixed. A manifest records both and the decision:

```yaml
power:
  cpufreq_boost: '1'                  # whole host, raw, meaning unchanged
  cpufreq_boost_per_cpu:              # absent where there is no online list or per-CPU file
    online: 0-15                      # /sys/devices/system/cpu/online as read
    values: {'0': '0', '1': '0', ...} # one per online CPU, raw; null where a CPU has no file
    were_all_zero: true
  boost_disabled: true                # the decision; absent where no boost switch is exposed
```

## Add a bench host

The bench hosts are one table in `campaign_toolkit/hosts.yaml`; `evo2` is the first entry and the
default. Each entry has a short name, an SSH route (a local `~/.ssh/config` alias, optionally
overridden by the environment variable named in `ssh_route_env`), the expected hostname, the
hardware profile name, the work root and notes. No network address belongs in the repository.
`python3 -m campaign_toolkit.hosts --list` lists the names and
`python3 -m campaign_toolkit.hosts --host <name> <field>` prints one field
(`ssh_route` resolves the environment override, and `--check-hostname OBSERVED` checks the
hostname). `campaign-submit` uses `--host <name>` to select an entry (the default is `evo2`),
`--ssh-route` to override its route, and its work root for the `~/work/<campaign>` default. The
table's `hardware_profile` is descriptive: a profile is never injected implicitly, so pass
`--profile` (or set `profile:` in the config/chain YAML) explicitly. Route precedence is CLI
`--ssh-route` > CLI `--host` > config `ssh_route`. The target hostname from the path-resolution
read is checked against the table on every submission, including a route-only `--ssh-route` or
config route that names a table entry. A rehearsal record or comparison from another host is
refused.

To add a bench host, in this order:

1. Add one entry under `hosts:` in `campaign_toolkit/hosts.yaml` with `ssh_route` (the local SSH
   config alias), optional `ssh_route_env`, `hostname`, `hardware_profile`, `work_root` and
   `notes`.
2. Configure the SSH route on the submitting machine in `~/.ssh/config` (or set the environment
   variable named by `ssh_route_env`, for example `EVO2_SSH`); do not put an address or key in
   the repository.
3. Keep the existing hardware profile name for a second machine of the same type (for example
   `evo2-zen5-16c-smt-off`); the hostname recorded in each row tells the machines apart. Add a
   profile only when the hardware itself differs, and pass it with `--profile` (or in the
   config/chain YAML); the table's `hardware_profile` is descriptive and is not injected.
4. Check the table and hostname on the new machine:
   `python3 -m campaign_toolkit.hosts --host <name> --check-hostname "$(ssh <route> hostname)"`.
5. Rehearse on the new host (`record_run <profile> <suite> --rehearse-only`, or
   `campaign-submit --host <name> --profile <profile> --rehearsal-job`): a rehearsal record from
   another host is refused, so the new machine needs its own passed record.
6. Run the first-run smoke comparison on both machines:
   `python3 scripts/new_host_smoke.py --host-a evo2 --host-b <name>`. It submits one short
   `--exclusive` Slurm job per host on the default `perf` partition (through the toolkit's
   `sbatch` argv builder, at most 60 minutes). Inside the job it compiles the self-contained C
   program in a temporary directory and runs the same GEMM, QR and small-operation cells at 1, 8
   and 16 threads, five separate launches each, pinned with `taskset` behind an idle gate. Every
   row records the hostname, CPU MHz, nproc, boost state and governor; the output prints those
   per host plus the median and the ratio per cell. `--rehearse` checks the program locally
   without contacting a host or Slurm.
7. Keep weekly runs on `evo2` so their history stays comparable; give the new host new jobs.
   This repository installs and changes nothing on any host: Slurm, accounts and keys of a new
   machine are configured separately.

## The result index, the history and the site

`campaign-gen-index --write` writes two files into the result directory:

- `INDEX.md`: one row per `(suite, profile, vendor arm)` with the page measured at the
  reference revisions (every recorded identity: the library pin, and for a campaign that
  records a baseline the upstream commit or tag), or `missing`. A page is listed once, keyed
  by its path.
- `HISTORY.md`: every other page, newest first, grouped by the revisions it measured.
  `INDEX.md` links it in one line at the top.

`--check` checks both files, and fails closed on the pin (`campaign_toolkit.pin_recorded`): at
least one publication must have been measured at the pins (every recorded identity), and the
newest publication must be one of them. Moving a pin ahead of its recording therefore fails CI,
with a message naming the pin and the two ways out: record a publication at the pin, or keep the
pin at the last measured revision. There is no flag to switch this off.

A timing cell whose command fails does not cost the run (#163). The recorder archives the cell
(the harness's `pinned.sh`, where it has the #163 change, keeps stdout, stderr, the status and the
guard snapshot in a `<csv>.failed.*` directory (the recorder's own fallback is `<cell>.failed`) and exits 76; with a protocol script that predates it,
the recorder archives what it captured, which is stderr and the status - such a script discards the
child's stdout itself, and this repository's own `benchmarks/scripts/pinned.sh` is one), records it
under `failed_cells` in `run.yaml` with its status and whether it ended in an exit or a signal
(137 is SIGKILL, what the OOM killer sends), and goes on to the next cell. It never re-runs a failed
cell, and a status 75 (the idle guard found no valid run) still stops the run. The report opens with
a banner and carries a **FAILED cells** table, marks every group that lost a process set, and a group that lost all of
them gets a `FAILED` section instead of no section: a reader can tell "measured and broke" from
`n/a`. A run with failed cells validates, but is never `full` coverage, so it publishes only where no
`full` page exists and never displaces one. A v2 group left with fewer than two process sets publishes
no numbers (no spread exists), and the report says so; a group that lost any set says its row rotation is
incomplete, so its `vs` ratios no longer remove a row-position effect. The bound: if
**every** timing cell of the run failed (`aa x populations x thread rows`), nothing is recorded and
the recorder stops, because that is a build or environment problem, not one bad cell.

`campaign-check-pin-recorded` runs the same rule on its own. Without arguments it reads the
campaign (`CAMPAIGN_ROOT`, `CAMPAIGN_DESCRIPTOR`). For a tree the descriptor does not describe it
takes the evidence directly: `--pin pins/x.rev --evidence GLOB --commit-field KEY
[--time-field timestamp] [--page TEMPLATE]`, where each file matching the glob (JSON or YAML) is a
publication, the fields are dotted keys, and `--page` (a `str.format` template over the file's
top-level fields plus `commit`) names the page a file needs to count. A file without a commit or a
time is a failure, not skipped.

`python -m campaign_toolkit.site --root <campaign>` writes the campaign's site into the
result directory: `index.html` with one section per hardware profile (in the order of
`benchmarks/profiles.yaml`; each section opens with one line naming the pin, the measurement
dates, the power state and the toolchain of its runs), an HTML copy of every result page
beside its `.md` (linked from the landing page and the history; the GitHub blob is its
"source" link), and `history.html`, whose list of older pages is the same set as
`HISTORY.md`, followed by the log of publication commits. The current page of a cell is the
index's own rule (`gen_index.split_pages`), so the site and the index agree. The conversion
uses the `markdown` package.

### Joining per-thread-count runs into one published page

When a campaign splits one `(suite, profile, vendor)` measurement across separate jobs recorded
with `record_run --no-publish` (for example one Slurm job per thread budget: 1T, 4T, 8T, 16T),
pass all N archived run directories to `publish_report` to publish them as a single page without
duplicating the raw CSV evidence:

```bash
python3 scripts/publish_report.py <run_dir_1t> <run_dir_4t> <run_dir_8t> <run_dir_16t>
# or via the installed console script:
campaign-publish-report <run_dir_1t> <run_dir_4t> <run_dir_8t> <run_dir_16t>
```

Single-run invocation (`publish_report <run_dir>`) is unchanged. For multi-run publication:

- Every constituent run directory must pass the exact same single-run gates as `publish_report
  <run_dir>` (`validate_run`, allocation, frequency, cross-implementation verification,
  `quiet_cell`, non-diagnostic, clean committed revisions).
- Cross-run checks fail closed before anything is written if runs mix suite, hardware profile,
  vendor/collector arm, library/upstream/harness/toolkit revision, measured binary SHA-256,
  timing policy, host/power state, or grid axes; if any thread count or CSV cell is duplicated;
  or if any thread count declared by the suite for that profile is missing.
- The runs are ordered canonically by the suite's declared thread order regardless of CLI
  argument order, rendered into one combined page whose header names all archived source run
  directories (`<!-- generated from joined runs: ... -->`), and indexed by `gen_index --write`
  with full coverage. `check_generated`, `gen_index`, `figures`, `trend`, and `site` read the
  archived source runs directly from that header. For a joined page, bare `check_generated`
  checks only the provenance header and archived manifests; it does not compare the body. It
  re-renders the joined page byte for byte only when the page or one of its source runs changed
  since `--base` (or under `--all` / matching `--run`), so existing joined pages stay stable
  across renderer changes. A body edit is therefore caught by `--base <ref>` (uncommitted
  changes with `HEAD`; use a pre-change ref such as `origin/main` for a committed edit),
  `--all`, or a matching `--run`, not by bare `check_generated`.

### The order of a result page

A page is read top to bottom as: a five-line summary (hardware, date, library revision and
version, vendor arm, host role -- a run on a development host is marked **provisional**), the
charts (or the link to the profile's chart page), then the tables -- one per
`(family, regime, dtype, order)`, the thread budgets side by side as columns, each family in a
`<details>` block with the campaign's default variant (`f64`, forward order) open, and the method
paragraph (verification, repeat schedule) one fold under the legend -- and, folded at the end, the
measurement conditions and provenance the run recorded. The prose every page
would otherwise repeat word for word (what a cell means, how a `vs` mark is decided, and what
these numbers cannot show) is `docs/measurement-scope.md`, linked from each page on `main`; the
prose specific to one suite stays in its declaration, which the
page links too. The Markdown is the source of truth -- the site renders it, and `<details>` is the
only HTML-only addition -- and no number is computed for the page: the order and the grouping
changed, the cells did not.

## Charts, trends and the generated-file check

### A throughput series names its runs, not its positions

A `figures.throughput` series selects the runs it draws from by the runs' own recorded metadata:

```yaml
tiers:
  colmat-kernels: daily
  colmat-kernels-large: large
series:
  - {engine: colmat, tier: [daily, large], vendor: mkl}     # daily and large-tier MKL runs
  - {engine: lapack-openblas, tier: daily, vendor: openblas}
```

`tier` comes from the chart config's `tiers:` mapping (suite id to tier name) or the suite
declaration's `tier:` field (no tier vocabulary is hard-coded in the package), `vendor` is the run's
vendor arm, and `suite` (a suite id) narrows further; each field takes one value or a list, every
named field must match, and a run that records its engine rows must carry the series' engine. The
thread panels are the thread counts those runs measured for that family, so no panel can name a
budget nobody measured (a `budgets` list, if present, only restricts them). A series that names no
selector keeps the historical `run: [0, 3]` positions; that form is a fallback, because it draws a
different line when the run list is ordered differently. A series that matches no run prints a
``Series `<name>` matched no run.`` note on the chart page instead of disappearing silently.

### Renaming a suite or an engine

A recording is never rewritten, so a run recorded before a rename keeps its directory, its
manifest, its CSV rows and its report under the old names. The descriptor maps them:

```yaml
aliases:
  suites: {faer-kernels: colmat-kernels}     # historical suite id -> current id (a suites_dir file)
  engines: {faer-fork: colmat}               # historical engine/provider name -> a key of engines
  suite_sha256: {<recorded sha>: <sha of the renamed file>}   # only when the rename changed names only
  report: {provider_label: faer rows}        # report labels as a pre-rename run printed them
```

A run recorded under a historical suite id is rendered, by `report_run` and by `check_generated`
alike (`report_run.declaration_for`), against the declaration it recorded: the blob whose sha256
is its `suite_sha256`, read back from git. If that exact file is unreachable, `report_run`
refuses to write, and `check_generated` compares against the newest file under the historical id
(it writes nothing). It is
rendered with the `aliases.report` labels. So an old run's report still regenerates byte for
byte and its numbers stay checked. A campaign without `aliases` renders against the current
declaration, as before. Reading the recorded declaration back needs the repository's history (`fetch-depth: 0` in CI);
without it, or without git, `report_run` and `check_generated` refuse such a run with that cause
instead of rendering it against the renamed file. A `suite_sha256` entry is the
campaign's assertion that only names changed; the toolkit does not compare the two grids.

A rename rewrites the suite file, so without `suite_sha256` every run recorded under the old file
reads as measured under another declaration: the validator skips its declaration-derived checks and
`candidate` refuses to compare it with a run recorded after the rename. The entry states that the
old declaration and the renamed file declare the same grid. It holds only while that file is byte
for byte the same; a later edit gives it a new hash and the old runs read as drifted again.

The readers that look a name up (`find_suite`, `suite_path`, `provider_of`, the validator's
`suite_file` check, the report's engine documentation) accept either name, and the readers that
aggregate (`gen_index`, the site, the charts, the trend, `cell_of` and the comparisons) print the
current one, so an old run and a new run of one suite land in the same cell. A regenerated old
report still prints the names its rows carry. The recorder records
under the current names, whichever one it is given. The site's HTML copy of a record kept under a
historical suite directory opens with a one-line key from the old names to the current ones.
`declarations` refuses an alias that points at nothing, or one whose old name is still current.

Charts are generated when the site is built, from the runs behind the current pages, and are
not committed. The descriptor declares them (all optional):

```yaml
figures:
  throughput:                      # size against nominal GFLOP/s (campaign_toolkit.throughput)
    config: benchmarks/throughput.yaml
    runs:                          # the (suite, vendor arm) runs the config's series select from
      - {suite: faer-kernels, vendor: mkl}
      - {suite: faer-kernels, vendor: openblas}
  cases: [tcbench]                 # one dot plot per current page: cases x engines, log time
trend:                             # representative cases followed across pins
  - suite: faer-kernels-large
    case: gemm-large:gemm/1024x1024x1024/b1 f64 c   # the case key: regime, case name, dtype, axes
    vendor: mkl                    # optional: the points of one vendor arm only
    engines: [faer-fork, lapack-mkl]
    threads: [4, 8]
```

`site.write_site` empties `<result>/figures/`, writes them there per hardware profile (a run of
one profile is never drawn with another's), and shows one full-width chart per row. A
campaign that splits its charts onto pages of their own (one page per dataset, say) generates
them once with `figures.site_figures`, writes those pages with `site.write_page` and passes
the entries it still wants inline to `write_site(charts=...)`.
Throughput chart sets are one per `(dtype, order)` the chart config declares (`variants:`, or
the legacy `orders:` at `f64`), filed under `figures/throughput/<profile>/<dtype>-<order>/`
(a single declared variant keeps the profile directory flat, as before), and each set's entry
names its dataset in its `title` and carries the runs behind it in `revisions`.
A row's time covers its whole batch, so a throughput point counts `batch * n^3` (times the
family's coefficient), not one item; each batch extent is drawn as its own line and named in the
legend and data table when a family has more than one (or the extent is not 1). A CSV with no
`order` column has no order axis and matches any declared `(dtype, order)` variant; a missing
`batch` column is one item.
Every chart is drawn by `campaign_toolkit.charts`: log axes always carry minor ticks (2..9 times
each decade), panels sit side by side (three to a row), the legend sits above the panels, and
every tick and legend label is at least 12 px when the chart is shown 72rem wide (a test checks
the emitted SVG). Each chart has a Markdown table of the same numbers beside it.

`campaign-trend --out <dir>` draws the declared trends without the site. Its input is
**trend points** (`schemas/trend-points.schema.json`): one point is the median of one case,
engine and thread budget in one run, with its pin, profile, timing policy, power state and
vendor arm (every recorded power control is part of the power string). By default they come from the runs behind the published pages; `--runs` names run
directories instead, and `--points file.json` draws points another repository wrote (`--write-points`
writes them). A line joins only points whose profile, timing policy, power state and vendor
arm (and campaign) are equal, so a v1 and a v2 point, or a boost-off and a boost-on point, are
never on one line; the conditions all lines share are printed under the title and the legend
names the rest. Points of different units, or a median of 0, are refused. The x axis is the pin (`--axis week`: the ISO
week); a pin measured twice keeps its newest point.

`campaign-check-generated` checks that nothing generated was edited by hand: every single-run
published page is its source run's `report.md` under the publication header, byte for byte; a
joined page's provenance header and archived manifests are checked, and its body is re-rendered
byte for byte only when the page or one of its source runs changed since `--base <ref>` (or
under `--all` / matching `--run`), so a bare check does not compare a joined page's body; the
runs changed since `--base <ref>` (or `--run DIR`, or `--all`) regenerate their `report.md` from
their CSVs byte for byte (a deleted `run.yaml` beside remaining files fails too); and
`gen_index --check` passes (`--no-index` skips it). Only changed runs and changed joined pages
are regenerated, because a report written by an older toolkit need not match today's renderer.
The summary line prints the count of joined pages that were not re-rendered.

## The union index

`campaign-union-index` reads several campaigns and writes one index across them,
one row per `(campaign, page)`:

```bash
campaign-union-index /path/to/tlinalg-benchmark /path/to/colmat-benchmark --out union.md
campaign-union-index /path/to/colmat-benchmark/result/INDEX.md --out union.md
```

Each input is a campaign root or the path to its published `result/INDEX.md`; a
root is read through its own index, so both take the same code path, and one
campaign is the same code path as several. The currency in the output is the
currency each campaign already computed against *its own* pins and
`invalidated_by` paths — this command re-derives no number. Each row links back
to the campaign's page and to the campaign's own index. A campaign's pages are read
from its `INDEX.md` and the `HISTORY.md` beside it, or from the single `All pages`
table of an index generated before the history file existed.

## Exact cell selector (`record_run --cells`)

`record_run --cells SPEC` selects an exact subset of the declared grid over
`(regime, family, shape, dtype, order, threads)` and drives both verification and timing
on only those cells (each invocation passes exact `--family/--n/--dtype/--batch` and
`--regime/--threads` filters; rows outside the selected cells are never recorded). The harness
CLI has no `--order` invocation filter, so an invocation still runs every memory order the
harness emits for the selected family/shape/dtype/batch/threads; to keep the selector's contract,
a selection that leaves out a declared `order` of any selected cell is refused (select every
declared order of the cells you select). `SPEC` is repeatable and may be:

- a JSON/YAML file or inline JSON list of cell objects with the six axes (`regime`, `family`,
  `shape`, `dtype`, `order`, `threads`; `order` may be empty);
- `key=value` comma pairs (`regime=small,family=mul,shape=4,dtype=f64,order=c,threads=1`);
- slash shorthand `regime/family/shape/dtype/order/threads` (`-` for an empty order,
  `threads` may carry a `T` suffix).

The selected cells are recorded in `run.yaml` under `run_spec.cells`; `run_spec.populations`,
`dtypes`, `order` and `threads.counts` are their projection, and `covers_declared_suite` is true
only when the selection is the whole declared grid. The selector cannot be combined with the
coarse `--regimes/--families/--shapes/--dtypes/--threads` filters.

## Version-2 timing evidence

A campaign can opt into `timing: {version: 2}` and optionally declare validated
`aa`, `reps`, and `prime_ms` defaults. Its harness must implement median/raw-sample
output, explicit row rotation, observed thread-budget columns, and a verification
CSV census. The recorder requires clean committed library/harness/toolkit source.
V2 validation rejects incomplete or duplicate process/cell/variant coverage and
inconsistent aggregates. At least two process sets and complete engine-rotation
cycles are required, even for a single engine. Reports always separate C/F order
in v2, including when omitted from a campaign's display axes. They show medians
with separate within-process and scheduled between-process sample SD, not
best-of-repeats or confidence intervals.
`{timing}` in `page_name` keeps revised-contract pages separate from historical v1.
`timing.baseline: {prime_ms, reps, min_verdict_ratio, reference}` names the settings the
campaign froze for its version. A run of that version recorded with less priming or fewer
reps still publishes, but its page header says it is not comparable with the campaign's
other pages, its index row's `status` is marked, and a verdict on it also needs a ratio beyond
`min_verdict_ratio` (too little priming is a bias of a few percent).
`measured.recorded_env` lists environment variables the harness reads that change what it
measures (a layout filter, say); the recorder writes their values into the manifest's
`harness_env` and the page prints them, so the command plus that line reproduce the grid.
For v2 recording, install the toolkit **editable from its own Git checkout**
(e.g. `pip install -e ../campaign-toolkit`). A wheel or ordinary non-editable VCS
installation does not retain the required source identity; an enclosing campaign
Git repository is not a substitute. A pinned pip VCS requirement can use
`-e git+https://github.com/tensor4all/campaign-toolkit@COMMIT#egg=campaign-toolkit`.
V1 readers/recorders do not acquire this Git-checkout prerequisite. The early
`build-info.json` retains admission identities/argv and binary SHA-256 even when
verification or timing subsequently fails.

Existing campaigns/manifests without this opt-in retain v1 rendering. The legacy
revision-comparison command explicitly refuses v2 rather than pool variants or
select minima; v2 candidate comparison is deferred until that next phase.
Use `record_run --no-publish` for validated smoke/control artifacts without
publishing a numerical page.

## Quiet-cell Slurm harness (`evo2` 16T)

`campaign_toolkit.quiet_cell` (`campaign-quiet-cell`) and `scripts/bench_ram.sh` reduce
job-side noise on dedicated Slurm measurement hosts such as `evo2` without changing host
configuration, directory names, CSV columns, `run.yaml` structure, 16T unobserved metadata
(`threads.observer.caveat`), or per-cell frequency recording (`threads.frequency`):

1. **Configurable RAM-only staging during measurement**: the tmpfs root is declared in the
   host profile (`campaign_toolkit/profiles/evo2-zen5-16c.yaml` sets `quiet_cell.ram_root: /bench-ram`,
   `max_bytes: 8589934592`, and `user_units: [kache.service, docker.service]`) and can be
   overridden with `--ram-root` or `CAMPAIGN_BENCH_RAM_ROOT` — no host path is hard-coded
   outside the profile. Cell outputs (CSVs, logs, raw traces, `.freq.csv`, `.guard`, `run.yaml`)
   and `TMPDIR` are written under `<ram_root>/<job_id>/` (using `SLURM_JOB_ID` or `--job-id`),
   copied to `data/results/...` only after an accepted exit, and `<ram_root>/<job_id>` is
   always deleted and verified absent on exit. `<ram_root>` ownership/mode are never touched,
   and an unconfigured/missing `<ram_root>` or exceeding the byte cap fails closed in
   `quiet_cell.check_ram_budget` (never silently falling back to disk).
2. **User-unit quiet/restore and fail-closed exits**: when a job includes a `16T` row (or
   `--quiet-services` is passed), `systemctl --user stop kache.service` and
   `systemctl --user stop docker.service` run before measurement and `systemctl --user start`
   followed by `systemctl --user is-active` runs unconditionally afterwards via `trap` /
   `finally` on every exit path — normal exit, failed cell, killed cell (`SIGKILL`/`SIGTERM`/`SIGINT`),
   exit `74`/`75` guard refusal, or Slurm timeout (including duplicate `SIGTERM` during teardown).
   System `containerd` and `tailscaled` are explicitly forbidden and never touched. `kache`
   keeps its own daemon run lock: a daemon started outside `kache.service` (the rustc wrapper
   starts one on its first use, so any other build on the host does it) makes the unit's own
   daemon exit and leaves systemd in `activating` or `inactive`, so the restore stops that lock
   holder and starts the unit again within the restore wait before it records a verdict; only a
   kache that never comes back is a failed restore. A failed
   cell, killed cell, exit `74`, any nonzero exit without an accept/discard record, or an
   unverified service restore fails closed: staged outputs are never copied into `--dest` (no
   silent "measured" result), and `publish_report` refuses manifests with `restored_ok: false`
   or `accepted: false`. Outcomes are written to `run.yaml` (`quiet_cell`) and `quiet.json`,
   and rendered as one `- quiet cell: ...` line on the report page.
   If any service stop fails, the measured command is not started; all configured units
   are still restored and verified, and the RAM stage is removed. Pass `--quiet-json PATH`
   to retain the failure record without creating an accepted result directory.
3. **Verifying the restored state**: after every cell, the harness automatically runs
   `systemctl --user is-active <unit>` on each managed unit (recording `post_state`,
   `restore_verified`, and `restored_ok`) and checks that `<ram_root>/<job_id>` no longer
   exists (recording verified `ram_stage.cleaned`). Operators or post-job checks can re-verify
   the host and an optional `quiet.json` / run directory at any time with:

   ```bash
   python3 -m campaign_toolkit.quiet_cell verify --profile evo2-zen5-16c --job-id "$SLURM_JOB_ID"
   # optionally cross-check a recorded run or sidecar:
   python3 -m campaign_toolkit.quiet_cell verify --profile evo2-zen5-16c --quiet-json path/to/quiet.json
   ```

   Under the hood, `verify` checks the exact two host invariants:
   `systemctl --user is-active kache.service docker.service` (both `active`, exit 0) and
   `test ! -e <ram_root>/<job_id>` (stage directory absent), exiting `0` only when all checks
   pass.

Invocation from `tensor4all/colmat-benchmark` (unmodified `scripts/evo2/run.sbatch`, single env var;
`record_run` resolves `quiet_cell.ram_root` from the `evo2-zen5-16c` profile):

```bash
ssh evo2 "cd \$HOME/work/colmat-evo2/small-mkl && sbatch --parsable --chdir=\$HOME/work/colmat-evo2/small-mkl \
  --export=ALL,PYTHONPATH=\$HOME/work/campaign-toolkit,CAMPAIGN_QUIET_CELL=1 scripts/evo2/run.sbatch small mkl"
```

Invocation from `tensor4all/tenferro-benchmark` (wrapping a 16T cell via `scripts/bench_ram.sh`
with `--profile evo2-zen5-16c`):

```bash
ssh evo2 "cd \$HOME/work/tenferro-evo2 && sbatch --parsable -p bench -N 1 -n 1 -c 16 --mem=29000M --exclusive -t 01:00:00 \
  --wrap='\$HOME/work/campaign-toolkit/scripts/bench_ram.sh --profile evo2-zen5-16c --threads 16 --quiet-json data/results/evo2-zen5-16c/cpu/quiet-\${SLURM_JOB_ID}.json -- env EVO2_THREADS=16 bash scripts/evo2/run.sbatch small_work'"
```

## Slurm submission dry run (`campaign-submit` / `scripts/submit.py`)

### Managed chains

On a Slurm submit host, run from the campaign checkout on a filesystem shared with
compute nodes. `--chain chain.yaml` runs the recorder directly (no custom batch script).
The chain file fixes the recorder call and varies only shape, dtype and threads:

```yaml
record_args: [my-profile, my-suite, --vendor, mkl]
fixed: {regime: warm, family: square, order: ''}
pilot: {shape: 64, dtype: f64, threads: 1}
cells:
  - {shape: 128, dtype: f64, threads: 1}
  - {shape: 256, dtype: f64, threads: 4}
```

```sh
campaign-submit --local --chain chain.yaml --class A --run-pilot --submit
campaign-submit --local --chain chain.yaml --class A --pilot-job-id 1234 --submit
```

Use the same submission options for both commands. Keep the pilot separate from
cells you intend to measure in the chain, and use its printed job ID while Slurm
still retains the dependency record. The submitter waits for each job before
submitting the next (`afterok` from pilot to first cell, then `afterany`). Keep
it running for the duration. After three consecutive jobs with no measurement
row and the same last stderr line, it reports the line and leaves the remaining
jobs unsubmitted. A measured row refused by an acceptance check, or a
measurement discarded by the post-run idle check, breaks the streak. A missing
receipt counts as no receipt / no row and does not accumulate toward the
three-stop. Receipts and stderr are kept in `target/campaign-submit/`.
Without `--submit`, a managed chain previews its first submission only.

#### Paired before/after chains (`kind: before_after`)

For a paired before/after run (one build job for both revisions, followed by one
exclusive job per thread count running all cells of that thread count with
`before` and `after` alternating in mirrored ABBA order), pass a `--chain` file
with `kind: before_after`:

```yaml
kind: before_after
profile: evo2-zen5-16c
suite: fft-cubes
vendor: mkl         # optional; when omitted the suite's declared arms are used
revisions:
  before: 007a9f120b63b2818297a179ea79026d8cded4f6
  after: 6520d13685561715af6cd42a776a68e33c71f83d
rounds: 3          # ABBA outer rounds (>= 3)
time: "00:50:00"   # every job <= 60 minutes (default perf partition)
build:
  command: ["bash", "scripts/build_paired.sh", "{before}", "{after}"]
  time: "00:45:00"
steps:
  - name: fft_cubes-4k
    env: {GLIBC_TUNABLES: null}
    command: ["{python}", "scripts/run_pass.py", "--suite", "fft_cubes",
              "--page-mode", "4k", "--threads", "{threads}",
              "--side", "{side}", "--rev", "{rev}", "--round", "{round}"]
  - name: fft_cubes-2m
    env: {GLIBC_TUNABLES: "glibc.malloc.hugetlb=1"}
    command: ["{python}", "scripts/run_pass.py", "--suite", "fft_cubes",
              "--page-mode", "2m", "--threads", "{threads}",
              "--side", "{side}", "--rev", "{rev}", "--round", "{round}"]
  - name: strided_width-4k
    threads: [1, 16]
    command: ["{python}", "scripts/run_pass.py", "--suite", "strided_width",
              "--page-mode", "4k", "--threads", "{threads}",
              "--side", "{side}", "--rev", "{rev}", "--round", "{round}"]
jobs:
  - threads: 1
  - threads: 8
  - threads: 16
```

```sh
campaign-submit --local --chain paired.yaml --class A --dry-run
campaign-submit --local --chain paired.yaml --class A --submit
```

`before_after` chains work both with `--local` and over `--ssh-route <host>`.
Before enqueueing anything, `campaign-submit` runs the target-host preflight
once for the chain (covering all requested thread counts and both `before` and
`after` revisions against the rehearsal record, and checking saved runs at both
revisions). `revisions.before` and `revisions.after` must differ. Every job gets
`--exclusive`, its class `--nice` / prefix (`--class A|B|C`), and a walltime
`<= 60` minutes; the default walltime is validated even when every job sets its
own `time`. `--output` is refused because every job would share one output file.
The build job runs first; every cell job depends `afterok:<build>` with
`--kill-on-invalid-dep=yes` (so a failed build cancels every waiting cell
immediately), and cell jobs depend `afterany` on the preceding cell job. Inside
each cell job, the toolkit worker runs each matching step in mirrored ABBA order
(`before r1`, `after r1`, `after r2`, `before r2`, `before r3`, `after r3`, …;
at least 3 outer rounds), exports `CAMPAIGN_PAIRED_{SIDE,REV,BEFORE,AFTER,ROUND,ROUNDS,SEQ,THREADS,JOB,STEP}`,
and writes a JSON receipt under `target/campaign-submit/`. The build and rehearsal commands also
receive the absolute `CAMPAIGN_LOGS_DIR` and `CAMPAIGN_RESULTS_DIR`; each cell pass additionally
receives `CAMPAIGN_CELL_DIR` (`results/<job>`) and `CAMPAIGN_STEP_DIR` (`results/<job>/<step>`).
Scripts must write their outputs through these absolute paths rather than relative names such as
`logs/...`, because a script may `cd` elsewhere (for example into a checkout) before writing. A
failing pass ends that cell job immediately: its remaining passes and steps do not run, while the
following thread job still starts (`afterany`). Single-step chains may use
`cell:` in place of `steps:`.

A paired chain requires a rehearsal record whose `revisions` names both `before`
and `after` (and `upstream` as well when the campaign has an upstream checkout).
`record_run --rehearse-only` records only `library` and cannot satisfy it. Pass
`--rehearsal-job` together with a `rehearsal:` block in the chain file: it runs a
short paired rehearsal on the target host as an `afterok` parent of the build job
(`--rehearsal-job` without a `rehearsal:` block is refused). When that rehearsal
job passes, it writes the paired record under `target/rehearsals/` itself — both
revisions, the upstream checkout's HEAD when the campaign has one, the file hashes,
the host, the time, the arms and thread rows, and the job's own evidence plus its
receipt. The job hashes the suite, descriptor, scripts, toolkit revision and
upstream HEAD before the rehearsal command and again after it, and fails without
writing a record if any of them changed while it ran. The arms and thread rows in
the record are taken from the chain file (or, when the chain names no arm, from the
suite's declared arms), not observed from the rehearsal command: the rehearsal
command must cover every arm and thread row the chain will measure. A paired record
without matching evidence and receipt is refused by the submit gate, and
`rehearsal.make_record` refuses to create a paired record. The evidence guards
against mistakes, not forgery. Alternatively pass `--rehearsal-override "<reason>"`.

### Submission classes

`campaign-submit` and managed chains (`--chain`) require `--class A|B|C`. The class sets the
Slurm priority (`--nice`) from the job's time limit, puts the class at the start of the job
name (`A-...`), and is recorded in the run manifest as `job_class`:

| Class | Meaning | Added to `sbatch` |
|---|---|---|
| A | blocks a merge or a release | `--nice=<10000 + 100 × minutes of the time limit>` |
| B | decides what is built next | `--nice=<20000 + 100 × minutes>` |
| C | everything else | `--nice=<30000 + 100 × minutes>` and `--begin=22:00` outside 22:00–08:00 |

Without `--class` (or `class: A|B|C` in `benchmarks/submit.yaml` / `--config`) the submission
is refused with this table. A caller-supplied `--nice` below 10000 (including abbreviations and
the two-token form, in `--sbatch-arg` or a `#SBATCH` directive) and `--comment=first` are
refused; raw `--sbatch-arg` values for `--job-name` and `--time` are refused because they would
override the class prefix or the nice value. A dependency on a job outside the same chain is
refused; `--after-foreign <job id> --reason "<text>"` with a matching `--dependency
after:<job id>` allows it and stores the reason in the report, the job environment and the run
manifest (`foreign_dependencies`); an `--after-foreign` id that matches no dependency is
refused. In a managed chain the foreign dependency applies to the first job. The class bases
and the C begin/end window are settings of the hardware profile (`slurm.class_bases`, `slurm.c_begin`, `slurm.c_end`), with the defaults
above, so another host can change them without changing the code. The operating rule that
assigns work to the classes lives in the operations repository, not here.

To change a waiting job of the calling user, use `reclass <job id> <class>` (also
`campaign-reclass`): it reads the job's time limit and owner with `scontrol show job`, refuses
a job that is not pending or not owned by the caller, and runs `scontrol update jobid=<id>
nice=<value> starttime=<time>` (`now` for A/B and for C inside 22:00–08:00, otherwise the next
class C begin time). `--profile` selects the profile for the class settings. `reclass` changes
only the waiting job's nice value and start time; the Slurm job name and any recorded `run.yaml`
keep the old class.

### Single jobs

`campaign-submit` (`python3 scripts/submit.py` / `python3 -m campaign_toolkit.submit`) runs a
fail-closed target-host preflight on every call, dry run and `--submit` alike, and submits
nothing unless `--submit` is explicitly passed (`--dry-run` is accepted and equivalent to a
plain call; `--submit` runs the exact same preflight first and submits only after every check
passes). The preflight checks, in order: target-host path resolution and remote existence
verification, script directives, `pinned.sh` boundary protocol and saved runs; then the
rehearsal record on the target host (see above; `--rehearsal-override` and `--rehearsal-job`
are the two ways past a missing or stale record); then binary dependencies and the link
preflight; then prints the exact `sbatch` line:

1. **Target-host path resolution**: resolves every job path inside the target execution host's
   environment (not the submit host's) — the Python interpreter, MKL (`MKLROOT` /
   `MKL_THREADING_LIB`), the benchmark binary, every `LD_LIBRARY_PATH` entry (`library`), the
   hardware profile, optional `record` directory under `~/work/<campaign>/`, the working
   directory, the batch script, and `link-preflight.yaml`.
2. **Remote existence verification (`BatchMode=yes`)**: checks each unique resolved path once on
   the target host via `ssh -o BatchMode=yes` over the configured SSH route (`--host <name>`
   selects a bench host entry from `campaign_toolkit/hosts.yaml`, e.g. `evo2`; `--ssh-route`
   overrides its route, e.g. `evo2_vpn` over VPN with `--ssh-identity <key>`). Any missing path
   fails at once (non-zero, no partial OK).
3. **Script directives, boundary protocol and saved runs (`BatchMode=yes`)**: reads the target
   batch script and refuses any `#SBATCH` dependency directive; reads the target checkout's
   `benchmarks/scripts/pinned.sh` on the target host over the same `BatchMode=yes` route, parses
   its `# boundary-protocol: b<N>` header, and compares it against the toolkit's own
   `benchmarks/scripts/pinned.sh` header (`b1`). A missing header or older protocol
   (e.g. `b0`) is the pre-record state on a dry run: the dry run prints the protocol line as
   `deferred to record time` and still prints the `sbatch` line, because `record_run` enforces the
   boundary protocol when the run is recorded. A missing file or a failed read still fails the
   dry run; an explicit `--submit` fails closed on any of these before link preflight or `sbatch`
   assembly with `record_run`'s message, naming both versions and the checkout path:
   `ERROR: <checkout>/benchmarks/scripts/pinned.sh: requires boundary protocol b1; update this script in its owning repository before measuring (found b0, required b1; checkout <checkout>)`.
   The saved-run check described above runs here as well, before the rehearsal record.
4. **Rehearsal record**: requires a passed record on the target host for every named suite and
   arm (see above), unless `--rehearsal-override` or `--rehearsal-job` replaces it.
5. **Binary dependencies and link preflight**: under the resolved job environment on the target,
   checks the configured benchmark binary with `ldd`, checks that Python starts and that the
   binary answers a version probe: `--version` (exit 0), or `info` (exit 0) when `--version` is
   rejected as an unknown flag (exit 2 with a usage/unrecognized-argument marker). A binary that
   supports `--version` but fails it, a missing binary, a permission error and a timeout all
   still fail. If configured, `campaign_toolkit.link_preflight` also runs the build probes and
   prints `[link] preflight PASS (0 missing)`.
6. **Exact `sbatch` preview**: prints `[would submit] env K=V ... sbatch --time=...` when exported environment overrides are present (otherwise `[would submit] sbatch --time=...`) and exits `0` without
   submitting. Time limits of 60 minutes or less (`<= 60m`, default `--time=00:30:00`) omit
   `--partition` (using the default `perf` partition); longer limits include
   `--partition=<partition>` (default `bench`).

From a slot that is not the measuring host, commit the target route and job fields in `benchmarks/submit.yaml` (loaded by default; or pass `--config PATH`); the route comes from that repository config, never the slot's environment or hostname, and `--local` only checks the calling host.

```bash
python3 scripts/submit.py --campaign my-campaign --class A --dry-run --ssh-route evo2 \
  --toolkit-root '$HOME/work/campaign-toolkit' \
  --profile evo2-zen5-16c \
  --suite <suite> \
  --binary bin/benchbin \
  --ld-library-path '$MKLROOT/lib' \
  --arm mkl \
  --time 00:30:00 \
  --script scripts/evo2/run.sbatch -- small mkl
```

Re-run the same command with `--submit` once the dry run passes to enqueue the job.

## Layout

| path | what |
|---|---|
| `campaign_toolkit/` | the package: the entry points and `descriptor.py`, `campaign.py`, `jsonschema_lite.py`, `declarations.py` |
| `campaign_toolkit/charts.py`, `figures.py`, `trend.py` | the chart parts, the site's chart hook, and the trend points and chart |
| `campaign_toolkit/link_preflight.py` | the link preflight: each declared vendor/baseline link line is linked and loaded before a build |
| `campaign_toolkit/check_suites.py`, `campaign_toolkit/rehearsal.py` | the static suite check; rehearsal records and the submit gate |
| `campaign_toolkit/outputs.py` | one place where job scripts create their output directories before a long step, and the rehearsal checks them |
| `campaign_toolkit/quiet_cell.py` | Slurm job-side `<ram_root>/<job_id>` staging (profile-configured, fail-closed) and user-unit quiet/restore/verify harness |
| `campaign_toolkit/submit.py` | Slurm submission runner (`campaign-submit`, dry-run by default, explicit `--submit`) with target-host path resolution, `BatchMode` `test -e` verification, target `pinned.sh` boundary-protocol check, printed link preflight, and exact `sbatch` preview |
| `scripts/submit.py` | thin executable shim invoking `campaign_toolkit.submit:main` |
| `scripts/bench_ram.sh` | shell Slurm wrapper around `quiet_cell` with `EXIT`/`INT`/`TERM` traps for any benchmark runner |
| `campaign_toolkit/schemas/` | the packaged copies of the schemas, used at runtime and by an installed wheel |
| `campaign_toolkit/profiles/` | the shared hardware profile library a campaign opts into by name |
| `schemas/` | the same schemas for review; a test fails if the two copies differ |
| `stack/` | the stack pins (`stack-pins.yaml`); `campaign_toolkit/stack/` is the packaged copy, kept equal by a test |
| `benchmarks/scripts/` | the pinned, idle-checked timing protocol, copied from the measured library |
| `tests/fixture/` | a synthetic campaign: declarations and two runs, no build |
| `docs/extraction.md` | provenance: what was taken from where, at which commit |
| `docs/measurement-scope.md` | what a result page's numbers mean, and what they cannot show (linked from every page) |

## CI

`.github/workflows/ci.yml` is content-only — the measurement itself runs on the
host that owns the numbers. It validates the descriptor and suite schemas
against the fixture, validates the stack file, compiles every module, resolves every profile
row with `pinned.sh --dry-run`, and runs the self-test in `tests/`.
