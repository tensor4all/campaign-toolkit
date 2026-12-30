#!/usr/bin/env python3
"""Publish one recorded run (or join several per-thread-count runs) as the cell's report, then regenerate the index.

This is the only place the publish rule lives, so `record_run` and a manual
re-publish after a report-format change cannot disagree:

* a run that did not cover the suite's declared spec never displaces the
  published report;
* the published file is a copy of the run's own report (or, for joined runs,
  rendered deterministically from the archived runs named in its header), so
  the report and the raw data it came from cannot drift apart.

Single-run usage (unchanged):

    python -m campaign_toolkit.publish_report <run_dir>

Multi-run join usage (for split per-thread-count runs recorded with `--no-publish`):

    python -m campaign_toolkit.publish_report <run_dir_1> <run_dir_2> [...]

All joined run directories must belong to the same suite, hardware profile,
vendor/collector arm, revisions, binary, timing policy, and host power state;
their thread counts must be disjoint, free of duplicate cells, and cover every
thread count the suite declares for that profile. Each run undergoes the exact
same validation as the single-run path before anything is written.
"""
import argparse
import copy
import pathlib
import sys

from . import cells, descriptor, hostinfo, quiet_cell, report_run, validate_run
from .campaign import (collector_of_engines, coverage_of, find_suite, load, page_relative,
                       page_sources, relative_or_self, threads_for, vendor_of_engines)


def page_header(run_rel):
    """The first lines of a published page: the run it is a copy of (`campaign.page_source` reads
    it back, and `check_generated` rebuilds the page from it)."""
    return (f"<!-- generated from {pathlib.PurePosixPath(run_rel)}/report.md "
            f"by scripts/publish_report.py; the report below is the source of truth -->\n\n")


def joined_page_header(run_rels):
    """The first lines of a published page joined from several archived runs (`campaign.page_sources`
    reads them back, and `check_generated` rebuilds the page from them)."""
    sources = ", ".join(str(pathlib.PurePosixPath(rel)) for rel in run_rels)
    return (f"<!-- generated from joined runs: {sources} "
            f"by scripts/publish_report.py; the archived runs above are the source of truth -->\n\n")


def page_path(manifest):
    """The page this run would be published to. The rule lives in `campaign.py`, with the
    index that has to agree with it.
    """
    return descriptor.root() / page_relative(manifest["target_profile"], manifest["suite_id"], manifest)


def published_full(report, suite):
    """Whether the page already published for this revision covers the whole declaration.

    Read from the run (or joined runs) the page itself names, and judged by the same coverage rule
    the index uses. A page whose provenance cannot be read is not full: unknown is not a licence to
    overwrite it, and it is not a licence to protect it either -- it is a reason to look.
    """
    sources = page_sources(report)
    if not sources:
        return None
    if len(sources) == 1:
        manifest = sources[0] / "run.yaml"
        if not manifest.exists():
            return None
        return coverage_of(suite, load(manifest)) == "full"
    missing = [src for src in sources if not (src / "run.yaml").exists()]
    if missing:
        print(f"WARNING: {report}: joined source run(s) missing run.yaml: "
              + ", ".join(str(s) for s in missing), file=sys.stderr)
        return None
    try:
        _, joined = join_manifests([(src, load(src / "run.yaml")) for src in sources],
                                   suite=suite, check_coverage=False)
    except SystemExit as exc:
        print(f"WARNING: {report}: unreadable joined runs: {exc}", file=sys.stderr)
        return None
    return coverage_of(suite, joined) == "full"


def _validate_single_run(run_dir, d):
    """Run all single-run publication gates and `validate_run` on one archived run directory."""
    manifest_path = run_dir / "run.yaml"
    if not manifest_path.exists():
        sys.exit(f"ERROR: {manifest_path} does not exist; nothing published")
    manifest = load(manifest_path)
    _suite_file, suite = find_suite(manifest["suite_id"])
    if suite is None:
        sys.exit(f"ERROR: {manifest['suite_id']!r} has no declaration; nothing to publish against")
    if manifest.get("diagnostic_only"):
        sys.exit("ERROR: this run is marked diagnostic_only: true and cannot be published")
    if manifest.get("mode") == "unrecorded-cpufreq":
        sys.exit("ERROR: unrecorded-cpufreq rows are diagnostic and cannot be published")
    if manifest.get("local_commits_allowed"):
        sys.exit(f"ERROR: {run_dir}/run.yaml was recorded with --allow-local-commits: a commit it "
                 f"records may exist only locally, so the run is a probe and is never published")
    allocation = (manifest["threads"] or {}).get("allocation")
    if allocation and not allocation["ok"]:
        sys.exit(f"ERROR: {run_dir}/run.yaml records a CPU set that is not the one its rows declare "
                 f"(threads.allocation.ok is false); the page would state a placement nobody got. "
                 f"Nothing published:\n  " + "\n  ".join(
                     f"{key}T: {p}" for key, row in allocation["rows"].items() for p in row["problems"]))
    frequency = (manifest["threads"] or {}).get("frequency")
    if frequency:
        rows = frequency.get("rows") or {}
        unmeasured_rows = [
            (key, row) for key, row in rows.items()
            if row.get("status") == "unmeasured"
            or any(cell.get("status") == "unmeasured" for cell in (row.get("cell_measurements") or ()))
        ]
        if unmeasured_rows:
            sys.exit(f"ERROR: {run_dir}/run.yaml records missing frequency evidence "
                     f"(threads.frequency.ok is false; min_freq_khz cannot be checked). "
                     f"Nothing published:\n  " + "\n  ".join(
                         f"{key}T: {p}" for key, row in unmeasured_rows for p in row["problems"]))
        # Legacy recorders also set ok=false for a measured floor miss.
        if frequency.get("ok") is False:
            problems = [f"{key}T: {p}" for key, row in rows.items()
                        for p in (row.get("problems") or ())]
            detail = ":\n  " + "\n  ".join(problems) if problems else ""
            sys.exit(f"ERROR: {run_dir}/run.yaml records a row that cannot show it held the "
                     f"profile's min_freq_khz (threads.frequency.ok is false). "
                     f"Nothing published{detail}")
    verification = manifest.get("verification") or {}
    if verification.get("ok") is False or verification.get("status") == "failed":
        failed = [f"{cell.get('cell', '?')}: {', '.join(cell.get('problems') or ['failed'])}"
                  for cell in verification.get("cells") or [] if not cell.get("agreed")]
        detail = ("\n  " + "\n  ".join(failed)) if failed else ""
        sys.exit(f"ERROR: {run_dir}/run.yaml failed cross-implementation verification "
                 f"(verification.ok is false). Nothing published{':' + detail if detail else ''}")
    has_manifest_qc = "quiet_cell" in manifest
    sidecar_qc = None
    try:
        sidecar_qc = quiet_cell.read_sidecar(run_dir)
    except (OSError, ValueError) as exc:
        sys.exit(f"ERROR: {run_dir}/{quiet_cell.QUIET_SIDECAR_NAME} is unreadable ({exc}). "
                 f"Nothing published")
    qc = None
    if has_manifest_qc:
        qc = manifest.get("quiet_cell")
        if not isinstance(qc, dict) or not qc:
            sys.exit(f"ERROR: {run_dir}/run.yaml records invalid or empty quiet_cell block. "
                     f"Nothing published")
        if sidecar_qc is None:
            sys.exit(f"ERROR: {run_dir}/{quiet_cell.QUIET_SIDECAR_NAME} is missing for a "
                     f"quiet_cell run. Nothing published")
    elif sidecar_qc is not None:
        qc = sidecar_qc

    if qc is not None:
        if not isinstance(qc, dict) or not qc:
            sys.exit(f"ERROR: {run_dir}/{quiet_cell.QUIET_SIDECAR_NAME} is empty or invalid. "
                     f"Nothing published")
        qc_exit = qc.get("cell_exit_code")
        qc_outcome = qc.get("cell_outcome")
        if (qc.get("accepted") is not True
                or isinstance(qc_exit, bool)
                or qc_exit != 0
                or qc_outcome != "accepted"):
            sys.exit(f"ERROR: {run_dir}/run.yaml records non-accepted quiet_cell state "
                     f"(accepted={qc.get('accepted')!r}, outcome={qc_outcome!r}, exit={qc_exit!r}). "
                     f"Nothing published")
        qc_ram = qc.get("ram_stage")
        if not isinstance(qc_ram, dict):
            sys.exit(f"ERROR: {run_dir}/run.yaml records incomplete quiet_cell state "
                     f"(ram_stage is missing or not a mapping). Nothing published")
        if not isinstance(qc_ram.get("enabled"), bool) or not isinstance(qc_ram.get("cleaned"), bool):
            sys.exit(f"ERROR: {run_dir}/run.yaml records incomplete quiet_cell ram_stage "
                     f"(enabled={qc_ram.get('enabled')!r}, cleaned={qc_ram.get('cleaned')!r}). "
                     f"Nothing published")
        if qc_ram["enabled"]:
            if (not isinstance(qc_ram.get("ram_root"), str) or not qc_ram["ram_root"].strip()
                    or not isinstance(qc_ram.get("stage_dir"), str) or not qc_ram["stage_dir"].strip()):
                sys.exit(f"ERROR: {run_dir}/run.yaml records quiet_cell with omitted RAM-stage "
                         f"target (ram_root={qc_ram.get('ram_root')!r}, "
                         f"stage_dir={qc_ram.get('stage_dir')!r}). Nothing published")
            if qc_ram["cleaned"] is not True:
                sys.exit(f"ERROR: {run_dir}/run.yaml records uncleaned quiet_cell RAM stage "
                         f"(ram_stage.cleaned is false). Nothing published")
        qc_services_req = qc.get("services_requested")
        qc_services = qc.get("services")
        if not isinstance(qc_services_req, bool) or not isinstance(qc_services, list):
            sys.exit(f"ERROR: {run_dir}/run.yaml records incomplete quiet_cell service metadata "
                     f"(services_requested={qc_services_req!r}, services={type(qc_services).__name__}). "
                     f"Nothing published")
        if qc.get("restored_ok") is not True:
            bad_units = [
                f"{s.get('unit')}: restore={s.get('restore_status')}, state={s.get('post_state')}"
                for s in qc_services
                if isinstance(s, dict)
                and (s.get("restore_status") != "restored" or s.get("restore_verified") is not True)
            ]
            detail = ("\n  " + "\n  ".join(bad_units)) if bad_units else ""
            sys.exit(f"ERROR: {run_dir}/run.yaml records unverified quiet-cell service restoration "
                     f"(quiet_cell.restored_ok={qc.get('restored_ok')!r}). Nothing published"
                     f"{':' + detail if detail else ''}")
        if qc_services_req and not qc_services:
            sys.exit(f"ERROR: {run_dir}/run.yaml records quiet_cell with services_requested=true "
                     f"but no recorded services. Nothing published")
        bad_service_entries = []
        for s in qc_services:
            if not isinstance(s, dict):
                bad_service_entries.append(f"invalid entry {s!r}")
                continue
            if (s.get("restore_status") != "restored"
                    or s.get("restore_verified") is not True
                    or s.get("post_state") != "active"):
                bad_service_entries.append(
                    f"{s.get('unit')}: restore={s.get('restore_status')}, "
                    f"verified={s.get('restore_verified')!r}, state={s.get('post_state')!r}"
                )
        if bad_service_entries:
            sys.exit(f"ERROR: {run_dir}/run.yaml records unverified quiet-cell service restoration. "
                     f"Nothing published:\n  " + "\n  ".join(bad_service_entries))
        if has_manifest_qc and sidecar_qc != qc:
            sys.exit(f"ERROR: {run_dir}/{quiet_cell.QUIET_SIDECAR_NAME} disagrees with "
                     f"{run_dir}/run.yaml quiet_cell. Nothing published")
        qc_errs = validate_run.quiet_cell_errors({"quiet_cell": qc})
        if qc_errs:
            sys.exit(f"ERROR: {run_dir}/run.yaml has invalid quiet_cell record; nothing published:\n  "
                     + "\n  ".join(qc_errs))
    # The recorder validates before it publishes, but a hand-run publication has to meet the same
    # bar: publishing is what makes a number citable, so it is not a step that may skip the gate.
    check = descriptor.run_module("validate_run", [str(run_dir / "run.yaml")],
                                  root=d.root, capture=True)
    if check.returncode != 0:
        sys.exit(f"ERROR: {run_dir}/run.yaml does not validate; nothing published\n"
                 f"{check.stdout}{check.stderr}")
    return manifest, suite


def _power_key(manifest):
    power = (manifest.get("host") or {}).get("power") or {}
    smt = power.get("smt") or {}
    return (
        hostinfo.boost_decision(power)["disabled"],
        power.get("governor"),
        power.get("scaling_max_freq_khz"),
        power.get("energy_performance_preference"),
        power.get("amd_pstate_status"),
        power.get("platform_profile"),
        (smt.get("active"), smt.get("control")) if smt else None,
    )


def _numa_key(numa):
    if not numa:
        return None
    cpulists = tuple(sorted((str(k), str(v)) for k, v in (numa.get("cpulists") or {}).items()))
    return (numa.get("nodes"), numa.get("balancing"), cpulists)


def _vendor_key(manifest):
    v = manifest.get("vendor") or {}
    if not v:
        return None
    return (v.get("name"), v.get("version"), v.get("linkage"),
            v.get("corename"), v.get("parallel"), v.get("config"),
            v.get("procs"), v.get("build_env"))


def _build_key(manifest):
    tc = (manifest.get("build") or {}).get("toolchain") or {}
    if not tc:
        return None
    return (tc.get("rustc"), tc.get("rustc_release"), tc.get("rustflags"), tc.get("target_cpu"))


def _collector_key(manifest):
    c = manifest.get("collector") or {}
    if not c:
        return None
    env = tuple(sorted((c.get("env") or {}).items()))
    skipped = tuple(sorted((c.get("skipped_families") or {}).items()))
    return (c.get("name"), tuple(c.get("command") or ()), env, skipped)


def _providers_key(manifest):
    return tuple(
        (p.get("name"), p.get("version"), p.get("commit"), p.get("tag"), p.get("sha256"))
        for p in (manifest.get("providers") or ())
        if isinstance(p, dict)
    )


def _timing_policy_key(manifest):
    tp = manifest.get("timing_policy") or {}
    return (tp.get("version"), tp.get("minimum_untimed_priming_ms"),
            tp.get("statistic"), tp.get("repetitions"), tp.get("row_rotation_step"))


def _guards_key(manifest):
    g = manifest.get("guards") or {}
    if "idle_window_seconds" not in g:
        return None
    return (g.get("idle_window_seconds"), g.get("max_busy_percent"),
            g.get("attempts"), g.get("sibling_aware"))


def _population_grid_key(manifest):
    return tuple(
        (p["regime"], tuple(p.get("families") or ()),
         tuple(str(n) for n in (p.get("n") or ())),
         tuple(int(b) for b in (p.get("batch") or ())))
        for p in (manifest.get("run_spec") or {}).get("populations") or ()
    )


def _population_shape_key(population):
    return (population["regime"], tuple(population.get("families") or ()),
            tuple(str(n) for n in (population.get("n") or ())),
            tuple(int(b) for b in (population.get("batch") or ())))


def _host_key(manifest):
    h = manifest.get("host") or {}
    return (h.get("cpu"), h.get("logical_cpus"),
            h.get("l3"), h.get("l3_domains"), _numa_key(h.get("numa")),
            h.get("os"), h.get("arch"), h.get("role", "development"),
            _power_key(manifest))


def _verify_header_key(manifest):
    v = manifest.get("verification") or {}
    grid = v.get("grid") or {}
    grid_n = tuple(str(x) for x in (grid.get("n") or ()))
    if "diagnostics" not in v:
        return (grid_n, None)
    return (
        grid_n,
        (
            tuple(v.get("diagnostics") or ()),
            v.get("tolerance"),
            v.get("full_tensor_below"),
            v.get("full_tensor_rtol"),
            v.get("full_tensor_atol"),
            tuple(v.get("arms") or ()),
        ),
    )


def _merge_populations_from_cells(ordered_manifests):
    """Merge per-regime populations across runs, including per-thread narrowed shards.

    Exact-cell shards and per-thread population-grid runs each record only the populations and
    budgets they measured; the union per regime is what the joined run covered. A manifest from
    before populations carried `threads` timed each population at its own `threads.counts`, so
    that grid is used when any source records the field.
    """
    order, by_regime = [], {}
    for m in ordered_manifests:
        counts = (m.get("threads") or {}).get("counts") or ()
        for p in (m.get("run_spec") or {}).get("populations") or ():
            reg = p["regime"]
            if reg not in by_regime:
                order.append(reg)
                by_regime[reg] = {"regime": reg, "families": [], "n": [], "batch": [],
                                  "skipped": set(), "threads": [], "has_threads": False}
            entry = by_regime[reg]
            for f in p.get("families") or ():
                if f not in entry["families"]:
                    entry["families"].append(f)
            for n in p.get("n") or ():
                ns = str(n)
                if ns not in entry["n"]:
                    entry["n"].append(ns)
            for b in p.get("batch") or ():
                bi = int(b)
                if bi not in entry["batch"]:
                    entry["batch"].append(bi)
            recorded = p.get("threads")
            if recorded is not None:
                entry["has_threads"] = True
            for t in (recorded if recorded is not None else counts):
                ti = int(t)
                if ti not in entry["threads"]:
                    entry["threads"].append(ti)
            entry["skipped"].update(p.get("skipped") or ())
    merged = []
    for reg in order:
        entry = by_regime[reg]
        out = {"regime": entry["regime"], "families": entry["families"],
               "n": entry["n"], "batch": entry["batch"]}
        if entry["has_threads"]:
            out["threads"] = entry["threads"]
        if entry["skipped"]:
            out["skipped"] = sorted(entry["skipped"])
        merged.append(out)
    return merged


def join_manifests(source_runs, suite=None, *, check_coverage=True):
    """Validate cross-run consistency and merge N archived run manifests into one joined manifest.

    `source_runs` is a sequence of `(run_dir, manifest)` pairs with at least 2 entries.
    Returns `(ordered_source_runs, joined_manifest)` with runs ordered canonically by declared
    thread budget. Raises `SystemExit` on any mixed revision, incompatible suite/profile/vendor,
    duplicate thread count / cell, or missing declared thread count.
    """
    if len(source_runs) < 2:
        sys.exit("ERROR: joining runs requires at least two run directories; nothing published")

    seen_dirs = set()
    normalized = []
    for raw_dir, manifest in source_runs:
        resolved = pathlib.Path(raw_dir).resolve()
        if resolved in seen_dirs:
            sys.exit(f"ERROR: duplicate run directory {resolved} passed to publish_report; nothing published")
        seen_dirs.add(resolved)
        normalized.append((resolved, manifest))

    first_dir, first = normalized[0]
    if suite is None:
        _, suite = find_suite(first["suite_id"])
        if suite is None and check_coverage:
            sys.exit(f"ERROR: {first['suite_id']!r} has no declaration; nothing to publish against")

    first_page = page_relative(first["target_profile"], first["suite_id"], first)
    first_lib = (first["library"].get("url"), first["library"].get("commit"),
                 first["library"].get("dirty"), first["library"].get("version"),
                 tuple(first["library"].get("features") or ()))
    first_up = first.get("upstream")
    first_up_key = ((first_up.get("url"), first_up.get("commit"), first_up.get("dirty"),
                     first_up.get("ref"), first_up.get("version"))
                    if first_up is not None else None)
    first_harness = ((first.get("harness") or {}).get("url"),
                     (first.get("harness") or {}).get("commit"),
                     (first.get("harness") or {}).get("dirty"))
    first_tk = first.get("toolkit")
    first_tk_key = (first_tk.get("commit"), first_tk.get("dirty")) if first_tk is not None else None
    first_bin = (first.get("binary") or {}).get("sha256") if "binary" in first else None
    first_build = _build_key(first)
    first_vendor = _vendor_key(first)
    first_collector = _collector_key(first)
    first_providers = _providers_key(first)
    first_tp = _timing_policy_key(first)
    first_host = _host_key(first)
    first_pinned = (first.get("threads") or {}).get("pinned") is not False
    first_threads_env = (first.get("threads") or {}).get("env") or {}
    first_env = first.get("harness_env") or {}
    first_guards = _guards_key(first)
    first_verify = _verify_header_key(first)
    first_rs = first.get("run_spec") or {}
    first_has_cells = first_rs.get("cells") is not None
    first_pop_grid = _population_grid_key(first)
    has_population_threads = any(
        p.get("threads") is not None
        for _, m in normalized
        for p in (m.get("run_spec") or {}).get("populations") or ()
    )
    seen_pop_shapes = {
        p["regime"]: _population_shape_key(p)
        for p in first_rs.get("populations") or ()
    }

    for run_dir, m in normalized[1:]:
        if m["suite_id"] != first["suite_id"]:
            sys.exit(f"ERROR: mixed suite_id across joined runs ({first['suite_id']!r} in {first_dir}, "
                     f"{m['suite_id']!r} in {run_dir}); nothing published")
        if m.get("suite_file") != first.get("suite_file") or m.get("suite_sha256") != first.get("suite_sha256"):
            sys.exit(f"ERROR: mixed suite declaration (suite_file/suite_sha256) across joined runs "
                     f"({first_dir} vs {run_dir}); nothing published")
        if m["target_profile"] != first["target_profile"]:
            sys.exit(f"ERROR: mixed target_profile across joined runs ({first['target_profile']!r} in {first_dir}, "
                     f"{m['target_profile']!r} in {run_dir}); nothing published")
        if _vendor_key(m) != first_vendor:
            sys.exit(f"ERROR: mixed vendor arm across joined runs ({first_vendor!r} in {first_dir}, "
                     f"{_vendor_key(m)!r} in {run_dir}); nothing published")
        if _collector_key(m) != first_collector:
            sys.exit(f"ERROR: mixed external collector across joined runs ({first_collector!r} in {first_dir}, "
                     f"{_collector_key(m)!r} in {run_dir}); nothing published")

        lib_key = (m["library"].get("url"), m["library"].get("commit"),
                   m["library"].get("dirty"), m["library"].get("version"),
                   tuple(m["library"].get("features") or ()))
        if lib_key != first_lib:
            sys.exit(f"ERROR: mixed library revision across joined runs "
                     f"({first['library'].get('commit')!r} in {first_dir}, "
                     f"{m['library'].get('commit')!r} in {run_dir}); nothing published")
        up = m.get("upstream")
        up_key = ((up.get("url"), up.get("commit"), up.get("dirty"), up.get("ref"), up.get("version"))
                  if up is not None else None)
        if up_key != first_up_key:
            sys.exit(f"ERROR: mixed upstream revision across joined runs "
                     f"({(first_up or {}).get('commit')!r} in {first_dir}, "
                     f"{(up or {}).get('commit')!r} in {run_dir}); nothing published")
        if page_relative(m["target_profile"], m["suite_id"], m) != first_page:
            sys.exit(f"ERROR: joined runs target different published pages ({first_page} vs "
                     f"{page_relative(m['target_profile'], m['suite_id'], m)}); nothing published")
        harness_key = ((m.get("harness") or {}).get("url"),
                       (m.get("harness") or {}).get("commit"),
                       (m.get("harness") or {}).get("dirty"))
        if harness_key != first_harness:
            sys.exit(f"ERROR: mixed harness revision across joined runs "
                     f"({first_harness[1]!r} in {first_dir}, {harness_key[1]!r} in {run_dir}); nothing published")
        tk = m.get("toolkit")
        tk_key = (tk.get("commit"), tk.get("dirty")) if tk is not None else None
        if tk_key != first_tk_key:
            sys.exit(f"ERROR: mixed toolkit revision across joined runs "
                     f"({(first_tk or {}).get('commit')!r} in {first_dir}, "
                     f"{(tk or {}).get('commit')!r} in {run_dir}); nothing published")
        bin_sha = (m.get("binary") or {}).get("sha256") if "binary" in m else None
        if bin_sha != first_bin:
            sys.exit(f"ERROR: mixed binary SHA-256 across joined runs "
                     f"({first_bin!r} in {first_dir}, {bin_sha!r} in {run_dir}); nothing published")
        if _build_key(m) != first_build:
            sys.exit(f"ERROR: mixed build.toolchain across joined runs ({first_dir} vs {run_dir}); "
                     f"nothing published")
        if _providers_key(m) != first_providers:
            sys.exit(f"ERROR: mixed provider metadata across joined runs ({first_dir} vs {run_dir}); "
                     f"nothing published")
        if _timing_policy_key(m) != first_tp:
            sys.exit(f"ERROR: mixed timing_policy across joined runs ({first_dir} vs {run_dir}); "
                     f"nothing published")
        if _host_key(m) != first_host:
            sys.exit(f"ERROR: mixed host or power state across joined runs ({first_dir} vs {run_dir}); "
                     f"nothing published")
        if ((m.get("threads") or {}).get("pinned") is not False) != first_pinned:
            sys.exit(f"ERROR: mixed threads.pinned across joined runs ({first_dir} vs {run_dir}); "
                     f"nothing published")
        if ((m.get("threads") or {}).get("env") or {}) != first_threads_env:
            sys.exit(f"ERROR: mixed threads.env across joined runs ({first_dir} vs {run_dir}); "
                     f"nothing published")
        if (m.get("harness_env") or {}) != first_env:
            sys.exit(f"ERROR: mixed harness_env across joined runs ({first_dir} vs {run_dir}); "
                     f"nothing published")
        if _guards_key(m) != first_guards:
            sys.exit(f"ERROR: mixed guards configuration across joined runs ({first_dir} vs {run_dir}); "
                     f"nothing published")
        if _verify_header_key(m) != first_verify:
            sys.exit(f"ERROR: mixed verification settings across joined runs ({first_dir} vs {run_dir}); "
                     f"nothing published")

        rs = m.get("run_spec") or {}
        for field in ("engines", "dtypes", "aa"):
            if rs.get(field) != first_rs.get(field):
                sys.exit(f"ERROR: mixed run_spec.{field} across joined runs "
                         f"({first_rs.get(field)!r} in {first_dir}, {rs.get(field)!r} in {run_dir}); "
                         f"nothing published")
        if (rs.get("order") or []) != (first_rs.get("order") or []):
            sys.exit(f"ERROR: mixed run_spec.order across joined runs "
                     f"({first_rs.get('order')!r} in {first_dir}, {rs.get('order')!r} in {run_dir}); "
                     f"nothing published")
        if (rs.get("cells") is not None) != first_has_cells:
            sys.exit(f"ERROR: cannot join exact-cell run with population-grid run "
                     f"({first_dir} vs {run_dir}); nothing published")
        if not first_has_cells:
            if not has_population_threads:
                # Without per-population `threads` a manifest timed every population at its
                # own `threads.counts`; a run that dropped a regime did not measure the whole
                # grid, so every run must declare the same population grid exactly.
                if _population_grid_key(m) != first_pop_grid:
                    sys.exit(f"ERROR: mixed run_spec.populations across joined runs "
                             f"({first_dir} vs {run_dir}); nothing published")
            else:
                # Per-thread runs narrow each population to the budget they measured, and a run
                # may omit a population that does not measure its budget; the non-thread grid
                # of every regime any run declares must still agree.
                for p in rs.get("populations") or ():
                    shape = _population_shape_key(p)
                    regime = p["regime"]
                    if regime in seen_pop_shapes and seen_pop_shapes[regime] != shape:
                        sys.exit(f"ERROR: mixed run_spec.populations across joined runs "
                                 f"({first_dir} vs {run_dir}); nothing published")
                    seen_pop_shapes.setdefault(regime, shape)

    # Thread-count disjointness and suite coverage check.
    seen_threads = {}
    for run_dir, m in normalized:
        counts = list((m.get("threads") or {}).get("counts") or ())
        if not counts:
            sys.exit(f"ERROR: {run_dir}/run.yaml declares no thread counts; nothing published")
        for t in counts:
            if t in seen_threads:
                sys.exit(f"ERROR: duplicate thread count {t}T (duplicate cell) across "
                         f"{seen_threads[t]} and {run_dir}; nothing published")
            seen_threads[t] = run_dir

    if suite is not None:
        engines = (first.get("run_spec") or {}).get("engines") or []
        arm = collector_of_engines(engines) or vendor_of_engines(engines)
        declared_threads = threads_for(suite, first["target_profile"], arm)
    else:
        declared_threads = sorted(seen_threads)
    if suite is not None and check_coverage:
        unexpected = [t for t in sorted(seen_threads) if t not in declared_threads]
        if unexpected:
            sys.exit(f"ERROR: joined runs include undeclared thread count(s) {unexpected} for "
                     f"{first['suite_id']} on {first['target_profile']} (declared {declared_threads}); "
                     f"nothing published")
        missing = [t for t in declared_threads if t not in seen_threads]
        if missing:
            sys.exit(f"ERROR: missing declared thread count(s) {missing} for {first['suite_id']} "
                     f"on {first['target_profile']} (declared {declared_threads}, got {sorted(seen_threads)}); "
                     f"nothing published")

    # Exact-cell duplicate check (when `run_spec.cells` is present).
    if first_has_cells:
        seen_cells = {}
        for run_dir, m in normalized:
            for c in (m.get("run_spec") or {}).get("cells") or ():
                key = cells.cell_key(c) + (int(c.get("batch", 1)),)
                if key in seen_cells:
                    sys.exit(f"ERROR: duplicate cell {key} across {seen_cells[key]} and {run_dir}; "
                             f"nothing published")
                seen_cells[key] = run_dir

    # Canonical deterministic order: by declared_threads when all recorded thread counts belong to
    # the current declaration, else sorted ascending so an older joined page whose suite dropped a
    # thread count keeps every recorded budget for `coverage_of` -> `declaration-changed`.
    thread_order = (list(declared_threads) if set(seen_threads) <= set(declared_threads)
                    else sorted(seen_threads))
    order_index = {t: idx for idx, t in enumerate(thread_order)}
    ordered = sorted(
        normalized,
        key=lambda item: (min(order_index[t] for t in item[1]["threads"]["counts"]), str(item[0])),
    )
    ordered_manifests = [m for _, m in ordered]

    # Build the joined manifest in memory.
    joined = copy.deepcopy(ordered_manifests[0])
    hostnames = list(dict.fromkeys(
        (m.get("host") or {}).get("hostname") for m in ordered_manifests if (m.get("host") or {}).get("hostname")
    ))
    if len(hostnames) > 1:
        joined["host"]["hostname"] = ", ".join(hostnames)
    joined["timestamp"] = max(m["timestamp"] for m in ordered_manifests)
    joined["threads"]["counts"] = [t for t in thread_order if t in seen_threads]
    joined["threads"]["cpu_sets"] = {}
    for m in ordered_manifests:
        joined["threads"]["cpu_sets"].update(m["threads"].get("cpu_sets") or {})

    # Merge threads.allocation (including sidecar fallback for pre-#102 manifests).
    allocs = [
        m["threads"].get("allocation") or report_run.allocation_from_sidecars(m, src_dir)
        for src_dir, m in ordered
    ]
    if any(a is not None for a in allocs) and not all(a is not None for a in allocs):
        sys.exit("ERROR: some joined runs record threads.allocation and others do not; nothing published")
    if allocs[0] is not None:
        alloc_sources = {a.get("source") for a in allocs}
        if len(alloc_sources) > 1:
            sys.exit(f"ERROR: mixed threads.allocation.source {sorted(str(s) for s in alloc_sources)} "
                     f"across joined runs; nothing published")
        req_placements = {a.get("required_placement") for a in allocs}
        if len(req_placements) > 1:
            sys.exit(f"ERROR: mixed threads.allocation.required_placement {sorted(str(p) for p in req_placements)} "
                     f"across joined runs; nothing published")
        merged_alloc = copy.deepcopy(allocs[0])
        merged_alloc["rows"] = {}
        for a in allocs:
            merged_alloc["rows"].update(copy.deepcopy(a["rows"]))
        merged_alloc["ok"] = all(a["ok"] for a in allocs)
        joined["threads"]["allocation"] = merged_alloc

    # Merge threads.frequency.
    freqs = [m["threads"].get("frequency") for m in ordered_manifests]
    if any(f is not None for f in freqs) and not all(f is not None for f in freqs):
        sys.exit("ERROR: some joined runs record threads.frequency and others do not; nothing published")
    if freqs[0] is not None:
        freq_meta = {(f.get("interval_s"), f.get("source")) for f in freqs}
        if len(freq_meta) > 1:
            sys.exit("ERROR: mixed threads.frequency interval_s/source across joined runs; nothing published")
        merged_freq = copy.deepcopy(freqs[0])
        merged_freq["rows"] = {}
        for f in freqs:
            merged_freq["rows"].update(copy.deepcopy(f["rows"]))
        merged_freq["ok"] = all(f["ok"] for f in freqs)
        if any("frequency_below_floor" in f for f in freqs):
            merged_freq["frequency_below_floor"] = any(bool(f.get("frequency_below_floor")) for f in freqs)
            merged_freq["below_floor_cells"] = [
                copy.deepcopy(entry) for f in freqs for entry in (f.get("below_floor_cells") or ())
            ]
            merged_freq["below_floor_count"] = sum(int(f.get("below_floor_count") or 0) for f in freqs)
        joined["threads"]["frequency"] = merged_freq

    # Preserve any threads.observer caveat across runs (e.g., 16T unobserved on a 16-core host).
    caveats = []
    for m in ordered_manifests:
        obs = (m.get("threads") or {}).get("observer") or {}
        if obs.get("caveat"):
            label = ",".join(f"{t}T" for t in m["threads"]["counts"])
            caveats.append((label, obs["caveat"], obs.get("affinity")))
    if caveats:
        merged_obs = dict((joined["threads"].get("observer") or {}))
        merged_obs["caveat"] = "; ".join(f"{label}: {text}" for label, text, _ in caveats)
        affinities = [aff for _, _, aff in caveats if aff is not None]
        if len(set(affinities)) > 1:
            merged_obs["affinity"] = "; ".join(f"{label}: {aff or '-'}" for label, _, aff in caveats)
        elif affinities:
            merged_obs["affinity"] = affinities[0]
        joined["threads"]["observer"] = merged_obs

    # Merge guards.logs.
    if isinstance(joined.get("guards"), dict) and any("logs" in (m.get("guards") or {}) for m in ordered_manifests):
        joined["guards"]["logs"] = [
            log for m in ordered_manifests for log in ((m.get("guards") or {}).get("logs") or ())
        ]

    # Merge verification (cross-implementation cells and grid.threads).
    if "verification" in joined and isinstance(joined["verification"], dict):
        if "diagnostics" in joined["verification"]:
            merged_vcells = [
                copy.deepcopy(entry)
                for m in ordered_manifests
                for entry in ((m.get("verification") or {}).get("cells") or ())
            ]
            joined["verification"]["cells"] = merged_vcells
            joined["verification"]["ok"] = bool(merged_vcells) and all(c.get("agreed") for c in merged_vcells)
            joined["verification"]["status"] = "clean" if joined["verification"]["ok"] else "failed"
        grid = joined["verification"].get("grid")
        if isinstance(grid, dict) and "threads" in grid:
            all_grid_threads = [((m.get("verification") or {}).get("grid") or {}).get("threads")
                                for m in ordered_manifests]
            if len(set(all_grid_threads)) > 1:
                grid.pop("threads", None)
                if not grid:
                    joined["verification"].pop("grid", None)

    # Merge run_spec populations / cells.
    if first_has_cells:
        joined["run_spec"]["cells"] = [
            copy.deepcopy(c) for m in ordered_manifests for c in (m["run_spec"].get("cells") or ())
        ]
        joined["run_spec"]["populations"] = _merge_populations_from_cells(ordered_manifests)
    else:
        joined["run_spec"]["populations"] = _merge_populations_from_cells(ordered_manifests)

    # Merge failed_cells (if any).
    merged_failed = [
        copy.deepcopy(c) for m in ordered_manifests for c in (m.get("failed_cells") or ())
    ]
    if merged_failed:
        joined["failed_cells"] = merged_failed
    else:
        joined.pop("failed_cells", None)

    joined["result_files"] = [
        name for m in ordered_manifests for name in (m.get("result_files") or ())
    ]
    if any("verification_files" in m for m in ordered_manifests):
        joined["verification_files"] = [
            name for m in ordered_manifests for name in (m.get("verification_files") or ())
        ]
    if suite is not None:
        joined["run_spec"]["covers_declared_suite"] = (coverage_of(suite, joined) == "full")
    return ordered, joined


def join_runs(run_dirs, suite=None, *, check_coverage=True):
    """Load, cross-validate and join N archived run directories and their CSV rows.

    Returns `(ordered_source_runs, joined_manifest, rows)`. Fails on duplicate cells across CSVs.
    """
    source_runs = []
    for raw in run_dirs:
        run_dir = pathlib.Path(raw).resolve()
        manifest_path = run_dir / "run.yaml"
        if not manifest_path.exists():
            sys.exit(f"ERROR: {manifest_path} does not exist; nothing published")
        source_runs.append((run_dir, load(manifest_path)))

    ordered, joined = join_manifests(source_runs, suite=suite, check_coverage=check_coverage)

    all_rows = []
    seen_cells = {}
    policy = joined.get("timing_policy") or {}
    for src_dir, src_manifest in ordered:
        listed = src_manifest.get("result_files") or []
        if not listed:
            sys.exit(f"ERROR: {src_dir}/run.yaml names no result files; nothing published")
        missing = [f for f in listed if not (src_dir / f).exists()]
        if missing:
            sys.exit(f"ERROR: {src_dir} is missing result files named by run.yaml: {missing}; nothing published")
        src_rows = report_run.read_rows([src_dir / f for f in listed])
        axes = report_run.report_axes(src_rows, policy)
        for row in src_rows:
            key = (
                row.get("repeat", ""),
                row.get("regime", ""),
                row.get("family", ""),
                row.get("dtype", ""),
                *(row.get(a, "") for a in axes),
                row.get("m", ""),
                row.get("n", ""),
                row.get("k", ""),
                row.get("batch", ""),
                row.get("row", ""),
                row.get("threads", ""),
                row.get("note", ""),
            )
            if key in seen_cells:
                sys.exit(f"ERROR: duplicate cell {key} across joined runs "
                         f"({seen_cells[key]} and {src_dir}); nothing published")
            seen_cells[key] = src_dir
        all_rows.extend(src_rows)

    return ordered, joined, all_rows


def render_joined_page(run_dirs, *, exact_declaration=True, check_coverage=True):
    """Render the full published page text (header + report body) from N archived run directories.

    Used by both `publish_joined` and `check_generated` so publication and verification always
    produce the exact same bytes.
    """
    d = descriptor.current()
    ordered, joined, rows = join_runs(run_dirs, check_coverage=check_coverage)
    rel_dirs = []
    for src_dir, _ in ordered:
        rel = relative_or_self(src_dir, d.root)
        if rel.is_absolute():
            sys.exit(f"ERROR: {src_dir} is outside the campaign root {d.root}; nothing published")
        rel_dirs.append(rel)
    suite = report_run.declaration_for(joined, exact=exact_declaration)
    body = report_run.render(joined, suite, rows, ordered[0][0], source_runs=ordered)
    header = joined_page_header(rel_dirs)
    return ordered, joined, suite, header + body


def _write_published_page(d, report, suite, manifest, content, source_label):
    """Write `report` obeying the full-coverage protection rule, then regenerate the index."""
    report.parent.mkdir(parents=True, exist_ok=True)
    covers = coverage_of(suite, manifest) == "full"
    if covers or not report.exists():
        report.write_text(content)
        print(f"published {report.relative_to(d.root)} from {source_label} "
              f"(coverage={'full' if covers else 'partial'})")
    else:
        existing_full = published_full(report, suite)
        if existing_full:
            print(f"kept the existing {report.relative_to(d.root)}: this run is partial and the page "
                  f"already there covers the whole declaration")
        elif existing_full is None:
            print(f"kept the existing {report.relative_to(d.root)}: its provenance cannot be read, so "
                  f"this partial run will not overwrite it. Re-publish it from its own run, or say "
                  f"in the commit message why it is being replaced.")
        else:
            report.write_text(content)
            print(f"replaced the partial {report.relative_to(d.root)} with this run "
                  f"(coverage=partial): the page it held did not cover the whole declaration")
    return descriptor.run_module("gen_index", ["--write"], root=d.root).returncode


def publish(run_dir):
    """Publish one archived run directory as the cell's report, then regenerate the index."""
    d = descriptor.current()
    run_dir = pathlib.Path(run_dir).resolve()
    manifest, suite = _validate_single_run(run_dir, d)
    report = page_path(manifest)
    run_rel = relative_or_self(run_dir, d.root)
    header = page_header(run_rel)
    content = header + (run_dir / "report.md").read_text()
    return _write_published_page(d, report, suite, manifest, content, str(run_rel))


def publish_joined(run_dirs):
    """Join N archived per-thread-count run directories into one published page, then regenerate the index."""
    d = descriptor.current()
    resolved = [pathlib.Path(r).resolve() for r in run_dirs]
    if len(resolved) < 2:
        sys.exit("ERROR: publish_joined requires at least two run directories; nothing published")
    if len(set(resolved)) != len(resolved):
        sys.exit("ERROR: duplicate run directory passed to publish_report; nothing published")
    for run_dir in resolved:
        _validate_single_run(run_dir, d)
    ordered, joined, suite, content = render_joined_page(resolved, exact_declaration=True, check_coverage=True)
    report = page_path(joined)
    source_label = ", ".join(str(relative_or_self(src_dir, d.root)) for src_dir, _ in ordered)
    return _write_published_page(d, report, suite, joined, content, f"joined runs ({source_label})")


def main(argv=None, root=None):
    if root is not None:
        descriptor.set_root(root)
    ap = argparse.ArgumentParser(
        description="Publish one archived run directory, or join several per-thread-count run "
                    "directories of the same suite/profile/vendor into one published page."
    )
    ap.add_argument("run_dir", nargs="+", help="one or more archived run directories")
    args = ap.parse_args(argv)
    run_dirs = [pathlib.Path(p).resolve() for p in args.run_dir]
    if len(run_dirs) == 1:
        return publish(run_dirs[0])
    return publish_joined(run_dirs)


if __name__ == "__main__":
    sys.exit(main())
