#!/usr/bin/env python3
"""Publish one recorded run as the cell's report, then regenerate the index.

This is the only place the publish rule lives, so `record_run` and a manual
re-publish after a report-format change cannot disagree:

* a run that did not cover the suite's declared spec never displaces the
  published report;
* the published file is a copy of the run's own report, so the report and the
  raw data it came from cannot drift apart.
"""
import argparse
import pathlib
import sys

from . import descriptor, quiet_cell, validate_run
from .campaign import coverage_of, find_suite, load, page_relative, page_source


def page_header(run_rel):
    """The first lines of a published page: the run it is a copy of (`campaign.page_source` reads
    it back, and `check_generated` rebuilds the page from it)."""
    return (f"<!-- generated from {pathlib.PurePosixPath(run_rel)}/report.md "
            f"by scripts/publish_report.py; the report below is the source of truth -->\n\n")


def page_path(manifest):
    """The page this run would be published to. The rule lives in `campaign.py`, with the
    index that has to agree with it.
    """
    return descriptor.root() / page_relative(manifest["target_profile"], manifest["suite_id"], manifest)


def published_full(report, suite):
    """Whether the page already published for this revision covers the whole declaration.

    Read from the run the page itself names, and judged by the same coverage rule the index
    uses. A page whose provenance cannot be read is not full: unknown is not a licence to
    overwrite it, and it is not a licence to protect it either -- it is a reason to look.
    """
    source = page_source(report)
    manifest = source / "run.yaml" if source else None
    if manifest is None or not manifest.exists():
        return None
    return coverage_of(suite, load(manifest)) == "full"


def publish(run_dir):
    d = descriptor.current()
    manifest = load(run_dir / "run.yaml")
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
    report = page_path(manifest)
    report.parent.mkdir(parents=True, exist_ok=True)
    covers = coverage_of(suite, manifest) == "full"
    header = page_header(run_dir.relative_to(d.root))
    if covers or not report.exists():
        report.write_text(header + (run_dir / "report.md").read_text())
        print(f"published {report.relative_to(d.root)} from {run_dir.relative_to(d.root)} "
              f"(coverage={'full' if covers else 'partial'})")
    elif published_full(report, suite):
        print(f"kept the existing {report.relative_to(d.root)}: this run is partial and the page "
              f"already there covers the whole declaration")
    elif published_full(report, suite) is None:
        print(f"kept the existing {report.relative_to(d.root)}: its provenance cannot be read, so "
              f"this partial run will not overwrite it. Re-publish it from its own run, or say "
              f"in the commit message why it is being replaced.")
    else:
        report.write_text(header + (run_dir / "report.md").read_text())
        print(f"replaced the partial {report.relative_to(d.root)} with this run "
              f"(coverage=partial): the page it held did not cover the whole declaration")
    return descriptor.run_module("gen_index", ["--write"], root=d.root).returncode


def main(argv=None, root=None):
    if root is not None:
        descriptor.set_root(root)
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    args = ap.parse_args(argv)
    return publish(pathlib.Path(args.run_dir).resolve())


if __name__ == "__main__":
    sys.exit(main())
