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

from . import descriptor, quiet_cell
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
    if frequency and not frequency["ok"]:
        sys.exit(f"ERROR: {run_dir}/run.yaml records a row that cannot show it held the "
                 f"profile's min_freq_khz (threads.frequency.ok is false); the cells were measured "
                 f"under a clock dip or with no readable clock. Nothing published:\n  " + "\n  ".join(
                     f"{key}T: {p}" for key, row in frequency["rows"].items() for p in row["problems"]))
    verification = manifest.get("verification") or {}
    if verification.get("ok") is False or verification.get("status") == "failed":
        failed = [f"{cell.get('cell', '?')}: {', '.join(cell.get('problems') or ['failed'])}"
                  for cell in verification.get("cells") or [] if not cell.get("agreed")]
        detail = ("\n  " + "\n  ".join(failed)) if failed else ""
        sys.exit(f"ERROR: {run_dir}/run.yaml failed cross-implementation verification "
                 f"(verification.ok is false). Nothing published{':' + detail if detail else ''}")
    qc = manifest.get("quiet_cell")
    if qc is None:
        try:
            qc = quiet_cell.read_sidecar(run_dir)
        except (OSError, ValueError) as exc:
            sys.exit(f"ERROR: {run_dir}/{quiet_cell.QUIET_SIDECAR_NAME} is unreadable ({exc}). "
                     f"Nothing published")
    if isinstance(qc, dict):
        qc_exit = qc.get("cell_exit_code")
        qc_outcome = qc.get("cell_outcome")
        if qc.get("accepted") is False or qc_exit not in (None, 0) or qc_outcome not in (None, "accepted"):
            sys.exit(f"ERROR: {run_dir}/run.yaml records non-accepted quiet_cell state "
                     f"(accepted={qc.get('accepted')!r}, outcome={qc_outcome!r}, exit={qc_exit!r}). "
                     f"Nothing published")
        qc_ram = qc.get("ram_stage") or {}
        if qc_ram.get("enabled") and not qc_ram.get("cleaned"):
            sys.exit(f"ERROR: {run_dir}/run.yaml records uncleaned quiet_cell RAM stage "
                     f"(ram_stage.cleaned is false). Nothing published")
        if qc.get("restored_ok") is False:
            bad_units = [
                f"{s.get('unit')}: restore={s.get('restore_status')}, state={s.get('post_state')}"
                for s in qc.get("services") or []
                if s.get("restore_status") != "restored" or s.get("restore_verified") is False
            ]
            detail = ("\n  " + "\n  ".join(bad_units)) if bad_units else ""
            sys.exit(f"ERROR: {run_dir}/run.yaml records unverified quiet-cell service restoration "
                     f"(quiet_cell.restored_ok is false). Nothing published"
                     f"{':' + detail if detail else ''}")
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
