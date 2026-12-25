"""Accept the saved artifacts of a run, with the current toolkit and without measuring (#186).

    python -m campaign_toolkit.accept_run <run_dir>

Runs `validate_run`, `report_run` and the publication on a run directory that is already on disk.
No measured value is touched: only `report.md`, the published page and index, `STATE` and
`acceptance.json` (which names the toolkit that measured and the toolkit that accepted) are written.
The campaign is `CAMPAIGN_ROOT`, or the current directory.
"""
import argparse
import json
import pathlib
import sys

from . import descriptor, run_state
from .campaign import load


def accept(run_dir):
    d = descriptor.current()
    run_dir = pathlib.Path(run_dir).resolve()
    manifest = load(run_dir / "run.yaml")
    state = run_state.read_state(run_dir)
    accepting_commit = run_state.toolkit_commit()
    if not accepting_commit:
        print(
            "ERROR: accepting a saved run requires campaign-toolkit from a Git checkout or a "
            "pinned Git installation (direct_url.json vcs_info.commit_id) so acceptance.json "
            "can record accepting_toolkit_commit",
            file=sys.stderr,
        )
        return 1
    measured_commit = (state or {}).get("toolkit_commit") or run_state.measured_toolkit_commit(manifest)
    if not measured_commit:
        print(
            f"ERROR: {run_dir} records no measuring toolkit commit (it was recorded from an install "
            "without Git revision metadata, or by an older toolkit), so acceptance.json cannot name "
            "measured_toolkit_commit; nothing was changed and the measurement is kept",
            file=sys.stderr,
        )
        return 1
    # A run with no state file was not refused by this toolkit (or predates the state): publication
    # is attempted, and `publish_report` refuses what may never be published.
    publish = state["publish"] if state else not manifest.get("pre_release")
    toolkits = {"measured_toolkit_commit": measured_commit,
                "accepting_toolkit_commit": accepting_commit}
    try:
        run_state.accept_artifacts(run_dir, d.root, publish=publish,
                                   pre_release=bool(manifest.get("pre_release")),
                                   problems=run_state.publication_problems(manifest))
    except run_state.NotAccepted as exc:
        if not run_state.timing_complete(manifest):
            print(run_state.incomplete_message(run_dir, manifest, exc.step, exc.error), file=sys.stderr)
            return 1
        record = run_state.state_record(manifest, publish=publish, step=exc.step, error=exc.error)
        record.update(toolkit_commit=toolkits["measured_toolkit_commit"],
                      accepting_toolkit_commit=toolkits["accepting_toolkit_commit"])
        run_state.write_state(run_dir, record)
        print(run_state.not_accepted_message(run_dir, d.root, exc.step, exc.error), file=sys.stderr)
        return run_state.EXIT_MEASURED_NOT_ACCEPTED
    (run_dir / run_state.ACCEPTANCE_FILE).write_text(json.dumps(
        {**toolkits, "accepted_at": run_state.now(), "published": publish, "refusal": state}, indent=2) + "\n")
    (run_dir / run_state.STATE_FILE).unlink(missing_ok=True)
    print(f"accepted {run_dir} (measured with toolkit {toolkits['measured_toolkit_commit']}, accepted with "
          f"{toolkits['accepting_toolkit_commit']}; {'published' if publish else 'not published'})")
    return 0


def main(argv=None, root=None):
    if root is not None:
        descriptor.set_root(root)
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    return accept(ap.parse_args(argv).run_dir)


if __name__ == "__main__":
    sys.exit(main())
