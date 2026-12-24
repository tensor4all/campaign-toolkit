"""The state of a run whose timing is complete but whose acceptance failed (#186).

A measurement that was taken and then refused (by `validate_run`, `report_run` or the publication)
is not a failed measurement: every number is on disk. The run directory says so in a file named
`STATE`, whose first line is `STATE: <state>` and whose rest is one JSON object, so that
`campaign-submit` can read it on the measuring host without this package or a YAML parser.
"""
import json
import os
import pathlib
import shlex
import subprocess
import sys

STATE_FILE = "STATE"
ACCEPTANCE_FILE = "acceptance.json"
MEASURED_NOT_ACCEPTED = "measured-not-accepted"
# Its own exit status: not a generic failure (1), not argparse (2), not pinned.sh's 74-76.
EXIT_MEASURED_NOT_ACCEPTED = 79

TOOLKIT_ROOT = pathlib.Path(__file__).resolve().parent.parent


def toolkit_commit():
    """The commit of this toolkit's own checkout, or None for an installed distribution."""
    try:
        top = subprocess.run(["git", "-C", str(TOOLKIT_ROOT), "rev-parse", "--show-toplevel", "HEAD"],
                             capture_output=True, text=True)
    except OSError:
        return None
    lines = top.stdout.split("\n")
    if top.returncode != 0 or pathlib.Path(lines[0]).resolve() != TOOLKIT_ROOT:
        return None
    return lines[1]


def write_state(run_dir, record):
    path = pathlib.Path(run_dir) / STATE_FILE
    temporary = path.with_name(STATE_FILE + ".tmp")
    temporary.write_text(f"STATE: {record['state']}\n{json.dumps(record, indent=2)}\n")
    os.replace(temporary, path)
    return path


def read_state(run_dir):
    """The record of `<run_dir>/STATE`, or None when the run has no state file."""
    try:
        text = (pathlib.Path(run_dir) / STATE_FILE).read_text()
    except FileNotFoundError:
        return None
    return json.loads(text.partition("\n")[2])


def accept_command(run_dir, root):
    """The one command that accepts a saved run, as it can be pasted on the measuring host."""
    return (f"CAMPAIGN_ROOT={shlex.quote(str(root))} PYTHONPATH={shlex.quote(str(TOOLKIT_ROOT))} "
            f"{shlex.quote(sys.executable)} -m campaign_toolkit.accept_run {shlex.quote(str(run_dir))}")


def not_accepted_message(run_dir, root, step, error):
    return (f"ERROR: STATE: {MEASURED_NOT_ACCEPTED} - the timing is complete and the measurement is "
            f"kept in {run_dir}; it was not accepted at step '{step}':\n{error}\n"
            f"After the cause is fixed, accept the saved artifacts with:\n  {accept_command(run_dir, root)}")
