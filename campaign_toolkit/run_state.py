"""The state of a run whose timing is complete but whose acceptance failed (#186).

A measurement that was taken and then refused (by `validate_run`, `report_run` or the publication)
is not a failed measurement: every number is on disk. The run directory says so in a file named
`STATE`, whose first line is `STATE: <state>` and whose rest is one JSON object, so that
`campaign-submit` can read it on the measuring host without this package or a YAML parser.
"""
import datetime
import importlib.metadata
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys

from . import allocation, descriptor

STATE_FILE = "STATE"
ACCEPTANCE_FILE = "acceptance.json"
MEASURED_NOT_ACCEPTED = "measured-not-accepted"
# Its own exit status: not a generic failure (1), not argparse (2), not pinned.sh's 74-76.
EXIT_MEASURED_NOT_ACCEPTED = 79

TOOLKIT_ROOT = pathlib.Path(__file__).resolve().parent.parent
_COMMIT_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_DIST_NAME = "campaign-toolkit"


def _installed_git_commit(root):
    """The pinned Git commit recorded in PEP 610 `direct_url.json` beside `root`, or None."""
    for dist in importlib.metadata.distributions(path=[str(root)]):
        meta = dist.metadata
        if not meta:
            continue
        name = re.sub(r"[-_.]+", "-", (meta.get("Name") or "")).lower()
        if name != _DIST_NAME:
            continue
        raw = dist.read_text("direct_url.json")
        if not raw:
            continue
        try:
            info = json.loads(raw)
        except (ValueError, TypeError):
            continue
        vcs = info.get("vcs_info") if isinstance(info, dict) else None
        if not isinstance(vcs, dict) or vcs.get("vcs") != "git":
            continue
        commit = vcs.get("commit_id")
        if isinstance(commit, str) and _COMMIT_RE.fullmatch(commit.strip()):
            return commit.strip()
    return None


def _checkout_head_without_git(root):
    """Read HEAD of a Git checkout (including a linked worktree) when `git` is not on PATH."""
    root = pathlib.Path(root)
    git_dir = root / ".git"
    if git_dir.is_file():
        text = git_dir.read_text(errors="replace").strip()
        if not text.startswith("gitdir:"):
            return None
        git_dir = (root / text.split(":", 1)[1].strip()).resolve()
    try:
        head = (git_dir / "HEAD").read_text().strip()
    except OSError:
        return None
    if re.fullmatch(r"[0-9a-fA-F]{40}", head):
        return head
    if not head.startswith("ref: "):
        return None
    ref = head.split(" ", 1)[1].strip()
    # A linked worktree keeps its HEAD here but shares refs with the main repository,
    # whose git dir is named by `commondir` (usually `../..`).
    try:
        commondir = (git_dir / "commondir").read_text().strip()
    except OSError:
        commondir = ""
    common_dir = (git_dir / commondir).resolve() if commondir else git_dir
    bases = (git_dir,) if common_dir == git_dir else (git_dir, common_dir)
    for base in bases:
        for candidate in (base / ref, base / "packed-refs"):
            try:
                lines = candidate.read_text().splitlines()
            except OSError:
                continue
            if candidate.name != "packed-refs":
                value = lines[0].strip() if lines else ""
                if re.fullmatch(r"[0-9a-fA-F]{40}", value):
                    return value
            else:
                for line in lines:
                    parts = line.split()
                    if len(parts) == 2 and parts[1] == ref and re.fullmatch(r"[0-9a-fA-F]{40}", parts[0]):
                        return parts[0]
    return None


def toolkit_commit():
    """The Git commit of this toolkit (from its own checkout or a pinned Git install), or None."""
    root = pathlib.Path(TOOLKIT_ROOT).resolve()
    try:
        top = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel", "HEAD"],
                             capture_output=True, text=True)
    except OSError:
        top = None
    if top is not None:
        lines = (top.stdout or "").splitlines()
        if top.returncode == 0 and len(lines) == 2 and pathlib.Path(lines[0]).resolve() == root:
            return lines[1].strip()
    return _installed_git_commit(root) or _checkout_head_without_git(root)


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


class NotAccepted(Exception):
    """A saved run that was refused: `step` names what refused it, `error` says why."""

    def __init__(self, step, error):
        super().__init__(f"{step}: {error}")
        self.step = step
        self.error = error


def state_record(manifest, *, publish, step, error):
    """What `STATE` says: the identity of the run (what `campaign-submit` matches) and the refusal."""
    return {
        "state": MEASURED_NOT_ACCEPTED,
        "step": step,
        "error": error,
        "suite_id": manifest["suite_id"],
        "arm": (manifest.get("vendor") or manifest.get("collector") or {}).get("name"),
        "profile": manifest["target_profile"],
        "threads": manifest["threads"]["counts"],
        "toolkit_commit": measured_toolkit_commit(manifest),
        "publish": publish,
        "recorded_at": now(),
    }


def timing_complete(manifest):
    """Whether every timing cell produced its measurement; only then can a run be `STATE` marked."""
    return not manifest.get("failed_cells")


def incomplete_message(run_dir, manifest, step, error):
    cells = ", ".join(record["cell"] for record in manifest["failed_cells"])
    return (f"ERROR: the measurement is incomplete (failed timing cell(s): {cells}) and the run was refused "
            f"at step '{step}':\n{error}\nIts artifacts are kept in {run_dir}; it is not marked "
            f"{MEASURED_NOT_ACCEPTED}.")


def measured_toolkit_commit(manifest):
    return (manifest.get("measured_toolkit_commit")
            or (manifest.get("toolkit") or {}).get("commit")
            or (manifest.get("rehearsal") or {}).get("toolkit_commit"))


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def publication_problems(manifest, *, outer_services=False):
    """Recorded findings that keep a complete run from being accepted, one line each."""
    problems = []
    allocation_record = manifest["threads"].get("allocation")
    if allocation_record and not allocation_record["ok"]:
        problems.append("threads.allocation.ok is false: " + "; ".join(allocation.problems_of(allocation_record)))
    frequency_record = manifest["threads"].get("frequency")
    if frequency_record and not frequency_record["ok"]:
        problems.append("threads.frequency.ok is false: frequency evidence is missing")
    quiet_record = manifest.get("quiet_cell")
    if quiet_record and not outer_services and not quiet_record.get("restored_ok", True):
        problems.append("quiet_cell.restored_ok is false: service restoration was not verified")
    return problems


def accept_artifacts(run_dir, root, *, publish, pre_release=False, problems=(), rehearsal=False):
    """`validate_run` -> `report_run` -> publication on a saved run directory.

    The recorder, its rehearsal and `accept_run` all go through here, so what a rehearsal passes is
    what the real run and a later acceptance execute. Raises `NotAccepted` naming the failing step;
    `problems` are findings that refuse the publication after the report was written.
    """
    run_dir = pathlib.Path(run_dir)
    step = "validate_run"
    try:
        if not rehearsal:
            raw_override = os.environ.get("CAMPAIGN_REHEARSAL_OVERRIDE")
            if raw_override:
                from . import rehearsal as rehearsal_mod
                info = rehearsal_mod.decode_override(raw_override)
                if isinstance(info, dict) and str(info.get("reason") or "").strip():
                    step = "rehearsal_override"
                    (run_dir / "rehearsal-override.json").write_text(
                        json.dumps({**info, "reason": info["reason"].strip(),
                                    "stored_at": now()}, indent=2, sort_keys=True) + "\n")
        step = "validate_run"
        args = [str(run_dir / "run.yaml")] + (["--allow-pre-release"] if pre_release else [])
        if rehearsal:
            args.append("--rehearsal")
        result = descriptor.run_module("validate_run", args, root=root, capture=True)
        output = result.stdout + result.stderr
        print(output, file=sys.stderr)
        if result.returncode != 0:
            raise NotAccepted(step, f"run.yaml does not validate\n{output.strip()}")
        step = "report_run"
        result = subprocess.run([sys.executable, "-m", "campaign_toolkit.report_run", "--run-dir", str(run_dir)],
                                env=dict(os.environ, CAMPAIGN_ROOT=str(root)), cwd=str(TOOLKIT_ROOT),
                                capture_output=True, text=True)
        output = (result.stdout or "") + (result.stderr or "")
        print(output, file=sys.stderr)
        if result.returncode != 0:
            raise NotAccepted(step, output.strip() or f"exit {result.returncode}")
        step = "publication"
        if problems:
            raise NotAccepted(step, "\n".join(problems))
        if publish:
            step = "publish_report"
            result = descriptor.run_module("publish_report", [str(run_dir)], root=root, capture=True)
            output = (result.stdout or "") + (result.stderr or "")
            print(output, file=sys.stderr)
            if result.returncode != 0:
                raise NotAccepted(step, output.strip() or f"exit {result.returncode}")
        if rehearsal:
            from . import rehearsal as rehearsal_mod
            step = "rehearsal_record"
            rehearsal_mod.record_passed(root, run_dir)
    except NotAccepted:
        raise
    except (Exception, SystemExit) as exc:
        raise NotAccepted(step, f"{type(exc).__name__}: {exc}") from exc


def accept_command(run_dir, root):
    """The one command that accepts a saved run, as it can be pasted on the measuring host."""
    return (f"CAMPAIGN_ROOT={shlex.quote(str(root))} PYTHONPATH={shlex.quote(str(TOOLKIT_ROOT))} "
            f"{shlex.quote(sys.executable)} -m campaign_toolkit.accept_run {shlex.quote(str(run_dir))}")


def not_accepted_message(run_dir, root, step, error):
    return (f"ERROR: STATE: {MEASURED_NOT_ACCEPTED} - the timing is complete and the measurement is "
            f"kept in {run_dir}; it was not accepted at step '{step}':\n{error}\n"
            f"After the cause is fixed, accept the saved artifacts with:\n  {accept_command(run_dir, root)}")


def main(argv=None):
    """`python -m campaign_toolkit.run_state [--no-publish] <run_dir> <step> <error>`: mark a saved run (for bench_ram.sh)."""
    import argparse
    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--no-publish", action="store_true")
    ap.add_argument("run_dir")
    ap.add_argument("step")
    ap.add_argument("error")
    args = ap.parse_args(argv)
    manifest = yaml.safe_load((pathlib.Path(args.run_dir) / "run.yaml").read_text())
    if not timing_complete(manifest):
        print(incomplete_message(args.run_dir, manifest, args.step, args.error), file=sys.stderr)
        return 1
    write_state(args.run_dir, state_record(manifest, publish=not args.no_publish, step=args.step, error=args.error))
    print(not_accepted_message(args.run_dir, os.environ.get("CAMPAIGN_ROOT") or os.getcwd(), args.step, args.error),
          file=sys.stderr)
    return EXIT_MEASURED_NOT_ACCEPTED


if __name__ == "__main__":
    sys.exit(main())
