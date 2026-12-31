"""Reclass a waiting Slurm job of the calling user (``reclass <job id> <class>``).

The nice value is recomputed from the job's own time limit using the hardware
profile's class bases, and class C also moves the job's start time to the next
class C begin time when it is outside the quiet window.
"""
from __future__ import annotations

import argparse
import getpass
import os
import pathlib
import re
import sys
from typing import Any, Callable, Sequence

import yaml

from . import descriptor
from .submit import (
    SubmitError,
    CommandResult,
    class_begin,
    class_nice,
    default_runner,
    parse_job_class,
    parse_slurm_time,
    slurm_settings,
)

Runner = Callable[[list[str]], CommandResult]


def _profile_from_name_or_path(name: str) -> dict[str, Any]:
    path = pathlib.Path(name)
    if path.is_file():
        data = yaml.safe_load(path.read_text())
    else:
        candidate = descriptor.profiles_dir() / f"{name}.yaml"
        if not candidate.is_file():
            raise SubmitError(f"profile not found: {name}", exit_code=2)
        data = yaml.safe_load(candidate.read_text())
    if not isinstance(data, dict):
        raise SubmitError(f"profile {name} does not hold a mapping", exit_code=2)
    return data


def load_profile(profile_arg: str | None, cwd: pathlib.Path | None = None) -> dict[str, Any] | None:
    """Load the profile for reclass: --profile, else the cwd submit.yaml's profile, else defaults."""
    name = profile_arg
    if not name:
        config = (cwd or pathlib.Path.cwd()) / "benchmarks" / "submit.yaml"
        if config.is_file():
            try:
                data = yaml.safe_load(config.read_text())
            except (OSError, yaml.YAMLError):
                data = None
            if isinstance(data, dict) and data.get("profile"):
                name = str(data["profile"])
    return _profile_from_name_or_path(name) if name else None


def _parse_show_job(output: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for key in ("JobState", "TimeLimit", "UserId", "JobId", "JobName"):
        m = re.search(rf"(?:^|\s){key}=(\S+)", output)
        if m:
            fields[key] = m.group(1)
    return fields


def _same_user(user_id: str, user: str, uid: int) -> bool:
    m = re.fullmatch(r"(.+?)\((\d+)\)", user_id)
    if m:
        return m.group(1) == user or int(m.group(2)) == uid
    return user_id == user or user_id == str(uid)


def _next_begin(now, begin_h: int, begin_m: int):
    import datetime

    candidate = now.replace(hour=begin_h, minute=begin_m, second=0, microsecond=0)
    if candidate <= now:
        candidate += datetime.timedelta(days=1)
    return candidate


def reclass_job(
    job_id: str,
    job_class: str,
    *,
    scontrol_runner: Runner = default_runner,
    scontrol_bin: str = "scontrol",
    profile_data: dict[str, Any] | None = None,
    now=None,
    user: str | None = None,
    uid: int | None = None,
) -> dict[str, Any]:
    """Change nice/starttime of a waiting job of the calling user."""
    import datetime

    cls = parse_job_class(job_class)
    if not re.fullmatch(r"[0-9]+(?:_[0-9]+)?", str(job_id)):
        raise SubmitError(f"invalid job id {job_id!r}", exit_code=2)
    settings = slurm_settings(profile_data)
    show = scontrol_runner([scontrol_bin, "show", "job", str(job_id)])
    if show.returncode != 0:
        detail = (show.stderr or show.stdout or f"exit {show.returncode}").strip()
        raise SubmitError(f"scontrol show job {job_id} failed: {detail}", exit_code=1)
    fields = _parse_show_job(show.stdout)
    state = fields.get("JobState", "")
    if state.upper() != "PENDING":
        raise SubmitError(
            f"job {job_id} is not waiting (JobState={state or 'unknown'}); only a waiting job can be reclassed",
            exit_code=1,
        )
    current_user = user if user is not None else getpass.getuser()
    current_uid = uid if uid is not None else os.getuid()
    owner = fields.get("UserId", "")
    if not owner or not _same_user(owner, current_user, current_uid):
        raise SubmitError(
            f"job {job_id} belongs to {owner or 'an unknown user'}, not the calling user {current_user}",
            exit_code=1,
        )
    time_limit = fields.get("TimeLimit", "")
    if not time_limit or time_limit.upper() == "UNLIMITED":
        raise SubmitError(f"job {job_id} has no usable TimeLimit ({time_limit or 'missing'})", exit_code=1)
    try:
        parse_slurm_time(time_limit)
    except SubmitError as exc:
        raise SubmitError(f"job {job_id} TimeLimit {time_limit!r} is not a Slurm duration: {exc.message}",
                          exit_code=1) from exc
    nice = class_nice(cls, time_limit, settings)
    current = now or datetime.datetime.now()
    begin = class_begin(cls, settings, now=current)
    if begin is not None:
        begin_h, begin_m = (int(x) for x in begin.split(":"))
        start = _next_begin(current, begin_h, begin_m).strftime("%Y-%m-%dT%H:%M:%S")
    else:
        start = "now"
    update = scontrol_runner([
        scontrol_bin, "update", f"jobid={job_id}", f"nice={nice}", f"starttime={start}",
    ])
    if update.returncode != 0:
        detail = (update.stderr or update.stdout or f"exit {update.returncode}").strip()
        raise SubmitError(f"scontrol update job {job_id} failed: {detail}", exit_code=update.returncode or 1)
    return {
        "job_id": str(job_id),
        "class": cls,
        "nice": nice,
        "starttime": start,
        "command": [scontrol_bin, "update", f"jobid={job_id}", f"nice={nice}", f"starttime={start}"],
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="reclass",
        description="Reclass a waiting Slurm job of the calling user (changes nice and starttime).",
    )
    ap.add_argument("job_id", help="Slurm job id (must be pending and owned by the calling user)")
    ap.add_argument("job_class", metavar="CLASS", help="new class: A, B or C")
    ap.add_argument("--profile", default=None,
                    help="hardware profile name or YAML path (default: profile from benchmarks/submit.yaml, else defaults)")
    ap.add_argument("--scontrol-bin", default="scontrol", help="scontrol executable (default: scontrol)")
    return ap


def main(
    argv: Sequence[str] | None = None,
    *,
    scontrol_runner: Runner = default_runner,
    stdout: Any = None,
    stderr: Any = None,
    now=None,
    user: str | None = None,
    uid: int | None = None,
    profile_data: dict[str, Any] | None = None,
) -> int:
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr
    args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    try:
        data = profile_data
        if data is None:
            data = load_profile(args.profile)
        result = reclass_job(
            args.job_id, args.job_class,
            scontrol_runner=scontrol_runner,
            scontrol_bin=args.scontrol_bin,
            profile_data=data,
            now=now,
            user=user,
            uid=uid,
        )
    except SubmitError as exc:
        print(f"ERROR: {exc.message}", file=err_stream)
        return exc.exit_code
    print(f"job {result['job_id']}: class {result['class']} nice={result['nice']} starttime={result['starttime']}",
          file=out_stream)
    return 0


if __name__ == "__main__":
    sys.exit(main())
