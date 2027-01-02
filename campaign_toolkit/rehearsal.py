"""Rehearsal records: proof that a suite was rehearsed before it is submitted (#214 part 2).

`record_run --rehearse-only` passes its rehearsal through `run_state.accept_artifacts`; that
writes a JSON record under
`<campaign>/target/rehearsals/<profile>/<suite>/<arm>/<revision>.json` (or `no-revision` when the
run names none) holding the hashes and identities a later `campaign-submit` compares against the
target host. The comparison lives here so `submit`, `submit_chain` and the tests use one set of
rules.
"""
from __future__ import annotations

import base64
import datetime
import hashlib
import json
import os
import pathlib
import platform
import re
import socket
import subprocess

import yaml

from . import hostinfo

SCHEMA_VERSION = 1
RECORD_DIR = pathlib.Path("target") / "rehearsals"
OVERRIDE_ENV = "CAMPAIGN_REHEARSAL_OVERRIDE"
_SCRIPT_DIRS = (pathlib.Path("scripts"), pathlib.Path("benchmarks") / "scripts")


def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def sha256_file(path):
    path = pathlib.Path(path)
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def descriptor_file(root):
    root = pathlib.Path(root).resolve()
    named = os.environ.get("CAMPAIGN_DESCRIPTOR")
    if named:
        p = pathlib.Path(named)
        return p if p.is_absolute() else root / p
    return root / "benchmarks" / "campaign.yaml"


def _descriptor_data(root, descriptor_path=None):
    if descriptor_path is not None:
        path = pathlib.Path(descriptor_path)
        if not path.is_absolute():
            path = pathlib.Path(root) / path
    else:
        path = descriptor_file(root)
    try:
        data = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError):
        return {}
    return data if isinstance(data, dict) else {}


def _key(root, path):
    path = pathlib.Path(path)
    try:
        return path.resolve().relative_to(pathlib.Path(root).resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def scripts_snapshot(root, descriptor=None):
    """SHA-256 of every campaign script that can change a run without changing a pin.

    Includes the campaign's `scripts/` and `benchmarks/scripts/` trees, the descriptor's build
    script and collector scripts, and the measured checkout's timing protocol scripts.
    """
    root = pathlib.Path(root).resolve()
    data = _descriptor_data(root) if descriptor is None else descriptor
    paths = {}

    def add(path):
        path = pathlib.Path(path)
        if path.is_file():
            paths[_key(root, path)] = sha256_file(path)

    for directory in _SCRIPT_DIRS:
        base = root / directory
        if base.is_dir():
            for path in sorted(base.rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                    add(path)

    measured = data.get("measured") or {}
    if isinstance(measured.get("build_script"), str):
        p = pathlib.Path(measured["build_script"])
        add(p if p.is_absolute() else root / p)

    for cfg in (data.get("external_collectors") or {}).values():
        if not isinstance(cfg, dict):
            continue
        if isinstance(cfg.get("hash_file"), str):
            p = pathlib.Path(cfg["hash_file"])
            add(p if p.is_absolute() else root / p)
        for token in cfg.get("command") or []:
            if not isinstance(token, str) or token.startswith("-") or token == "{python}":
                continue
            p = pathlib.Path(token)
            if not p.is_absolute():
                p = root / p
            add(p)

    if measured.get("protocol", "measured") != "campaign":
        extern = measured.get("extern_dir")
        if isinstance(extern, str):
            checkout = pathlib.Path(extern)
            checkout = checkout if checkout.is_absolute() else root / checkout
            for name in ("pinned.sh", "idle_cpus.py"):
                add(checkout / "benchmarks" / "scripts" / name)

    return {k: paths[k] for k in sorted(paths)}


def host_summary(manifest, *, hostname=None):
    host = manifest.get("host") or {}
    out = {k: host[k] for k in ("hostname", "cpu", "os", "arch", "role") if host.get(k) is not None}
    if hostname is not None:
        out["hostname"] = hostname
    if manifest.get("target_profile") is not None:
        out["profile"] = manifest["target_profile"]
    return out


def revisions_of(manifest):
    out = {}
    for name in ("library", "upstream"):
        block = manifest.get(name) or {}
        if isinstance(block, dict) and block.get("commit"):
            out[name] = block["commit"]
    extra = manifest.get("revisions")
    if isinstance(extra, dict):
        for name, commit in extra.items():
            if isinstance(name, str) and isinstance(commit, str) and commit:
                out[name] = commit
    return out


def arms_of(manifest):
    name = (manifest.get("vendor") or {}).get("name") or (manifest.get("collector") or {}).get("name")
    return [name] if name else []


def _safe(name):
    text = str(name)
    if text in (".", ".."):
        raise ValueError(f"invalid rehearsal record path component {text!r}")
    safe = re.sub(r"[^A-Za-z0-9_.+-]", "_", text)
    if safe in (".", ".."):
        raise ValueError(f"invalid rehearsal record path component {text!r}")
    return safe


def _record_revision(record):
    revisions = record.get("revisions") or {}
    if isinstance(revisions, dict):
        library = revisions.get("library")
        if isinstance(library, str) and library:
            return library
        before = revisions.get("before")
        after = revisions.get("after")
        if isinstance(before, str) and before and isinstance(after, str) and after:
            return f"{before[:12]}..{after[:12]}"
    return "no-revision"


def record_path(root, profile, suite_id, arm=None, revision=None):
    base = pathlib.Path(root) / RECORD_DIR / _safe(profile) / _safe(suite_id)
    arm_name = _safe(arm) if arm else "none"
    if revision is None:
        return base / f"{arm_name}.json"
    return base / arm_name / f"{_safe(revision)}.json"


def _same_record_identity(left, right):
    keys = ("schema_version", "suite_id", "profile", "suite_file", "suite_sha256",
            "descriptor_sha256", "scripts_sha256", "toolkit_commit", "revisions", "arms", "host")
    return all(left.get(key) == right.get(key) for key in keys)


def write_record(root, record, path=None):
    root = pathlib.Path(root).resolve()
    path = pathlib.Path(path) if path is not None else record_path(
        root, record["profile"], record["suite_id"], (record.get("arms") or [None])[0],
        _record_revision(record))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)
    return path


def build_record(root, manifest, *, suite_sha256=None, descriptor_sha256=None,
                 scripts_sha256=None, toolkit_commit=None, host=None, recorded_at=None,
                 descriptor_path=None):
    root = pathlib.Path(root).resolve()
    suite_id = manifest["suite_id"]
    profile = manifest["target_profile"]
    suite_file = manifest.get("suite_file") or f"benchmarks/suites/{suite_id}.yaml"
    if suite_sha256 is None:
        suite_sha256 = manifest.get("suite_sha256")
    if suite_sha256 is None:
        suite_sha256 = sha256_file(root / suite_file)
    if descriptor_path is not None:
        desc_path = pathlib.Path(descriptor_path)
        if not desc_path.is_absolute():
            desc_path = root / desc_path
    else:
        desc_path = descriptor_file(root)
    if descriptor_sha256 is None:
        descriptor_sha256 = sha256_file(desc_path)
    if scripts_sha256 is None:
        scripts_sha256 = scripts_snapshot(root, _descriptor_data(root, descriptor_path))
    if toolkit_commit is None:
        toolkit_commit = (manifest.get("measured_toolkit_commit")
                          or (manifest.get("toolkit") or {}).get("commit")
                          or (manifest.get("rehearsal") or {}).get("toolkit_commit"))
    return {
        "schema_version": SCHEMA_VERSION,
        "suite_id": suite_id,
        "profile": profile,
        "suite_file": suite_file,
        "suite_sha256": suite_sha256,
        "descriptor_sha256": descriptor_sha256,
        "scripts_sha256": scripts_sha256,
        "toolkit_commit": toolkit_commit,
        "revisions": revisions_of(manifest),
        "arms": arms_of(manifest),
        "threads": sorted(int(t) for t in manifest["threads"]["counts"]),
        "host": host if host is not None else host_summary(manifest),
        "recorded_at": recorded_at or manifest.get("timestamp") or now_iso(),
    }


def record_passed(root, run_dir):
    """Write the record of a rehearsal that just passed in `run_dir` (called by run_state)."""
    root = pathlib.Path(root).resolve()
    manifest = yaml.safe_load((pathlib.Path(run_dir) / "run.yaml").read_text())
    record = build_record(root, manifest)
    path = record_path(root, record["profile"], record["suite_id"],
                       (record.get("arms") or [None])[0], _record_revision(record))
    try:
        existing = json.loads(path.read_text())
    except (OSError, ValueError):
        existing = None
    if isinstance(existing, dict) and _same_record_identity(existing, record):
        merged = sorted(set(existing.get("threads") or []) | set(record.get("threads") or []))
        record = dict(record, threads=merged)
    return write_record(root, record, path=path)


def local_host(profile):
    """The host block of a rehearsal record written on this host."""
    return {
        "hostname": socket.gethostname() or platform.node(),
        "cpu": hostinfo.cpu_model() or platform.processor() or platform.machine(),
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "profile": profile,
    }


def git_head(directory):
    """HEAD commit of a Git checkout on this host, or None when it is not one."""
    if not directory:
        return None
    path = pathlib.Path(directory)
    if not path.is_dir():
        return None
    try:
        done = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                              capture_output=True, text=True)
    except OSError:
        return None
    value = (done.stdout or "").strip()
    return value if done.returncode == 0 and value else None


def paired_snapshot(root, suite_ids, *, descriptor_path=None, upstream_dir=None,
                    toolkit_root=None, toolkit_commit=None):
    """Hashes, toolkit revision and upstream HEAD of the files a paired rehearsal covers."""
    root = pathlib.Path(root).resolve()
    data = _descriptor_data(root, descriptor_path)
    if descriptor_path is not None:
        desc_path = pathlib.Path(descriptor_path)
        if not desc_path.is_absolute():
            desc_path = root / desc_path
    else:
        desc_path = descriptor_file(root)
    descriptor_hash = sha256_file(desc_path)
    scripts = scripts_snapshot(root, data)
    if toolkit_commit is None:
        if toolkit_root:
            toolkit_commit = git_head(toolkit_root)
        if toolkit_commit is None:
            from . import run_state
            toolkit_commit = run_state.toolkit_commit()
    upstream = git_head(upstream_dir)
    out = {}
    for suite_id in suite_ids:
        suite_file = f"{data.get('suites_dir', 'benchmarks/suites')}/{suite_id}.yaml"
        out[suite_id] = {
            "suite_file": suite_file,
            "suite_sha256": sha256_file(root / suite_file),
            "descriptor_sha256": descriptor_hash,
            "scripts_sha256": scripts,
            "toolkit_commit": toolkit_commit,
            "upstream": upstream,
        }
    return out


def snapshot_changes(before, after):
    """Human-readable list of what changed between two paired snapshots."""
    changes = []
    for suite in sorted(set(before) | set(after)):
        old = before.get(suite) or {}
        new = after.get(suite) or {}
        if old.get("suite_file") != new.get("suite_file"):
            changes.append(f"suite file for {suite!r} changed")
        if old.get("suite_sha256") != new.get("suite_sha256"):
            changes.append(f"suite {new.get('suite_file') or suite} changed")
        if old.get("descriptor_sha256") != new.get("descriptor_sha256"):
            changes.append("descriptor changed")
        if old.get("scripts_sha256") != new.get("scripts_sha256"):
            old_scripts = old.get("scripts_sha256") or {}
            new_scripts = new.get("scripts_sha256") or {}
            names = [name for name in sorted(set(old_scripts) | set(new_scripts))
                     if old_scripts.get(name) != new_scripts.get(name)]
            shown = ", ".join(names[:5]) + ("..." if len(names) > 5 else "")
            changes.append(f"scripts changed: {shown}")
        if old.get("toolkit_commit") != new.get("toolkit_commit"):
            changes.append("toolkit revision changed")
        if old.get("upstream") != new.get("upstream"):
            changes.append("upstream revision changed")
    return list(dict.fromkeys(changes))


def _is_paired_revisions(revisions):
    return (isinstance(revisions, dict)
            and isinstance(revisions.get("before"), str) and bool(revisions.get("before"))
            and isinstance(revisions.get("after"), str) and bool(revisions.get("after")))


def record_paired(root, *, profile, suite_id, arm=None, threads=(), before, after,
                  upstream=None, toolkit_commit=None, host=None, recorded_at=None,
                  evidence=None, descriptor_path=None, suite_sha256=None,
                  descriptor_sha256=None, scripts_sha256=None):
    """Write the paired record of a passing `rehearsal:` job on the target host."""
    if not (isinstance(before, str) and before and isinstance(after, str) and after):
        raise ValueError("a paired rehearsal record needs both before and after revisions")
    root = pathlib.Path(root).resolve()
    data = _descriptor_data(root, descriptor_path)
    suite_file = f"{data.get('suites_dir', 'benchmarks/suites')}/{suite_id}.yaml"
    manifest = {
        "suite_id": suite_id,
        "target_profile": profile,
        "suite_file": suite_file,
        "threads": {"counts": sorted(int(t) for t in threads)},
        "revisions": {"before": before, "after": after},
        "vendor": {"name": arm} if arm else {},
    }
    if upstream:
        manifest["upstream"] = {"commit": upstream}
    record = build_record(
        root, manifest, suite_sha256=suite_sha256,
        descriptor_sha256=descriptor_sha256, scripts_sha256=scripts_sha256,
        toolkit_commit=toolkit_commit,
        host=host if host is not None else local_host(profile),
        recorded_at=recorded_at, descriptor_path=descriptor_path,
    )
    record["arms"] = [arm] if arm else []
    record["evidence"] = dict(evidence or {})
    path = record_path(root, profile, suite_id, arm, _record_revision(record))
    return write_record(root, record, path=path)


def make_record(root, *, profile, suite_id, arm=None, threads=(), revisions=None,
                toolkit_commit=None, host=None, recorded_at=None, suite_file=None):
    """Build and write a single-revision record from the current campaign files (test/tool)."""
    if _is_paired_revisions(revisions):
        raise ValueError("a paired rehearsal record is written by a passing `rehearsal:` job; "
                         "make_record cannot create one")
    root = pathlib.Path(root).resolve()
    data = _descriptor_data(root)
    suite_file = suite_file or f"{data.get('suites_dir', 'benchmarks/suites')}/{suite_id}.yaml"
    suite_path = root / suite_file
    desc_path = descriptor_file(root)
    host_record = host if host is not None else local_host(profile)
    record = {
        "schema_version": SCHEMA_VERSION,
        "suite_id": suite_id,
        "profile": profile,
        "suite_file": suite_file,
        "suite_sha256": sha256_file(suite_path),
        "descriptor_sha256": sha256_file(desc_path),
        "scripts_sha256": scripts_snapshot(root, data),
        "toolkit_commit": toolkit_commit,
        "revisions": dict(revisions or {}),
        "arms": [arm] if arm else [],
        "threads": sorted(int(t) for t in threads),
        "host": host_record,
        "recorded_at": recorded_at or now_iso(),
    }
    return write_record(root, record)


def encode_override(info):
    raw = json.dumps(info, sort_keys=True).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def decode_override(text):
    try:
        data = json.loads(base64.urlsafe_b64decode(str(text).encode("ascii")).decode("utf-8"))
    except (ValueError, TypeError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def same_commit(left, right):
    left, right = str(left or "").strip().lower(), str(right or "").strip().lower()
    if not left or not right:
        return False
    if left == right:
        return True
    if re.fullmatch(r"[0-9a-f]{7,40}", left) and re.fullmatch(r"[0-9a-f]{7,40}", right):
        return left.startswith(right) or right.startswith(left)
    return False


def _short(value):
    text = str(value or "missing")
    return text[:12] if re.fullmatch(r"[0-9a-f]{12,40}", text) else text


_UNSET = object()


def validate_record(record, current, spec, *, local_toolkit_commit=None,
                    expected_suite=_UNSET, expected_arm=_UNSET, expected_threads=_UNSET,
                    receipt=None, receipt_error=None):
    """Every reason this record does not match this submission (empty list: it matches)."""
    if not isinstance(record, dict):
        return ["the rehearsal record is not a JSON object"]
    diffs = []
    spec_profile = getattr(spec, "profile", None)
    if spec_profile and record.get("profile") != spec_profile:
        diffs.append(f"profile changed: rehearsed {record.get('profile')!r}, submitting {spec_profile!r}")
    suites = list(getattr(spec, "suites", ()) or ())
    if expected_suite is not _UNSET:
        if record.get("suite_id") != expected_suite:
            diffs.append(f"suite changed: rehearsed {record.get('suite_id')!r}, submitting {expected_suite!r}")
    elif suites and record.get("suite_id") not in suites:
        diffs.append(f"suite changed: rehearsed {record.get('suite_id')!r}, submitting {suites!r}")

    suite_file = record.get("suite_file") or record.get("suite_id")
    if not record.get("suite_sha256"):
        diffs.append("record does not hold the suite hash")
    elif not current.get("suite_sha256"):
        diffs.append(f"suite changed: {suite_file} is missing on the target host")
    elif record["suite_sha256"] != current["suite_sha256"]:
        diffs.append(f"suite changed: {suite_file} sha256 {_short(record['suite_sha256'])} -> "
                     f"{_short(current['suite_sha256'])}")

    if not record.get("descriptor_sha256"):
        diffs.append("record does not hold the descriptor hash")
    elif not current.get("descriptor_sha256"):
        diffs.append("descriptor changed: the campaign descriptor is missing on the target host")
    elif record["descriptor_sha256"] != current["descriptor_sha256"]:
        diffs.append(f"descriptor changed: sha256 {_short(record['descriptor_sha256'])} -> "
                     f"{_short(current['descriptor_sha256'])}")

    rec_scripts = record.get("scripts_sha256")
    cur_scripts = current.get("scripts_sha256") or {}
    if not isinstance(rec_scripts, dict):
        diffs.append("record does not hold the scripts hash")
    else:
        for name in sorted(set(rec_scripts) | set(cur_scripts)):
            old, new = rec_scripts.get(name), cur_scripts.get(name)
            if old is None:
                diffs.append(f"scripts changed: {name} added")
            elif new is None:
                diffs.append(f"scripts changed: {name} removed")
            elif old != new:
                diffs.append(f"scripts changed: {name} sha256 {_short(old)} -> {_short(new)}")

    rec_toolkit = record.get("toolkit_commit")
    if not rec_toolkit:
        diffs.append("record does not hold the toolkit revision")
    else:
        candidates = []
        if current.get("toolkit_commit"):
            candidates.append(("target toolkit", current["toolkit_commit"]))
        if local_toolkit_commit:
            candidates.append(("submitting toolkit", local_toolkit_commit))
        if not candidates:
            diffs.append("cannot determine the current toolkit revision")
        else:
            for label, commit in candidates:
                if not same_commit(rec_toolkit, commit):
                    diffs.append(f"toolkit revision changed: rehearsed {_short(rec_toolkit)}, "
                                 f"{label} is {_short(commit)}")

    rec_revisions = record.get("revisions")
    cur_revisions = current.get("revisions") or {}
    if not isinstance(rec_revisions, dict):
        diffs.append("record does not hold the measured revisions")
    else:
        if _is_paired_revisions(rec_revisions):
            evidence = record.get("evidence")
            if not isinstance(evidence, dict) or evidence.get("kind") != "paired_rehearsal_job":
                diffs.append("record does not hold evidence of a passed paired rehearsal job")
            else:
                job_id = evidence.get("job_id")
                if not isinstance(job_id, str) or not re.fullmatch(r"[1-9][0-9]*", job_id):
                    diffs.append("the paired rehearsal job evidence names no numeric Slurm job id")
                if evidence.get("returncode") != 0:
                    diffs.append("the paired rehearsal job evidence is not a passed job")
                if not evidence.get("finished_utc"):
                    diffs.append("the paired rehearsal job evidence names no completion time")
                receipt_path = evidence.get("receipt")
                if not isinstance(receipt_path, str) or not receipt_path:
                    diffs.append("the paired rehearsal job evidence names no receipt")
                elif not os.path.isabs(receipt_path):
                    diffs.append("the paired rehearsal job receipt path is not absolute")
                elif receipt_error:
                    diffs.append(receipt_error)
                elif not isinstance(receipt, dict):
                    diffs.append("the paired rehearsal job receipt is missing on the target host")
                else:
                    if receipt.get("role") != "rehearsal":
                        diffs.append("the paired rehearsal job receipt role is not 'rehearsal'")
                    if receipt.get("status") != "ok":
                        diffs.append("the paired rehearsal job receipt status is not 'ok'")
                    if str(receipt.get("job_id")) != str(job_id):
                        diffs.append("the paired rehearsal job receipt job id does not match the evidence")
                    receipt_revs = receipt.get("revisions")
                    if not isinstance(receipt_revs, dict):
                        receipt_revs = {k: receipt.get(k) for k in ("before", "after", "upstream")
                                        if receipt.get(k)}
                    expected_revs = {k: v for k, v in rec_revisions.items() if isinstance(v, str)}
                    if receipt_revs != expected_revs:
                        diffs.append("the paired rehearsal job receipt revisions do not match the record")
        for name in sorted(set(rec_revisions) | set(cur_revisions)):
            old, new = rec_revisions.get(name), cur_revisions.get(name)
            if old is None:
                diffs.append(f"measured revision {name!r} added: target is {_short(new)}")
            elif new is None:
                diffs.append(f"measured revision {name!r} changed: rehearsed {_short(old)}, "
                             "not recorded on the target")
            elif not same_commit(old, new):
                diffs.append(f"measured revision {name!r} changed: rehearsed {_short(old)}, "
                             f"submitting {_short(new)}")

    rec_arms = set(record.get("arms") or [])
    if expected_arm is not _UNSET:
        wanted_arms = set() if expected_arm is None else {expected_arm}
        if rec_arms != wanted_arms:
            shown = "no arm" if expected_arm is None else repr(expected_arm)
            diffs.append(f"arms changed: rehearsed {sorted(rec_arms)}, submitting {shown}")
    else:
        expected_arms = set(getattr(spec, "arms", ()) or ())
        vendor = getattr(spec, "vendor", None)
        if vendor:
            expected_arms.add(vendor)
        if expected_arms and rec_arms != expected_arms:
            diffs.append(f"arms changed: rehearsed {sorted(rec_arms)}, "
                         f"submitting {sorted(expected_arms)}")

    if expected_threads is _UNSET:
        requested_threads = {int(t) for t in (getattr(spec, "threads", ()) or ())}
    else:
        requested_threads = set() if expected_threads is None else {int(t) for t in expected_threads}
    if requested_threads:
        rec_threads = {int(t) for t in (record.get("threads") or [])}
        missing = sorted(requested_threads - rec_threads)
        if not rec_threads or missing:
            diffs.append(f"thread rows changed: rehearsed {sorted(rec_threads)}, "
                         f"submitting {sorted(requested_threads)}")

    rec_host = record.get("host") or {}
    cur_host = current.get("host") or {}
    rec_hostname, cur_hostname = rec_host.get("hostname"), cur_host.get("hostname")
    if not rec_hostname:
        diffs.append("record does not name the host the rehearsal ran on")
    elif not cur_hostname:
        diffs.append("cannot determine the target host name")
    elif rec_hostname != cur_hostname:
        diffs.append(f"host changed: rehearsal ran on {rec_hostname!r} "
                     f"({rec_host.get('cpu') or 'unknown cpu'}), target host is {cur_hostname!r}")
    if not record.get("recorded_at"):
        diffs.append("record does not hold the time of the rehearsal")
    return diffs


def _recorded_at_value(record):
    text = str((record or {}).get("recorded_at") or "")
    try:
        value = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return float("-inf")
    if value.tzinfo is None:
        value = value.replace(tzinfo=datetime.timezone.utc)
    return value.timestamp()


def evaluate(spec, remote, *, local_toolkit_commit=None):
    """Find a valid record for every (suite, arm) pair this submission names."""
    entries = list((remote or {}).get("records") or [])
    explicit = getattr(spec, "rehearsal_record", None)
    if explicit and not entries:
        message = (remote or {}).get("error") or f"no rehearsal record at {explicit}"
        return {"ok": False, "record": None, "record_path": explicit,
                "diffs": [message], "host": None, "recorded_at": None}
    profile = getattr(spec, "profile", None)
    suites = list(dict.fromkeys(getattr(spec, "suites", ()) or ()))
    named_arms = list(dict.fromkeys([
        *(getattr(spec, "arms", ()) or ()),
        *([getattr(spec, "vendor", None)] if getattr(spec, "vendor", None) else []),
    ]))
    declared = (remote or {}).get("declared") or {}
    all_diffs = []
    if not profile:
        all_diffs.append("submission names no --profile; a rehearsal record cannot be matched without it")
    if not suites:
        all_diffs.append("submission names no --suite; a rehearsal record cannot be matched without it")

    pairs = []
    for suite in suites:
        info = declared.get(suite) if isinstance(declared.get(suite), dict) else {}
        if named_arms:
            arms = named_arms
        else:
            declared_arms = info.get("arms")
            arms = list(declared_arms) if declared_arms else [None]
        for arm in arms:
            pairs.append((suite, arm))

    results = []
    for suite, arm in pairs:
        info = declared.get(suite) if isinstance(declared.get(suite), dict) else {}
        if getattr(spec, "threads", ()):
            expected_threads = {int(t) for t in spec.threads}
        else:
            by_arm = info.get("arm_threads")
            declared_threads = (by_arm.get(arm) if isinstance(by_arm, dict) and arm is not None
                                else info.get("threads"))
            expected_threads = ({int(t) for t in declared_threads}
                                if isinstance(declared_threads, list) else None)
        candidates = []
        for entry in entries:
            record = entry.get("record")
            if not isinstance(record, dict) or record.get("suite_id") != suite:
                continue
            rec_arms = set(record.get("arms") or [])
            if (arm is None and not rec_arms) or (arm is not None and rec_arms == {arm}):
                candidates.append(entry)
        pair_label = f"suite {suite!r}" + (f" arm {arm!r}" if arm is not None else " (no arm)")
        if not candidates:
            results.append(([f"no passed rehearsal record found for {pair_label}"], None, suite, arm))
            continue
        evaluated = []
        for entry in candidates:
            record = entry.get("record")
            current = entry.get("current") or {}
            if entry.get("error"):
                diffs = [entry["error"]]
            else:
                diffs = validate_record(
                    record, current, spec, local_toolkit_commit=local_toolkit_commit,
                    expected_suite=suite, expected_arm=arm, expected_threads=expected_threads,
                    receipt=entry.get("receipt"), receipt_error=entry.get("receipt_error"))
            if expected_threads is None:
                diffs.insert(0, f"submission names no --threads and {pair_label} declares no thread rows "
                                "to resolve them")
            evaluated.append((diffs, entry))
        evaluated.sort(key=lambda item: (
            len(item[0]), -_recorded_at_value(item[1].get("record"))))
        diffs, chosen = evaluated[0]
        results.append((diffs, chosen, suite, arm))

    diffs_out = list(all_diffs)
    chosen_records = []
    chosen_entries = []
    for diffs, entry, suite, arm in results:
        if diffs:
            if len(pairs) > 1:
                label = f"suite {suite!r}" + (f" arm {arm!r}" if arm is not None else " (no arm)")
                diffs_out.extend(f"{label}: {diff}" for diff in diffs)
            else:
                diffs_out.extend(diffs)
        elif entry is not None:
            chosen_entries.append(entry)
            if isinstance(entry.get("record"), dict):
                chosen_records.append(entry["record"])

    if not pairs and not entries:
        diffs_out.append("no passed rehearsal record found on the target host")
    if not pairs and entries and not all_diffs:
        diffs_out.append("no passed rehearsal record found on the target host")

    ok = not diffs_out
    if ok:
        chosen = chosen_entries[0] if chosen_entries else None
    elif results:
        best = min(results, key=lambda item: len(item[0]))
        chosen = best[1]
    else:
        chosen = None
    record = chosen.get("record") if chosen and isinstance(chosen.get("record"), dict) else None
    paths = [entry.get("path") for entry in chosen_entries if entry.get("path")]
    record_path = chosen.get("path") if chosen else None
    if ok and len(paths) > 1:
        record_path = ", ".join(paths)
    return {
        "ok": ok,
        "record": record,
        "record_path": record_path,
        "diffs": diffs_out,
        "host": (record or {}).get("host"),
        "recorded_at": (record or {}).get("recorded_at"),
        "records": chosen_records if ok else [],
    }
