#!/usr/bin/env python3
"""Validate a campaign's declarations: the descriptor and every suite.

This is the content check a campaign (and the toolkit itself) runs in CI. It is
the schema check plus the cross-references a schema cannot express: a population
names a declared family group, a suite names declared profiles, and every engine
a suite may measure is named in the descriptor and documented in the suite.
"""
import argparse
import json
import os
import pathlib
import sys

from . import descriptor, jsonschema_lite, quiet_cell
from .campaign import check_cpu_sets, load, population_threads, populations


def cpu_set(text) -> set:
    cpus = set()
    for part in str(text).split(","):
        if part.strip():
            low, _, high = part.partition("-")
            cpus.update(range(int(low), int(high or low) + 1))
    return cpus


def check_profile(profile) -> list:
    """Problems with one hardware profile: the schema, then its thread rows against its SMT layout.

    A row must name as many measured CPUs as it has threads, never two hardware threads of one
    core, and an observer that shares no CPU with a measured core or its SMT siblings.
    """
    schema = json.loads((descriptor.schemas_dir() / "profile.schema.json").read_text())
    name = profile.get("name", "?")
    try:
        jsonschema_lite.validate(profile, schema)
    except jsonschema_lite.ValidationError as exc:
        return [f"profile {name}: {exc.json_path}: {exc.message}"]
    smt = profile.get("smt") or {"threads_per_core": 1, "sibling_offset": profile["logical_cpus"]}
    offset, everything = smt["sibling_offset"], set(range(profile["logical_cpus"]))
    problems = []
    if profile.get("pinned") is False and profile.get("thread_rows"):
        problems.append(f"profile {name}: declares pinned: false and thread_rows; an unpinned "
                        f"host has no CPUs to place a row on")
    for row in profile.get("thread_rows", []):
        measured, observer = cpu_set(row["measured"]), cpu_set(row["observer"])
        where = f"profile {name}: {row['threads']}T row"
        cores = [cpu % offset for cpu in measured]
        if len(measured) != row["threads"]:
            problems.append(f"{where}: {len(measured)} measured CPUs for {row['threads']} threads")
        if len(set(cores)) != len(cores):
            problems.append(f"{where}: two hardware threads of one core are measured")
        if not (measured | observer) <= everything:
            problems.append(f"{where}: a CPU is outside 0-{profile['logical_cpus'] - 1}")
        checked = {c % offset + k * offset for c in measured for k in range(smt["threads_per_core"])}
        if observer & checked:
            problems.append(f"{where}: the observer shares CPUs {sorted(observer & checked)} with the "
                            f"measured cores or their SMT siblings")
    qc = profile.get("quiet_cell")
    if isinstance(qc, dict) and qc.get("user_units") is not None:
        try:
            quiet_cell.validate_units(qc["user_units"])
        except ValueError as exc:
            problems.append(f"profile {name}: quiet_cell.user_units: {exc}")
    return problems


def check_aliases(d, suite_ids) -> list:
    """A historical name points at a current one, and is not itself a current name."""
    problems = []
    for old, new in d.aliases["suites"].items():
        if new not in suite_ids:
            problems.append(f"aliases.suites: {old!r} -> {new!r}, which no suite under "
                            f"{d.data['suites_dir']} declares")
    for old, new in d.aliases["engines"].items():
        if new not in d.engines:
            problems.append(f"aliases.engines: {old!r} -> {new!r}, which the descriptor's engines do not declare")
        if old in d.engines:
            problems.append(f"aliases.engines: {old!r} is both a historical and a current engine name")
    return problems


def check_profile_threads(path, suite, named, d) -> list:
    """A profile-scoped thread grid names a profile the suite lists, and every budget in it has CPUs.

    The budgets of a profile `profile_threads` names are pinned by that profile's `cpu_sets` entry
    (checked by position in `check_cpu_sets`) or else by the profile's own `thread_rows`; a budget
    neither declares would only fail at record time, after the build.
    """
    problems = []
    spec = suite["runs"][0]
    sets = spec["cpu_sets"]
    by_name = {p["name"]: p for p in d.profiles()}
    for profile, threads in spec.get("profile_threads", {}).items():
        if profile not in named:
            problems.append(f"{path}: profile_threads names {profile!r}, which the suite does not list")
            continue
        if isinstance(sets, dict) and profile in sets:
            continue
        declared = by_name.get(profile, {})
        if declared.get("pinned") is False:
            continue
        rows = {r["threads"] for r in declared.get("thread_rows", [])}
        missing = [t for t in threads if t not in rows]
        if missing:
            problems.append(f"{path}: profile_threads gives {profile!r} the budgets {threads}, but "
                            f"neither cpu_sets nor that profile's thread_rows declare CPUs for {missing}")
    return problems


def check(root, out=None) -> list:
    out = out or sys.stdout
    d = descriptor.set_root(root)
    problems = []
    schema = json.loads((descriptor.schemas_dir() / "benchmark-suite.schema.json").read_text())
    profiles = set(d.profile_names())
    engines = set(d.engines)
    suites = sorted(d.suites_dir.glob("*.yaml"))
    if not suites:
        problems.append(f"{d.suites_dir} declares no suites")
    ids = set()
    for path in suites:
        data = load(path)
        if isinstance(data, dict) and isinstance(data.get("id"), str):
            ids.add(data["id"])                 # anything else is reported by the schema below
    problems += check_aliases(d, ids)
    for name in d.external_collectors:
        if name not in d.external_providers:
            problems.append(f"{d.path}: external_collectors names {name!r}, which is not in external_providers")
        if name in d.vendor_providers:
            problems.append(f"{d.path}: external_collectors names {name!r}, which is also in vendor_providers")
    known_families = set()
    valid_suites = 0
    for path in suites:
        suite = load(path)
        try:
            jsonschema_lite.validate(suite, schema)
        except jsonschema_lite.ValidationError as exc:
            problems.append(f"{path}: {exc.json_path}: {exc.message}")
            continue
        valid_suites += 1
        groups = set(suite["family_groups"])
        known_families.update(f for g in suite["family_groups"].values() for f in g)
        named = list(dict.fromkeys(suite["required_profiles"] + suite.get("optional_profiles", [])))
        by_name = {p["name"]: p for p in d.profiles()}
        for spec in suite["runs"]:
            # A regime is a *population's* identity, not a bare shape class: the harness's raw-data
            # file names, its skip keys and the report's tables are all keyed by it, so two
            # populations under one label would overwrite each other's evidence.
            regimes = [p["regime"] for p in spec["populations"]]
            duplicates = sorted({r for r in regimes if regimes.count(r) > 1})
            if duplicates:
                problems.append(f"{path}: regime label(s) {duplicates} name more than one "
                                f"population; a regime is a population identity")
            for population in spec["populations"]:
                unknown = set(population["groups"]) - groups
                if unknown:
                    problems.append(f"{path}: population names unknown groups {sorted(unknown)}")
                scoped = population.get("profiles")
                if scoped is not None:
                    unknown_profiles = sorted(set(scoped) - set(named))
                    if unknown_profiles:
                        problems.append(f"{path}: population {population['regime']!r} names "
                                        f"profiles {unknown_profiles}, which the suite does not list")
                if population.get("threads") is not None:
                    targets = scoped if scoped is not None else named
                    sets = spec["cpu_sets"]
                    for profile in targets:
                        if isinstance(sets, dict) and profile in sets:
                            continue
                        declared = by_name.get(profile, {})
                        if declared.get("pinned") is False:
                            continue
                        rows = {r["threads"] for r in declared.get("thread_rows", [])}
                        missing = [t for t in population["threads"] if t not in rows]
                        if missing:
                            problems.append(
                                f"{path}: population {population['regime']!r} gives {profile!r} the "
                                f"budgets {population['threads']}, but neither cpu_sets nor that "
                                f"profile's thread_rows declare CPUs for {missing}")
            known = {f for g in suite["family_groups"].values() for f in g}
            for provider, only in spec.get("vendor_families", {}).items():
                if provider not in d.vendor_providers:
                    problems.append(f"{path}: vendor_families names {provider!r}, which is not a vendor provider")
                if set(only) - known:
                    problems.append(f"{path}: vendor_families[{provider}] names unknown families "
                                    f"{sorted(set(only) - known)}")
            for provider, only in spec.get("collector_families", {}).items():
                if provider not in d.external_collectors:
                    problems.append(f"{path}: collector_families names {provider!r}, which is not an external collector")
                if set(only) - known:
                    problems.append(f"{path}: collector_families[{provider}] names unknown families "
                                    f"{sorted(set(only) - known)}")
            for engine in spec["engines"]:
                # A suite still written under a historical engine name declares the current engine.
                if engine not in engines and d.canonical_engine(engine) not in engines:
                    problems.append(f"{path}: engine {engine!r} is not declared by the descriptor")
                elif (engine not in suite["engines_doc"]
                      and d.canonical_engine(engine) not in suite["engines_doc"]):
                    problems.append(f"{path}: engine {engine!r} has no engines_doc entry")
        if suite["id"] in d.aliases["suites"]:
            problems.append(f"{path}: suite id {suite['id']!r} is also a historical name "
                            f"(aliases.suites maps it to {d.aliases['suites'][suite['id']]!r}); "
                            f"a name means one suite")
        for profile in named:
            if profile not in profiles:
                problems.append(f"{path}: unknown profile {profile!r}")
        sets = suite["runs"][0]["cpu_sets"]
        if isinstance(sets, dict):
            for profile in sets:
                if profile not in named:
                    problems.append(f"{path}: cpu_sets names {profile!r}, which the suite does not list")
        elif len(named) > 1:
            # One list for several machines puts one machine's CPU numbers on the others: the
            # list was written for one of them, so the suite has to say which.
            problems.append(f"{path}: cpu_sets is one list for the profiles {named}; name the profile "
                            f"it was written for (`cpu_sets: {{{named[0]}: {sets}}}`), and the others "
                            f"take their own thread_rows")
        problems += check_profile_threads(path, suite, named, d)
        verify_threads = (suite.get("verify") or {}).get("threads")
        if verify_threads is not None:
            for profile in named:
                for population in populations(suite, None, profile):
                    budgets = population_threads(suite, profile, population)
                    if int(verify_threads) not in {int(t) for t in budgets}:
                        problems.append(
                            f"{path}: verify.threads is {verify_threads}, which population "
                            f"{population['regime']!r} does not measure on {profile!r}; a grid run "
                            f"would time it but never verify it")
        verify_arms = (suite.get("verify") or {}).get("arms") or []
        arm_names = [a["name"] for a in verify_arms]
        dup_arms = sorted({name for name in arm_names if arm_names.count(name) > 1})
        if dup_arms:
            problems.append(f"{path}: verify.arms names {dup_arms} more than once")
        try:
            check_cpu_sets(suite, d.profiles())
        except SystemExit as exc:
            problems.append(f"{path}: {str(exc).removeprefix('ERROR: ')}")
    if valid_suites:
        for name, cfg in d.external_collectors.items():
            skipped = set((cfg or {}).get("skipped_families") or {})
            unknown = sorted(skipped - known_families)
            if unknown:
                problems.append(
                    f"{d.path}: external_collectors[{name!r}].skipped_families names unknown "
                    f"families {unknown} (declared families: {sorted(known_families)})"
                )
    for profile in d.profiles():
        problems.extend(check_profile(profile))
    if not problems:
        print(f"declarations ok: {len(suites)} suite(s) under {d.root}", file=out)
    for problem in problems:
        print(f"FAIL {problem}", file=out)
    return problems


def main(argv=None, root=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="the campaign root (default: $CAMPAIGN_ROOT or cwd)")
    args = ap.parse_args(argv)
    target = root or args.root or os.environ.get("CAMPAIGN_ROOT") or pathlib.Path.cwd()
    problems = check(target)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
