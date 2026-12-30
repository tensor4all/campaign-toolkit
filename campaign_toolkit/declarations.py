#!/usr/bin/env python3
"""Validate a campaign's declarations: the descriptor and every suite.

This is the content check a campaign (and the toolkit itself) runs in CI. It is
the schema check plus the cross-references a schema cannot express: a population
names a declared family group, a suite names declared profiles, and every engine
a suite may measure is named in the descriptor and documented in the suite.

The same functions are the static half of `record_run`: a recording calls them
before it builds or times anything, so the two cannot disagree about what a
suite declaration requires.
"""
import argparse
import json
import os
import pathlib
import shutil
import string
import sys

import yaml

from . import campaign, descriptor, diagnostics, jsonschema_lite, quiet_cell

ALLOWED_BUILD_TOKENS = ("build_script", "checkout", "upstream", "out", "binary", "vendor")
_ALL = object()


def cpu_set(text) -> set:
    cpus = set()
    for part in str(text).split(","):
        if part.strip():
            low, _, high = part.partition("-")
            cpus.update(range(int(low), int(high or low) + 1))
    return cpus


def _profile_schema():
    return json.loads((descriptor.schemas_dir() / "profile.schema.json").read_text())


def _schema_valid_profiles(profiles) -> list:
    """The profiles the suite checks can read: mappings that satisfy the profile schema."""
    schema = _profile_schema()
    return [p for p in profiles
            if isinstance(p, dict) and not jsonschema_lite.errors(p, schema)]


def check_profile(profile) -> list:
    """Problems with one hardware profile: the schema, then its thread rows against its SMT layout.

    A row must name as many measured CPUs as it has threads, never two hardware threads of one
    core, and an observer that shares no CPU with a measured core or its SMT siblings.
    """
    schema = _profile_schema()
    name = profile.get("name", "?") if isinstance(profile, dict) else "?"
    schema_errors = jsonschema_lite.errors(profile, schema)
    if schema_errors:
        return [f"profile {name}: {path}: {message}" for path, message in schema_errors]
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


def check_profile_threads(path, suite, named, d, profiles=None, *, profile=None, selected_threads=None) -> list:
    """A profile-scoped thread grid names a profile the suite lists, and every budget in it has CPUs.

    The budgets of a profile `profile_threads` names are pinned by that profile's `cpu_sets` entry
    (checked by position in `check_cpu_sets`) or else by the profile's own `thread_rows`; the same
    holds for the suite-level `threads` of a profile the `cpu_sets` mapping does not name. A
    budget neither declares would only fail at record time, after the build.
    """
    problems = []
    spec = suite["runs"][0]
    sets = spec["cpu_sets"]
    if profiles is None:
        try:
            profiles = d.profiles()
        except (descriptor.DescriptorError, OSError, yaml.YAMLError, KeyError, TypeError):
            profiles = []
    profiles = _schema_valid_profiles(profiles)
    by_name = {p["name"]: p for p in profiles
               if isinstance(p, dict) and isinstance(p.get("name"), str)}
    declared_profile_threads = spec.get("profile_threads", {})
    for name in declared_profile_threads:
        if name not in named:
            problems.append(f"{path}: profile_threads names {name!r}, which the suite does not list")
    targets = [profile] if profile is not None else named
    for name in targets:
        if name not in named:
            continue
        if isinstance(sets, dict) and name in sets:
            continue
        if not isinstance(sets, dict) and name not in declared_profile_threads:
            # One shared list pins every profile's suite-level budgets directly.
            continue
        declared = by_name.get(name)
        if declared is None:
            continue
        if declared.get("pinned") is False:
            continue
        # The budgets a profile actually measures are its populations' budgets, not the raw
        # suite-level list: a population may narrow its threads, and a profile may be measured
        # by only some populations.
        try:
            threads = list(dict.fromkeys(
                int(t) for pop in campaign.populations(suite, profile=name)
                for t in campaign.population_threads(suite, name, pop)))
        except KeyError:
            continue
        label = "profile_threads" if name in declared_profile_threads else "runs[0].threads"
        if selected_threads is not None:
            threads = [t for t in threads if t in selected_threads]
        rows = {r["threads"] for r in declared.get("thread_rows", [])}
        missing = [t for t in threads if t not in rows]
        if missing:
            if label == "profile_threads":
                problems.append(f"{path}: profile_threads gives {name!r} the budgets {threads}, but "
                                f"neither cpu_sets nor that profile's thread_rows declare CPUs for {missing}")
            else:
                problems.append(f"{path}: {label} gives {name!r} the budgets {threads}, but "
                                f"neither cpu_sets nor that profile's thread_rows declare CPUs for {missing}")
    return problems


def resolve_collector_command(cfg, root):
    """Resolve an `external_collectors` entry's `command` list against `root`.

    `{python}` expands to this recorder's interpreter so a virtualenv stays pinned. Any token
    naming an existing relative path under `root` is resolved to its absolute path, while
    interpreter names (such as `python3` or `julia`) and flags are kept as written.
    """
    root = pathlib.Path(root).resolve()
    resolved = []
    for token in cfg["command"]:
        expanded = sys.executable if token == "{python}" else token
        p = pathlib.Path(expanded)
        if not p.is_absolute() and (root / p).exists():
            resolved.append(str((root / p).resolve()))
        else:
            resolved.append(expanded)
    return resolved


def collector_hash_target(cfg, resolved_cmd, root):
    """The file whose SHA-256 identifies an external collector under timing v2."""
    root = pathlib.Path(root).resolve()
    if cfg.get("hash_file"):
        p = pathlib.Path(cfg["hash_file"])
        target = p if p.is_absolute() else (root / p).resolve()
        if not target.is_file():
            sys.exit(f"ERROR: external collector hash_file {target} does not exist")
        return target
    # Prefer the script/artifact argument (tokens after the interpreter) so `["python3",
    # "scripts/benchmark_torch.py"]` hashes the runner script rather than the interpreter binary.
    for token in list(resolved_cmd[1:]) + [resolved_cmd[0]]:
        p = pathlib.Path(token)
        if p.is_file():
            return p.resolve()
        found = shutil.which(token)
        if found and pathlib.Path(found).is_file():
            return pathlib.Path(found).resolve()
    sys.exit(f"ERROR: external collector command {resolved_cmd!r} names no hashable file; set hash_file")


def resolve_verify_arm_plan(suite, overrides, root):
    """Resolve `suite.verify.arms` + CLI overrides into `(arm_plan, full_tensor_below, key, checked)`
    or None.

    Returns None when `suite.verify.arms` is absent or declares at most one arm and no
    `--verify-arm` override was passed; passing `--verify-arm` against an undeclared name or a
    single-arm declaration is refused via `sys.exit`. For two or more arms, pre-checks that every
    declared/overridden arm source exists, contains `verify-*.csv` files, and is distinct across
    arms before building or running `verify`, then returns `[(arm_name, path_or_None), ...]` with
    this run's own arm (`None`) first so `verification.arms[0]` is the recorded arm. `checked` is
    that pre-check's `{arm_name: [Path, ...]}`, which the comparison passes back so the same
    sources are not globbed or normalized a second time; they are still resolved and `stat`ed for
    the identity check, and a missing file is still refused. The recorder's only call site builds
    `checked` from `provided`, which excludes the recorded arm (`src is None`), so the pre-checked
    entry can never override the freshly recorded `run_dir` paths passed for `verification.arms[0]`.
    """
    verify_cfg = suite.get("verify") or {}
    declared = list(verify_cfg.get("arms") or [])
    declared_names = [a["name"] for a in declared]
    dup = sorted({n for n in declared_names if declared_names.count(n) > 1})
    if dup:
        sys.exit(f"ERROR: suite.verify.arms names {dup} more than once")
    unknown = sorted(set(overrides) - set(declared_names))
    if unknown:
        sys.exit(f"ERROR: --verify-arm names {unknown}, which suite.verify.arms does not declare "
                 f"({declared_names})")
    if len(declared) <= 1:
        if overrides:
            sys.exit(f"ERROR: --verify-arm was passed ({sorted(overrides)}), but suite.verify.arms "
                     f"declares only {len(declared)} arm ({declared_names}); cross-implementation "
                     f"verification requires at least two declared arms")
        return None

    plan = []
    self_arms = []
    for entry in declared:
        name = entry["name"]
        if name in overrides:
            src = overrides[name]
        elif entry.get("verify_dir"):
            p = pathlib.Path(entry["verify_dir"])
            src = p if p.is_absolute() else (pathlib.Path(root) / p).resolve()
        else:
            src = None
            self_arms.append(name)
        plan.append((name, src))
    if len(self_arms) > 1:
        sys.exit(f"ERROR: verify.arms {self_arms} have no verify_dir and no --verify-arm override; "
                 f"only the arm being recorded may omit its path")
    # Put the recorded arm first so `verification.arms[0]` is this run's arm.
    plan.sort(key=lambda item: 0 if item[1] is None else 1)
    # Fail fast before link preflight, build, or verify if any pre-existing arm source is missing,
    # empty, a broken symlink, or points to the same verify CSV as another arm.
    provided = {name: src for name, src in plan if src is not None}
    checked = {}
    if provided:
        try:
            checked = diagnostics.check_arm_sources(provided)
        except ValueError as exc:
            sys.exit(f"ERROR: cross-implementation verification plan refused: {exc}")
    full_tensor_below = int(verify_cfg.get("full_tensor_below", 0))
    verify_key = tuple(verify_cfg.get("key") or diagnostics.KEY)
    return plan, full_tensor_below, verify_key, checked


def _suite_schema():
    return json.loads((descriptor.schemas_dir() / "benchmark-suite.schema.json").read_text())


def _invalid_shape(shape) -> "str | None":
    """Why a declared shape is unusable, or None when every dimension is a positive integer."""
    text = str(shape)
    parts = text.split("x")
    if not 1 <= len(parts) <= 3:
        return f"shape {shape!r} is not N, MxN or MxKxN"
    for part in parts:
        if not part.isdigit() or int(part) < 1:
            return f"shape {shape!r} has a dimension that is not a positive integer"
    return None


def _invalid_feature(name) -> "str | None":
    if not isinstance(name, str) or not name:
        return f"feature name {name!r} is empty or not a string"
    if "," in name or any(ch.isspace() for ch in name):
        return f"feature name {name!r} cannot be passed in a comma separated BENCH_FEATURES"
    return None


def check_collector_paths(d, names=None) -> list:
    """Paths named by the external collectors in `names` (all when None)."""
    problems = []
    collectors = d.external_collectors
    selected = list(collectors) if names is None else list(names)
    for name in selected:
        cfg = collectors.get(name)
        if not isinstance(cfg, dict):
            continue
        for index, token in enumerate(cfg.get("command") or []):
            if token == "{python}" or str(token).startswith("-"):
                continue
            if "/" in str(token) or str(token).startswith("."):
                p = pathlib.Path(token)
                if p.is_absolute():
                    # A path on another host is not checked from here.
                    continue
                full = d.root / p
                if not full.exists():
                    problems.append(f"{d.path}: external_collectors[{name!r}].command[{index}]: "
                                    f"{token!r} does not exist")
        hash_file = cfg.get("hash_file")
        if hash_file:
            p = pathlib.Path(hash_file)
            if not p.is_absolute():
                full = d.root / p
                if not full.is_file():
                    problems.append(f"{d.path}: external_collectors[{name!r}].hash_file: "
                                    f"{hash_file!r} does not exist")
        else:
            try:
                resolved = resolve_collector_command(cfg, d.root)
                collector_hash_target(cfg, resolved, d.root)
            except SystemExit as exc:
                problems.append(f"{d.path}: external_collectors[{name!r}]: "
                                f"{str(exc).removeprefix('ERROR: ')}")
    return problems


def check_descriptor(d, *, active_collectors=None) -> list:
    """Every static problem of the descriptor itself (paths, features, build template, collectors)."""
    problems = []
    # Paths the campaign repository owns and a recording will read or execute.
    if not d.profiles_file.is_file():
        problems.append(f"{d.path}: profiles_file: {d.data.get('profiles_file')!r} does not exist")
    else:
        try:
            profiles = d.profiles()
        except descriptor.DescriptorError as exc:
            problems.append(f"{d.path}: profiles_file: {str(exc).removeprefix('ERROR: ')}")
        except (OSError, yaml.YAMLError, KeyError, TypeError) as exc:
            problems.append(f"{d.path}: profiles_file: {exc}")
        else:
            for profile in profiles:
                for problem in check_profile(profile):
                    problems.append(f"{d.profiles_file}: {problem}")
    if not d.suites_dir.is_dir():
        problems.append(f"{d.path}: suites_dir: {d.data.get('suites_dir')!r} is not a directory")
    for identity in d.identities:
        raw_pin = d.identity(identity).get("pin_file")
        if raw_pin and not d.pin_file(identity).is_file():
            problems.append(f"{d.path}: {identity}.pin_file: {raw_pin!r} does not exist")
    raw_build = d.measured.get("build_script")
    if raw_build and not d.resolve(raw_build).is_file():
        problems.append(f"{d.path}: measured.build_script: {raw_build!r} does not exist")
    template = d.measured.get("build_argv")
    if template is not None:
        formatter = string.Formatter()
        for index, token in enumerate(template):
            try:
                fields = [field for _, field, _, _ in formatter.parse(token) if field is not None]
            except ValueError as exc:
                problems.append(f"{d.path}: measured.build_argv[{index}]: {exc}")
                continue
            for field in fields:
                name = field.split(".", 1)[0].split("[", 1)[0]
                if name not in ALLOWED_BUILD_TOKENS:
                    problems.append(f"{d.path}: measured.build_argv[{index}]: unknown token "
                                    f"{{{field}}} (known: {', '.join(ALLOWED_BUILD_TOKENS)})")
                elif name == "upstream" and not d.has_upstream:
                    problems.append(f"{d.path}: measured.build_argv[{index}]: uses {{upstream}}, "
                                    f"but identities has no upstream")
    raw_features = d.measured.get("features")
    if raw_features:
        for arm, feature in raw_features.items():
            if arm not in d.vendor_providers:
                problems.append(f"{d.path}: measured.features: arm {arm!r} is not in vendor_providers")
            bad = _invalid_feature(feature)
            if bad:
                problems.append(f"{d.path}: measured.features[{arm!r}]: {bad}")
    if d.measured.get("protocol", "measured") == "campaign":
        for name in ("pinned.sh", "idle_cpus.py"):
            path = d.root / "benchmarks/scripts" / name
            if not path.is_file():
                problems.append(f"{d.path}: measured.protocol: {path} does not exist")
    for name in d.external_collectors:
        if name not in d.external_providers:
            problems.append(f"{d.path}: external_collectors: {name!r} is not in external_providers")
        if name in d.vendor_providers:
            problems.append(f"{d.path}: external_collectors: {name!r} is also in vendor_providers")
    problems += check_collector_paths(d, active_collectors)
    return problems


def suite_schema_problems(path, suite) -> list:
    """Every schema violation of one suite declaration, with its file and JSON path."""
    path = pathlib.Path(path)
    return [f"{path}: {json_path}: {message}"
            for json_path, message in jsonschema_lite.errors(suite, _suite_schema())]


def check_suite(d, path, suite, profiles=None, verify_overrides=None, *, strict_declarations=True,
                recorded_profile=None, recorded_arm=_ALL, selected_threads=None) -> list:
    """Every static problem of one suite declaration, with its file and key in each message."""
    path = pathlib.Path(path)
    schema_problems = suite_schema_problems(path, suite)
    if schema_problems:
        return schema_problems
    if profiles is None:
        try:
            profiles = d.profiles()
        except (descriptor.DescriptorError, OSError, yaml.YAMLError, KeyError, TypeError):
            profiles = []
    profiles = _schema_valid_profiles(profiles)
    problems = []
    groups = set(suite["family_groups"])
    known_families = {f for g in suite["family_groups"].values() for f in g}
    named = list(dict.fromkeys(suite["required_profiles"] + suite.get("optional_profiles", [])))
    by_name = {p["name"]: p for p in profiles
               if isinstance(p, dict) and isinstance(p.get("name"), str)}
    scoped = recorded_profile is not None or recorded_arm is not _ALL
    record_arm = recorded_arm if recorded_arm is not _ALL else None
    expand_profiles = [recorded_profile] if recorded_profile is not None else named
    can_expand = True
    for run_index, spec in enumerate(suite["runs"]):
        where = f"runs[{run_index}]"
        regimes = [p["regime"] for p in spec["populations"]]
        duplicates = sorted({r for r in regimes if regimes.count(r) > 1})
        if duplicates and strict_declarations:
            problems.append(f"{path}: {where}.populations: regime label(s) {duplicates} name more "
                            f"than one population; a regime is a population identity")
        for pop_index, population in enumerate(spec["populations"]):
            pwhere = f"{where}.populations[{pop_index}]"
            unknown = set(population["groups"]) - groups
            if unknown:
                problems.append(f"{path}: {pwhere}.groups: unknown groups {sorted(unknown)}")
                can_expand = False
            pop_profiles = population.get("profiles")
            if pop_profiles is not None:
                unknown_profiles = sorted(set(pop_profiles) - set(named))
                if unknown_profiles:
                    problems.append(f"{path}: {pwhere}.profiles: population "
                                    f"{population['regime']!r} names profiles {unknown_profiles}, "
                                    f"which the suite does not list")
            for shape in population["n"]:
                bad = _invalid_shape(shape)
                if bad:
                    problems.append(f"{path}: {pwhere}.n: {bad}")
            if population.get("threads") is not None:
                targets = pop_profiles if pop_profiles is not None else named
                if recorded_profile is not None:
                    targets = [p for p in targets if p == recorded_profile]
                sets = spec["cpu_sets"]
                for target_profile in targets:
                    if not (isinstance(sets, dict) and target_profile not in sets):
                        continue
                    declared = by_name.get(target_profile)
                    if declared is None or declared.get("pinned") is False:
                        continue
                    budgets = population["threads"]
                    if selected_threads is not None:
                        budgets = [t for t in budgets if t in selected_threads]
                    rows = {r["threads"] for r in declared.get("thread_rows", [])}
                    missing = [t for t in budgets if t not in rows]
                    if missing:
                        problems.append(
                            f"{path}: {pwhere}.threads: population {population['regime']!r} gives "
                            f"{target_profile!r} the budgets {budgets}, but neither cpu_sets "
                            f"nor that profile's thread_rows declare CPUs for {missing}")
        dtypes = spec["dtypes"]
        if not dtypes:
            problems.append(f"{path}: {where}.dtypes: declares no dtype")
        duplicates = sorted({v for v in dtypes if dtypes.count(v) > 1})
        if duplicates:
            problems.append(f"{path}: {where}.dtypes: duplicate value(s) {duplicates}")
        if "order" in spec:
            order = spec["order"]
            if not order:
                problems.append(f"{path}: {where}.order: declares an empty order axis")
            duplicates = sorted({v for v in order if order.count(v) > 1})
            if duplicates:
                problems.append(f"{path}: {where}.order: duplicate value(s) {duplicates}")
        threads = spec["threads"]
        if not threads:
            problems.append(f"{path}: {where}.threads: declares no thread budget")
        duplicates = sorted({v for v in threads if threads.count(v) > 1})
        if duplicates:
            problems.append(f"{path}: {where}.threads: duplicate value(s) {duplicates}")
        if not spec["engines"]:
            problems.append(f"{path}: {where}.engines: declares no engine")
        for engine in spec["engines"]:
            # A suite still written under a historical engine name declares the current engine.
            if engine not in d.engines and d.canonical_engine(engine) not in d.engines:
                problems.append(f"{path}: {where}.engines: engine {engine!r} is not declared by the descriptor")
            elif (engine not in suite["engines_doc"]
                  and d.canonical_engine(engine) not in suite["engines_doc"]):
                problems.append(f"{path}: {where}.engines: engine {engine!r} has no engines_doc entry")
        template = d.measured.get("build_argv") or []
        if (any("{vendor}" in token for token in template)
                and not campaign.vendor_engines(spec["engines"])
                and not campaign.collector_engines(spec["engines"])):
            problems.append(f"{path}: {where}.engines: measured.build_argv requires a vendor, but "
                            f"{where}.engines has no vendor entry")
        for provider, only in spec.get("vendor_families", {}).items():
            if provider not in d.vendor_providers:
                problems.append(f"{path}: {where}.vendor_families: names {provider!r}, which is not a vendor provider")
            if set(only) - known_families:
                problems.append(f"{path}: {where}.vendor_families[{provider}]: names unknown families "
                                f"{sorted(set(only) - known_families)}")
        for provider, only in spec.get("collector_families", {}).items():
            if provider not in d.external_collectors:
                problems.append(f"{path}: {where}.collector_families: names {provider!r}, which is not an external collector")
            if set(only) - known_families:
                problems.append(f"{path}: {where}.collector_families[{provider}]: names unknown families "
                                f"{sorted(set(only) - known_families)}")
    for index, feature in enumerate(suite.get("features", [])):
        bad = _invalid_feature(feature)
        if bad:
            problems.append(f"{path}: features[{index}]: {bad}")
    if suite["id"] in d.aliases["suites"]:
        problems.append(f"{path}: id: suite id {suite['id']!r} is also a historical name "
                        f"(aliases.suites maps it to {d.aliases['suites'][suite['id']]!r}); "
                        f"a name means one suite")
    for profile in named:
        if profile not in by_name:
            problems.append(f"{path}: required_profiles/optional_profiles: unknown profile {profile!r}")
    sets = suite["runs"][0]["cpu_sets"]
    if isinstance(sets, dict):
        for profile in sets:
            if profile not in named:
                problems.append(f"{path}: runs[0].cpu_sets: names {profile!r}, which the suite does not list")
    elif len(named) > 1:
        # One list for several machines puts one machine's CPU numbers on the others: the
        # list was written for one of them, so the suite has to say which.
        problems.append(f"{path}: runs[0].cpu_sets: is one list for the profiles {named}; name the profile "
                        f"it was written for (`cpu_sets: {{{named[0]}: {sets}}}`), and the others "
                        f"take their own thread_rows")
    problems += check_profile_threads(path, suite, named, d, profiles=profiles,
                                      profile=recorded_profile, selected_threads=selected_threads)
    verify_cfg = suite.get("verify") or {}
    verify_threads = verify_cfg.get("threads")
    if verify_threads is not None and can_expand:
        for profile in expand_profiles:
            for population in campaign.populations(suite, record_arm, profile):
                budgets = campaign.population_threads(suite, profile, population)
                if int(verify_threads) not in {int(t) for t in budgets}:
                    problems.append(
                        f"{path}: verify.threads is {verify_threads}, which population "
                        f"{population['regime']!r} does not measure on {profile!r}; a grid run "
                        f"would time it but never verify it")
    verify_n = verify_cfg.get("n")
    spec0 = suite["runs"][0]
    arms = list(dict.fromkeys([*campaign.vendor_engines(spec0["engines"]),
                               *campaign.collector_engines(spec0["engines"])]))
    arm_names_to_check = arms or [None]
    if verify_n is not None:
        for shape in verify_n:
            bad = _invalid_shape(shape)
            if bad:
                problems.append(f"{path}: verify.n: {bad}")
        if can_expand:
            if scoped:
                for profile in expand_profiles:
                    declared_n = {str(n) for pop in campaign.populations(suite, record_arm, profile)
                                  for n in pop["n"]}
                    unknown = {str(n) for n in verify_n} - declared_n
                    if unknown:
                        problems.append(
                            f"{path}: verify.n: names {sorted(unknown)}, which the declaration does "
                            f"not cover for profile {profile!r}"
                            + (f" and arm {record_arm!r}" if record_arm is not None else "")
                            + "; a check may narrow the grid, never widen it")
            else:
                declared_n = set()
                for profile in named:
                    for arm in arm_names_to_check:
                        declared_n.update(str(n) for pop in campaign.populations(suite, arm, profile)
                                          for n in pop["n"])
                unknown = {str(n) for n in verify_n} - declared_n
                if unknown:
                    problems.append(
                        f"{path}: verify.n: names {sorted(unknown)}, which the declaration does "
                        f"not cover; a check may narrow the grid, never widen it")
    verify_arms = verify_cfg.get("arms") or []
    arm_names = [a["name"] for a in verify_arms]
    dup_arms = sorted({name for name in arm_names if arm_names.count(name) > 1})
    if dup_arms:
        problems.append(f"{path}: verify.arms: names {dup_arms} more than once")
    else:
        try:
            resolve_verify_arm_plan(suite, verify_overrides or {}, d.root)
        except SystemExit as exc:
            problems.append(f"{path}: verify.arms: {str(exc).removeprefix('ERROR: ')}")
    if scoped and can_expand:
        for profile in expand_profiles:
            if not campaign.populations(suite, record_arm, profile):
                problems.append(f"{path}: runs[0].populations: leaves no population for "
                                f"arm {record_arm!r} on profile {profile!r}")
            elif not campaign.threads_for(suite, profile, record_arm):
                problems.append(f"{path}: runs[0].threads: leaves no thread budget for "
                                f"arm {record_arm!r} on profile {profile!r}")
    try:
        campaign.check_cpu_sets(suite, profiles)
    except SystemExit as exc:
        problems.append(f"{path}: {str(exc).removeprefix('ERROR: ')}")
    except KeyError:
        pass
    return problems


def check(root, out=None, *, suites=None, descriptor_file=None, verify_overrides=None,
          strict_declarations=True, label="declarations") -> list:
    out = out or sys.stdout
    try:
        d = descriptor.set_root(root, descriptor_file=descriptor_file)
    except descriptor.DescriptorError as exc:
        problems = [str(exc).removeprefix("ERROR: ")]
        for problem in problems:
            print(f"FAIL {problem}", file=out)
        return problems
    problems = check_descriptor(d, active_collectors=())
    try:
        profiles = d.profiles()
    except (descriptor.DescriptorError, OSError, yaml.YAMLError, KeyError, TypeError):
        profiles = []
    profiles = _schema_valid_profiles(profiles)
    if suites is None:
        if d.suites_dir.is_dir():
            suite_paths = sorted(d.suites_dir.glob("*.yaml"))
            if not suite_paths:
                problems.append(f"{d.suites_dir}: declares no suites")
        else:
            suite_paths = []
    else:
        suite_paths = [pathlib.Path(p) for p in suites]
        if not suite_paths:
            problems.append("no suite was named")
    loaded = []
    ids = set()
    for path in suite_paths:
        try:
            suite = campaign.load(path)
        except (OSError, yaml.YAMLError, UnicodeDecodeError) as exc:
            problems.append(f"{path}: cannot read suite: {exc}")
            continue
        loaded.append((path, suite))
    # Descriptor-level cross references (aliases, collector skipped_families) are checked
    # against every suite the campaign declares, even when only one suite was named.
    context_paths = list(suite_paths)
    if d.suites_dir.is_dir():
        context_paths += [p for p in sorted(d.suites_dir.glob("*.yaml"))
                          if p.resolve() not in {q.resolve() for q in suite_paths}]
    known_families = set()
    active_collectors = set()
    context_loaded = []
    for path in context_paths:
        try:
            suite = campaign.load(path)
        except (OSError, yaml.YAMLError, UnicodeDecodeError):
            continue
        context_loaded.append((path, suite))
        if isinstance(suite, dict) and isinstance(suite.get("id"), str):
            ids.add(suite["id"])
        if jsonschema_lite.errors(suite, _suite_schema()):
            continue
        if isinstance(suite, dict) and "family_groups" in suite:
            known_families.update(f for g in suite["family_groups"].values() for f in g)
        if isinstance(suite, dict):
            for spec in suite.get("runs") or []:
                if not isinstance(spec, dict):
                    continue
                for engine in spec.get("engines") or []:
                    if isinstance(engine, str) and campaign.provider_of(engine) in d.external_collectors:
                        active_collectors.add(campaign.provider_of(engine))
    problems += check_collector_paths(d, active_collectors)
    problems += check_aliases(d, ids)
    valid_suites = 0
    for path, suite in loaded:
        schema_problems = suite_schema_problems(path, suite)
        if schema_problems:
            problems.extend(schema_problems)
            continue
        valid_suites += 1
        problems += check_suite(d, path, suite, profiles=profiles, verify_overrides=verify_overrides,
                                strict_declarations=strict_declarations)
    if valid_suites or context_loaded:
        for name, cfg in d.external_collectors.items():
            skipped = set((cfg or {}).get("skipped_families") or {})
            unknown = sorted(skipped - known_families)
            if unknown:
                problems.append(
                    f"{d.path}: external_collectors[{name!r}].skipped_families: names unknown "
                    f"families {unknown} (declared families: {sorted(known_families)})"
                )
    if not problems:
        print(f"{label} ok: {len(suite_paths)} suite(s) under {d.root}", file=out)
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
