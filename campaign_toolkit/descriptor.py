"""The per-campaign descriptor: every campaign-specific constant in one file.

The toolkit's seven entry points are campaign-agnostic. What a campaign *is* --
its measured project, its vendor arms, its engine names, where its results live,
how a published page is named and what its report header says -- comes from
`benchmarks/campaign.yaml` at the campaign root, validated against
`schemas/campaign.schema.json` before any of it is used.
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import yaml

from . import jsonschema_lite

DEFAULT_RELPATH = "benchmarks/campaign.yaml"
SCHEMA_RELPATH = "schemas/campaign.schema.json"

# How a cell is named in a report table and in a comparison when the descriptor does
# not say: the shape, the batch and the engine row, at the thread budget.
DEFAULT_CASE_LABEL = "`{family}/{dims}/b{batch}` @{threads}T {row}"

# The paragraph a report prints above its tables about what the harness's `verify` pass
# established, when the campaign's descriptor does not say. It is a campaign's own
# account of its harness, so a campaign with different checks states it in `report`.
DEFAULT_VERIFY_NOTE = """Every row below passed `{binary} verify` on the same grid before timing: the
providers' factorizations are checked against each provider's documented convention
(reconstruction, orthonormality, residuals), not against each other's floating-point
output. Times are milliseconds, the best wall time per case and engine row; with more
than one complete set repeat the table shows the best repeat, and the A/A spread is
reported at its foot."""

_current: "Descriptor | None" = None


def descriptor_path(root) -> pathlib.Path:
    """The descriptor file a campaign names, defaulting to `<root>/benchmarks/campaign.yaml`.

    `CAMPAIGN_DESCRIPTOR` overrides it, as an absolute path or one relative to the
    campaign root, for a layout that keeps the descriptor elsewhere.
    """
    root = pathlib.Path(root).resolve()
    named = os.environ.get("CAMPAIGN_DESCRIPTOR")
    if named:
        named = pathlib.Path(named)
        return named if named.is_absolute() else root / named
    return root / DEFAULT_RELPATH


class DescriptorError(SystemExit):
    """A missing or invalid descriptor; a campaign cannot run without one."""


def profiles_dir() -> pathlib.Path:
    """Where the toolkit's shared hardware profile library lives.

    A profile is a fact about a machine, not about a campaign, so the library is
    shared here and a campaign's `benchmarks/profiles.yaml` *names* the profiles
    it measures.
    """
    return pathlib.Path(__file__).resolve().parent / "profiles"


def shared_profile(name: str) -> dict:
    """One profile from the toolkit's library, by name."""
    path = profiles_dir() / f"{name}.yaml"
    if not path.exists():
        raise DescriptorError(f"ERROR: no shared profile {name!r} in {profiles_dir()}")
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise DescriptorError(f"ERROR: {path} does not hold a mapping")
    return data


def _profile_schema_properties() -> set[str]:
    """Field names declared in `profile.schema.json`."""
    schema_path = schemas_dir() / "profile.schema.json"
    try:
        schema = json.loads(schema_path.read_text())
    except OSError:
        raise DescriptorError(f"ERROR: toolkit schema {schema_path} is missing")
    return set((schema.get("properties") or {}).keys())


def schemas_dir() -> pathlib.Path:
    """Where the toolkit's JSON Schemas live.

    An editable install keeps the source tree, so the repository's top-level
    `schemas/` is found next to the package. `CAMPAIGN_TOOLKIT_SCHEMAS` overrides
    it for a layout where that is not true.
    """
    env = os.environ.get("CAMPAIGN_TOOLKIT_SCHEMAS")
    if env:
        return pathlib.Path(env).resolve()
    package = pathlib.Path(__file__).resolve().parent
    for candidate in (package / "schemas", package.parent / "schemas"):
        if candidate.is_dir():
            return candidate
    return package / "schemas"


class Descriptor:
    def __init__(self, root: pathlib.Path, data: dict, path: pathlib.Path):
        self.root = pathlib.Path(root).resolve()
        self.data = data
        self.path = pathlib.Path(path)

    # ---- generic access -------------------------------------------------
    def __getitem__(self, key):
        return self.data[key]

    def get(self, key, default=None):
        return self.data.get(key, default)

    def resolve(self, relative: str) -> pathlib.Path:
        return (self.root / relative).resolve()

    # ---- identity -------------------------------------------------------
    @property
    def identities(self) -> list:
        return list(self.data.get("identities", ["library"]))

    @property
    def has_upstream(self) -> bool:
        return "upstream" in self.identities

    @property
    def measured(self) -> dict:
        return self.data["measured"]

    @property
    def upstream(self) -> dict:
        return self.data.get("upstream") or {}

    def identity(self, name: str) -> dict:
        return self.measured if name == "library" else self.upstream

    def pin_file(self, identity: str = "library") -> pathlib.Path:
        return self.resolve(self.identity(identity)["pin_file"])

    def checkout_dir(self, identity: str = "library") -> pathlib.Path:
        return self.resolve(self.identity(identity)["extern_dir"])

    # ---- declarations ---------------------------------------------------
    @property
    def profiles_file(self) -> pathlib.Path:
        return self.resolve(self.data["profiles_file"])

    def profiles(self) -> list:
        """The hardware profiles this campaign measures.

        An entry of `profiles.yaml` is either a mapping -- a machine only this
        campaign uses -- or a name, resolved against the toolkit's shared library.

        An optional top-level `overrides` mapping (`<profile-name>: {<field>: <value>}`)
        supplies repository-side fields for a declared profile. Merge rule: the
        repository's value wins per top-level field; fields not overridden come from
        the shipped (or inline) profile. Every profile named in `overrides` must be
        listed in `profiles`, and every override key must be a declared profile field
        (never `name`).
        """
        declared = yaml.safe_load(self.profiles_file.read_text())
        resolved = [shared_profile(entry) if isinstance(entry, str) else entry
                    for entry in declared["profiles"]]
        raw_overrides = declared.get("overrides")
        if raw_overrides is None:
            return resolved
        if not isinstance(raw_overrides, dict):
            raise DescriptorError(f"ERROR: {self.profiles_file}: 'overrides' must be a mapping")
        if not raw_overrides:
            return resolved
        declared_names = {p["name"] for p in resolved if isinstance(p, dict) and isinstance(p.get("name"), str)}
        for name, fields in raw_overrides.items():
            if not isinstance(name, str) or name not in declared_names:
                raise DescriptorError(
                    f"ERROR: {self.profiles_file}: overrides names unknown profile {name!r}"
                )
            if not isinstance(fields, dict):
                raise DescriptorError(
                    f"ERROR: {self.profiles_file}: overrides[{name!r}] must be a mapping"
                )
        schema_props = _profile_schema_properties()
        merged = []
        for profile in resolved:
            name = profile.get("name") if isinstance(profile, dict) else None
            if name not in raw_overrides:
                merged.append(profile)
                continue
            fields = raw_overrides[name]
            if "name" in fields:
                raise DescriptorError(
                    f"ERROR: {self.profiles_file}: overrides[{name!r}] cannot override 'name'"
                )
            allowed = (schema_props | set(profile.keys())) - {"name"}
            unknown = sorted((k for k in fields if k not in allowed), key=str)
            if unknown:
                raise DescriptorError(
                    f"ERROR: {self.profiles_file}: overrides[{name!r}] has unknown key(s): "
                    f"{', '.join(repr(k) for k in unknown)}"
                )
            merged.append({**profile, **fields})
        return merged

    def profile_names(self) -> list:
        return [p["name"] for p in self.profiles()]

    def unpinned_profiles(self) -> set:
        """Profiles declaring `pinned: false`: their cells are never compared with a pinned one's."""
        return {p["name"] for p in self.profiles() if p.get("pinned") is False}

    @property
    def suites_dir(self) -> pathlib.Path:
        return self.resolve(self.data["suites_dir"])

    def suite_path(self, suite_id: str) -> pathlib.Path:
        """The declaration of a suite, named by its current id or by a historical one."""
        return self.suites_dir / f"{self.canonical_suite(suite_id)}.yaml"

    # ---- historical names -----------------------------------------------
    @property
    def aliases(self) -> dict:
        """`{"suites", "engines", "suite_sha256", "report"}`: what a campaign renamed, old -> new.

        A recording is never rewritten, so a run recorded before a rename keeps the names it was
        recorded under -- its directory, its manifest, its CSV rows and its report. The readers
        that look a name up (a suite's declaration, an engine's provider) accept either name, and
        the readers that aggregate runs (the index, the charts, the trend, the comparisons) speak
        the current one, so an old run and a new run of the same suite land in the same cell.
        """
        declared = self.data.get("aliases") or {}
        return {"suites": dict(declared.get("suites") or {}),
                "engines": dict(declared.get("engines") or {}),
                "suite_sha256": dict(declared.get("suite_sha256") or {}),
                "report": dict(declared.get("report") or {})}

    def canonical_suite_sha(self, sha: "str | None") -> "str | None":
        """The declaration hash a recorded `suite_sha256` stands for after a rename.

        A rename rewrites the suite file, so every run recorded under it would read as measured
        under another declaration and lose its declaration-derived checks. `aliases.suite_sha256`
        maps a recorded hash to the hash of the file the rename produced, when the campaign states
        that only names changed. The entry holds only while that file is byte for byte the same:
        a later edit has a new hash, and the run reads as drifted again, as any edit makes it.
        """
        return self.aliases["suite_sha256"].get(sha, sha)

    def canonical_suite(self, suite_id: str) -> str:
        """The current id of a suite named by a historical id, or the id itself."""
        return self.aliases["suites"].get(suite_id, suite_id)

    def canonical_engine(self, engine: str) -> str:
        """The current name of an engine (or the provider named after it), or the name itself."""
        return self.aliases["engines"].get(engine, engine)

    def suite_names(self, suite_id: str) -> list:
        """Every directory name a suite's runs can live under: its id, then its historical ids."""
        return [suite_id] + sorted(old for old, new in self.aliases["suites"].items() if new == suite_id)

    @property
    def data_dir(self) -> pathlib.Path:
        return self.resolve(self.data["data_dir"])

    @property
    def result_dir(self) -> pathlib.Path:
        return self.resolve(self.data["result_dir"])

    @property
    def index_path(self) -> pathlib.Path:
        return self.result_dir / "INDEX.md"

    @property
    def default_invalidated_by(self) -> list:
        return list(self.data.get("default_invalidated_by", []))

    @property
    def page_name(self) -> str:
        return self.data["page_name"]

    @property
    def case_axes(self) -> tuple:
        """CSV columns that identify a cell beyond family/shape/batch/row/threads."""
        return tuple(self.data.get("case_axes", []))

    @property
    def case_label(self) -> str:
        return self.data.get("case_label") or DEFAULT_CASE_LABEL

    def verify_note(self) -> str:
        """The report paragraph about the harness's verify pass, wrapped as the page prints it."""
        return self.data["report"].get("verify_note") or DEFAULT_VERIFY_NOTE

    # ---- measurement ----------------------------------------------------
    @property
    def engines(self) -> dict:
        return dict(self.data["engines"])

    @property
    def vendor_providers(self) -> tuple:
        return tuple(self.data.get("vendor_providers", []))

    @property
    def external_providers(self) -> tuple:
        """Providers that are neither the measured library nor a vendor: a separately built baseline.

        A campaign that records one declares the names here, so the recorder can tell an engine row
        measured from the checkout apart from an external baseline whose revision is collected
        elsewhere, and can refuse to publish the latter without one.
        """
        return tuple(self.data.get("external_providers", []))

    @property
    def external_collectors(self) -> dict:
        """External-provider arms executed by a separate command/interpreter rather than the measured binary."""
        return dict(self.data.get("external_collectors") or {})

    def collector_config(self, name: "str | None") -> "dict | None":
        """Configuration mapping for external collector `name`, or None if not declared."""
        if not name:
            return None
        cfg = self.external_collectors.get(name)
        return dict(cfg) if isinstance(cfg, dict) else None

    @property
    def measured_providers(self) -> tuple:
        seen = []
        for provider in self.engines.values():
            if (provider not in self.vendor_providers and provider not in self.external_providers
                    and provider not in seen):
                seen.append(provider)
        return tuple(seen)

    @property
    def provider_packages(self) -> tuple:
        return tuple(self.measured.get("provider_packages", []))

    @property
    def vendor_env(self) -> tuple:
        return tuple(self.data.get("vendor_env", []))

    @property
    def loader_paths(self) -> list:
        """Directories prepended to the measured process's `LD_LIBRARY_PATH`.

        A harness that loads a library built outside the measured checkout needs that library's
        directory on the loader path. The campaign names the directories here, so the toolkit
        holds no vendor's installation layout; an empty declaration leaves the measured process's
        environment exactly as the recorder found it.
        """
        return list(self.data.get("loader_paths", []))

    @property
    def recorded_env(self) -> list:
        """`measured.recorded_env`: harness variables the manifest records (`harness_env`)."""
        return list(self.measured.get("recorded_env", []))

    @property
    def timing_baseline(self) -> dict:
        """`timing.baseline`: the frozen priming/repetitions a comparable run meets ({} if none)."""
        return dict((self.data.get("timing") or {}).get("baseline") or {})

    @property
    def csv_columns(self) -> list:
        return list(self.data.get("csv_columns", []))

    @property
    def row_sample_columns(self) -> dict:
        """`row_samples.columns`: statistic -> this campaign's CSV column name ({} if none).

        The recorder reads the per-cell frequency/temperature statistics from sysfs; the
        campaign names the columns they land in, so the package holds no campaign's naming.
        """
        return dict((self.data.get("row_samples") or {}).get("columns") or {})

    # ---- report / presentation -----------------------------------------
    @property
    def report(self) -> dict:
        return self.data.get("report", {})

    def report_field(self, name: str) -> str:
        return self.report[name]


def load_descriptor(root, descriptor_file=None) -> Descriptor:
    root = pathlib.Path(root).resolve()
    if descriptor_file is not None:
        named = pathlib.Path(descriptor_file)
        path = named if named.is_absolute() else root / named
        path = path.resolve()
    else:
        path = descriptor_path(root)
    if not path.exists():
        raise DescriptorError(f"ERROR: {path} not found; a campaign needs its descriptor")
    try:
        data = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise DescriptorError(f"ERROR: {path} is not valid YAML: {exc}")
    if not isinstance(data, dict):
        raise DescriptorError(f"ERROR: {path} does not hold a mapping")
    schema_path = schemas_dir() / "campaign.schema.json"
    try:
        schema = yaml.safe_load(schema_path.read_text())
    except OSError:
        raise DescriptorError(f"ERROR: toolkit schema {schema_path} is missing")
    try:
        jsonschema_lite.validate(data, schema)
    except jsonschema_lite.ValidationError as exc:
        raise DescriptorError(f"ERROR: {path}: {exc.json_path}: {exc.message}")
    return Descriptor(root, data, path)


def set_root(root, descriptor_file=None) -> Descriptor:
    global _current
    _current = load_descriptor(root, descriptor_file=descriptor_file)
    return _current


def current() -> Descriptor:
    if _current is None:
        env = os.environ.get("CAMPAIGN_ROOT")
        set_root(env or pathlib.Path.cwd())
    return _current


def root() -> pathlib.Path:
    return current().root


def canonical_engine(engine: str) -> str:
    """`Descriptor.canonical_engine` of the current campaign, or the name itself outside one.

    The chart readers are also used on bare run directories with no campaign around them; there
    is nothing to rename there, so a missing descriptor leaves the name as recorded.
    """
    try:
        return current().canonical_engine(engine)
    except DescriptorError:
        return engine


def canonical_suite(suite_id: str) -> str:
    """`Descriptor.canonical_suite` of the current campaign, or the id itself outside one."""
    try:
        return current().canonical_suite(suite_id)
    except DescriptorError:
        return suite_id


def run_module(module: str, args, root=None, capture=False):
    """Run another toolkit entry point against the same campaign root.

    The seven entry points call one another (record -> validate -> report ->
    publish -> index). Going back through `python -m` rather than importing keeps
    each one's argument parsing and exit status the single place that decides what
    it did, and carries the campaign root across the process boundary in the
    environment.
    """
    root = pathlib.Path(root or current().root)
    env = dict(os.environ, CAMPAIGN_ROOT=str(root))
    # Run from the toolkit's source root so `python -m campaign_toolkit.<name>`
    # resolves whether or not the package has been installed.
    toolkit_root = pathlib.Path(__file__).resolve().parent.parent
    return subprocess.run([sys.executable, "-m", f"campaign_toolkit.{module}", *args],
                          env=env, cwd=str(toolkit_root), text=True, capture_output=capture)
