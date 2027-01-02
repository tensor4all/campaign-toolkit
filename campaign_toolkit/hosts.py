"""The bench host table: one place naming the machines that run campaigns.

The table lives in ``campaign_toolkit/hosts.yaml``. Each entry has a short name,
an SSH route (a local SSH config alias, optionally overridden by an environment
variable), the expected hostname, the hardware profile name, the work root and
free-form notes. ``evo2`` is the first entry and the default. Adding a host is
one entry in that file; no command hard-codes a host name, route or work root.

A hardware profile describes the machine type and keeps its name across hosts
of that type. What tells two machines apart is the hostname recorded in each
row, not the profile name.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import platform
import sys

import yaml

DEFAULT_WORK_ROOT = "$HOME/work"
TABLE_PATH = pathlib.Path(__file__).resolve().with_name("hosts.yaml")


class HostError(RuntimeError):
    """A host table lookup, route or hostname check failed."""


@dataclasses.dataclass(frozen=True)
class Host:
    name: str
    ssh_route: str
    hostname: str
    hardware_profile: str
    work_root: str
    notes: str = ""
    ssh_route_env: str | None = None


def _load_table(path: pathlib.Path | None = None) -> tuple[dict[str, Host], str]:
    path = pathlib.Path(path or TABLE_PATH)
    try:
        data = yaml.safe_load(path.read_text())
    except OSError as exc:
        raise HostError(f"cannot read bench host table {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise HostError(f"invalid YAML in bench host table {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("hosts"), dict):
        raise HostError(f"bench host table {path} must hold a mapping under 'hosts'")
    hosts: dict[str, Host] = {}
    for name, raw in data["hosts"].items():
        if not isinstance(name, str) or not name.strip():
            raise HostError(f"bench host table {path}: host name must be a non-empty string")
        if not isinstance(raw, dict):
            raise HostError(f"bench host table {path}: host {name!r} must be a mapping")
        missing = [key for key in ("ssh_route", "hostname", "hardware_profile", "work_root")
                   if not isinstance(raw.get(key), str) or not raw[key].strip()]
        if missing:
            raise HostError(
                f"bench host table {path}: host {name!r} is missing {', '.join(missing)}")
        notes = raw.get("notes") or ""
        if not isinstance(notes, str):
            raise HostError(f"bench host table {path}: host {name!r} notes must be a string")
        env = raw.get("ssh_route_env")
        if env is not None and (not isinstance(env, str) or not env.strip()):
            raise HostError(
                f"bench host table {path}: host {name!r} ssh_route_env must be an environment variable name")
        hosts[name] = Host(
            name=name,
            ssh_route=raw["ssh_route"].strip(),
            ssh_route_env=env.strip() if env else None,
            hostname=raw["hostname"].strip(),
            hardware_profile=raw["hardware_profile"].strip(),
            work_root=raw["work_root"].strip(),
            notes=notes.strip(),
        )
    if not hosts:
        raise HostError(f"bench host table {path} names no hosts")
    default = data.get("default")
    if default is None:
        default = next(iter(hosts))
    if default not in hosts:
        raise HostError(f"bench host table {path}: default host {default!r} is not in the table")
    return hosts, default


HOSTS, DEFAULT_HOST = _load_table()


def names() -> list[str]:
    return list(HOSTS)


def default_host() -> Host:
    return HOSTS[DEFAULT_HOST]


def resolve_host(name: str | None = None) -> Host:
    """A host by short name, or the default host when ``name`` is omitted."""
    if name is None:
        return default_host()
    key = str(name).strip()
    if key in HOSTS:
        return HOSTS[key]
    raise HostError(
        f"unknown bench host {name!r}; known hosts: {', '.join(names())} "
        f"(add an entry to campaign_toolkit/hosts.yaml)")


def find_host(value: str | None) -> Host | None:
    """The host whose short name or resolved SSH route is ``value``, or None."""
    if value is None:
        return None
    key = str(value).strip()
    if key in HOSTS:
        return HOSTS[key]
    for host in HOSTS.values():
        if key in (host.ssh_route, ssh_route(host)):
            return host
    return None


def ssh_route(host: Host | str | None, env: dict[str, str] | None = None) -> str:
    """The SSH route for a host: the environment override when set, else the table alias."""
    if isinstance(host, str):
        host = resolve_host(host)
    if host is None:
        host = default_host()
    values = os.environ if env is None else env
    if host.ssh_route_env:
        override = str(values.get(host.ssh_route_env) or "").strip()
        if override:
            return override
    return host.ssh_route


def work_root(host: Host | str | None) -> str:
    if isinstance(host, str):
        host = resolve_host(host)
    return (host or default_host()).work_root.rstrip("/")


def work_dir(host: Host | str | None, campaign: str) -> str:
    """The campaign work directory on a host (``<work_root>/<campaign>``)."""
    return f"{work_root(host)}/{campaign}"


def display_work_root(host: Host | str | None) -> str:
    root = work_root(host)
    if root == "$HOME":
        return "~"
    if root.startswith("$HOME/"):
        return "~/" + root[len("$HOME/"):]
    return root


def display_work_dir(host: Host | str | None, campaign: str) -> str:
    return f"{display_work_root(host)}/{campaign}"


def check_hostname(host: Host | str | None, observed: str | None) -> None:
    """Refuse a host whose observed hostname is not the one the table expects."""
    if isinstance(host, str) or host is None:
        host = resolve_host(host)
    if not observed:
        raise HostError(f"cannot determine the hostname of {host.name!r} (expected {host.hostname!r})")
    if str(observed).strip() != host.hostname:
        raise HostError(
            f"hostname mismatch on {host.name!r}: expected {host.hostname!r}, observed {observed!r}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m campaign_toolkit.hosts",
        description="Show the bench host table or one field of a host.")
    ap.add_argument("field", nargs="?", default="all",
                    help="name, ssh_route, hostname, hardware_profile, work_root, notes or all")
    ap.add_argument("--host", default=None, help="bench host short name (default: the table default)")
    ap.add_argument("--list", action="store_true", help="print the host short names, one per line")
    ap.add_argument("--json", action="store_true", help="print the selected entry as JSON")
    ap.add_argument("--check-hostname", metavar="OBSERVED", default=None,
                    help="check OBSERVED against the expected hostname (default: this machine)")
    args = ap.parse_args(argv)
    try:
        if args.list:
            print("\n".join(names()))
            return 0
        host = resolve_host(args.host)
        if args.check_hostname is not None:
            check_hostname(host, args.check_hostname or platform.node())
            print(f"{host.name}: hostname {host.hostname}")
            return 0
        if args.field == "all":
            if args.json:
                data = dataclasses.asdict(host)
                data["ssh_route"] = ssh_route(host)
                print(json.dumps(data, indent=2, sort_keys=True))
            else:
                print(f"name: {host.name}")
                print(f"ssh_route: {ssh_route(host)}")
                print(f"hostname: {host.hostname}")
                print(f"hardware_profile: {host.hardware_profile}")
                print(f"work_root: {host.work_root}")
                if host.notes:
                    print(f"notes: {host.notes}")
            return 0
        if args.field == "name":
            value = host.name
        elif args.field == "ssh_route":
            value = ssh_route(host)
        elif args.field in ("hostname", "hardware_profile", "work_root", "notes"):
            value = getattr(host, args.field)
        else:
            raise HostError(f"unknown host field {args.field!r}")
        print(json.dumps(value) if args.json else value)
        return 0
    except HostError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
