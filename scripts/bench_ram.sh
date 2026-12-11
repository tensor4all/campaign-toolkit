#!/usr/bin/env bash
# Slurm job-side /bench-ram staging and user-service quiet/restore harness (evo2 16T).
#
# Usage:
#   scripts/bench_ram.sh [OPTIONS] -- COMMAND [ARGS...]
#
# Options:
#   --job-id ID           Job ID for /bench-ram/<job-id> (default: $SLURM_JOB_ID)
#   --ram-root DIR        tmpfs root (default: ${CAMPAIGN_BENCH_RAM_ROOT:-/bench-ram})
#   --max-bytes BYTES     Max staged bytes (default: 8589934592 = 8 GiB)
#   --dest DIR            Copy $BENCH_RAM_OUT here after the cell completes
#   --quiet-json PATH     Write quiet.json here (default: <dest>/quiet.json if --dest)
#   --quiet-services      Stop/restore user units kache.service & docker.service
#   --threads LIST        Thread list (e.g. 1,4,8,16); implies --quiet-services if 16 present
#   --unit UNIT           Override user unit list (repeatable; containerd/tailscaled forbidden)
#   --systemctl PATH      Override systemctl binary (offline tests)
#   --python PATH         Override python3 interpreter (offline tests)
#
# Invariants:
#   - Never modifies owner or mode of /bench-ram, and never writes outside /bench-ram/<job-id>.
#   - Fails closed if /bench-ram is missing/unwritable or exceeds 8 GiB (never falls back to disk).
#   - Only ever calls `systemctl --user`; never touches system containerd or tailscaled.
#   - Restores stopped user units and removes /bench-ram/<job-id> via trap on EXIT/INT/TERM.
set -euo pipefail

TOOLKIT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON_BIN=${BENCH_RAM_PYTHON:-python3}
SYSTEMCTL_BIN=${BENCH_RAM_SYSTEMCTL:-systemctl}
JOB_ID=${CAMPAIGN_BENCH_RAM_JOB_ID:-${SLURM_JOB_ID:-}}
RAM_ROOT=${CAMPAIGN_BENCH_RAM_ROOT:-/bench-ram}
MAX_BYTES=${CAMPAIGN_BENCH_RAM_MAX_BYTES:-8589934592}
DEST_DIR=""
QUIET_JSON=""
QUIET_SERVICES=0
THREADS_SPEC=""
declare -a UNITS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --job-id) JOB_ID=${2:?--job-id requires a value}; shift 2 ;;
        --ram-root) RAM_ROOT=${2:?--ram-root requires a value}; shift 2 ;;
        --max-bytes) MAX_BYTES=${2:?--max-bytes requires a value}; shift 2 ;;
        --dest) DEST_DIR=${2:?--dest requires a value}; shift 2 ;;
        --quiet-json) QUIET_JSON=${2:?--quiet-json requires a value}; shift 2 ;;
        --quiet-services) QUIET_SERVICES=1; shift ;;
        --threads) THREADS_SPEC=${2:?--threads requires a value}; shift 2 ;;
        --unit) UNITS+=("${2:?--unit requires a value}"); shift 2 ;;
        --systemctl) SYSTEMCTL_BIN=${2:?--systemctl requires a value}; shift 2 ;;
        --python) PYTHON_BIN=${2:?--python requires a value}; shift 2 ;;
        --) shift; break ;;
        -h|--help)
            sed -n '2,23p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "ERROR: bench_ram.sh: unknown option '$1'" >&2
            exit 2
            ;;
    esac
done

if [[ $# -eq 0 ]]; then
    echo "ERROR: bench_ram.sh: COMMAND is required after --" >&2
    exit 2
fi

export PYTHONPATH="${TOOLKIT_ROOT}${PYTHONPATH:+:$PYTHONPATH}"

if [[ -z "$JOB_ID" ]]; then
    echo "ERROR: bench_ram.sh: SLURM_JOB_ID is unset and --job-id was not provided" >&2
    exit 2
fi
if [[ "$JOB_ID" == "." || "$JOB_ID" == ".." || ! "$JOB_ID" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "ERROR: bench_ram.sh: invalid job id '$JOB_ID'" >&2
    exit 2
fi

if [[ ${#UNITS[@]} -eq 0 ]]; then
    UNITS=(kache.service docker.service)
fi

# Validate unit names (forbids system containerd / tailscaled in one place).
"$PYTHON_BIN" -c 'import sys; from campaign_toolkit.quiet_cell import validate_units; validate_units(sys.argv[1:])' "${UNITS[@]}"

if [[ "$QUIET_SERVICES" -eq 0 && -n "$THREADS_SPEC" ]]; then
    if "$PYTHON_BIN" -c 'import sys; from campaign_toolkit.quiet_cell import includes_16t; sys.exit(0 if includes_16t(sys.argv[1]) else 1)' "$THREADS_SPEC"; then
        QUIET_SERVICES=1
    fi
fi

# Single fail-closed gate for /bench-ram existence, writability, and 8 GiB budget.
"$PYTHON_BIN" -m campaign_toolkit.quiet_cell check-budget \
    --ram-root "$RAM_ROOT" \
    --max-bytes "$MAX_BYTES"

STAGE_ROOT="$RAM_ROOT/$JOB_ID"
STAGE_OUT="$STAGE_ROOT/out"
STAGE_TMP="$STAGE_ROOT/tmp"
STAGE_CREATED=0
SERVICES_STOP_ATTEMPTED=0
SERVICES_STOPPED=0
SERVICES_RESTORED=0
CHILD_PID=""

declare -a STOP_STATUSES=()
declare -a STOP_ERRORS=()
declare -a RESTORE_STATUSES=()
declare -a RESTORE_ERRORS=()

_ensure_user_systemd_env() {
    if [[ -z "${XDG_RUNTIME_DIR:-}" ]]; then
        local uid runtime_dir
        uid=$(id -u)
        runtime_dir="/run/user/$uid"
        if [[ -d "$runtime_dir" ]]; then
            export XDG_RUNTIME_DIR="$runtime_dir"
            if [[ -z "${DBUS_SESSION_BUS_ADDRESS:-}" && -e "$runtime_dir/bus" ]]; then
                export DBUS_SESSION_BUS_ADDRESS="unix:path=$runtime_dir/bus"
            fi
        fi
    fi
}

_run_systemctl_user() {
    local action=$1 unit=$2
    local out rc=0
    _ensure_user_systemd_env
    if out=$("$SYSTEMCTL_BIN" --user "$action" "$unit" 2>&1); then
        rc=0
    else
        rc=$?
    fi
    SYSTEMCTL_LAST_RC=$rc
    SYSTEMCTL_LAST_OUT=$out
}

_stop_user_services() {
    local i unit
    SERVICES_STOP_ATTEMPTED=1
    STOP_STATUSES=()
    STOP_ERRORS=()
    RESTORE_STATUSES=()
    RESTORE_ERRORS=()
    for (( i = 0; i < ${#UNITS[@]}; i++ )); do
        unit=${UNITS[$i]}
        _run_systemctl_user stop "$unit"
        if [[ "$SYSTEMCTL_LAST_RC" -eq 0 ]]; then
            STOP_STATUSES+=("stopped")
            STOP_ERRORS+=("")
        else
            local err=${SYSTEMCTL_LAST_OUT:-"exit $SYSTEMCTL_LAST_RC"}
            STOP_STATUSES+=("failed")
            STOP_ERRORS+=("$err")
            echo "WARNING: bench_ram.sh: systemctl --user stop $unit failed: $err" >&2
        fi
        RESTORE_STATUSES+=("not_attempted")
        RESTORE_ERRORS+=("")
    done
    SERVICES_STOPPED=1
}

_restore_user_services() {
    if [[ "$QUIET_SERVICES" -eq 0 || "$SERVICES_STOP_ATTEMPTED" -eq 0 || "$SERVICES_RESTORED" -eq 1 ]]; then
        return 0
    fi
    SERVICES_RESTORED=1
    local i unit
    for (( i = 0; i < ${#UNITS[@]}; i++ )); do
        unit=${UNITS[$i]}
        _run_systemctl_user start "$unit"
        if [[ "$SYSTEMCTL_LAST_RC" -eq 0 ]]; then
            RESTORE_STATUSES[$i]="restored"
            RESTORE_ERRORS[$i]=""
        else
            local err=${SYSTEMCTL_LAST_OUT:-"exit $SYSTEMCTL_LAST_RC"}
            RESTORE_STATUSES[$i]="failed"
            RESTORE_ERRORS[$i]="$err"
            echo "WARNING: bench_ram.sh: systemctl --user start $unit failed: $err" >&2
        fi
    done
}

_build_services_json() {
    if [[ "$QUIET_SERVICES" -eq 0 ]]; then
        printf '[]\n'
        return 0
    fi
    "$PYTHON_BIN" - "${#UNITS[@]}" \
        "${UNITS[@]}" \
        "${STOP_STATUSES[@]}" \
        "${STOP_ERRORS[@]}" \
        "${RESTORE_STATUSES[@]}" \
        "${RESTORE_ERRORS[@]}" <<'PY'
import json, sys
n = int(sys.argv[1])
args = sys.argv[2:]
units = args[0:n]
s_stat = args[n:2*n]
s_err = args[2*n:3*n]
r_stat = args[3*n:4*n]
r_err = args[4*n:5*n]
records = []
for i in range(n):
    records.append({
        "unit": units[i],
        "scope": "user",
        "stop_status": s_stat[i],
        "stop_error": s_err[i] or None,
        "restore_status": r_stat[i],
        "restore_error": r_err[i] or None,
    })
print(json.dumps(records))
PY
}

_cleanup_stage() {
    if [[ "$STAGE_CREATED" -eq 1 && -e "$STAGE_ROOT" ]]; then
        "$PYTHON_BIN" -m campaign_toolkit.quiet_cell cleanup \
            --ram-root "$RAM_ROOT" \
            --stage-dir "$STAGE_ROOT" || true
    fi
}

_on_exit() {
    _restore_user_services
    _cleanup_stage
}

_on_signal() {
    local sig=$1 code=$2
    # Ignore duplicate signals while forwarding and running restore/cleanup teardown.
    trap '' INT TERM
    if [[ -n "$CHILD_PID" ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
        kill "-$sig" "$CHILD_PID" 2>/dev/null || true
        wait "$CHILD_PID" 2>/dev/null || true
    fi
    _restore_user_services
    _cleanup_stage
    exit "$code"
}

trap '_on_exit' EXIT
trap '_on_signal INT 130' INT
trap '_on_signal TERM 143' TERM

mkdir -p "$STAGE_ROOT"
STAGE_CREATED=1
mkdir -p "$STAGE_OUT" "$STAGE_TMP"

if [[ "$QUIET_SERVICES" -eq 1 ]]; then
    _stop_user_services
    _build_services_json > "$STAGE_ROOT/.outer-services.json"
fi

RUN_DIRS_FILE="$STAGE_ROOT/.run-dirs.txt"
: > "$RUN_DIRS_FILE"

export BENCH_RAM_DIR="$STAGE_ROOT"
export BENCH_RAM_OUT="$STAGE_OUT"
export TMPDIR="$STAGE_TMP"
export PINNED_EVIDENCE_DIR="$STAGE_ROOT/failed-evidence"
export CAMPAIGN_BENCH_RAM=1
export CAMPAIGN_BENCH_RAM_ROOT="$RAM_ROOT"
export CAMPAIGN_BENCH_RAM_JOB_ID="$JOB_ID"
export CAMPAIGN_BENCH_RAM_MAX_BYTES="$MAX_BYTES"
export CAMPAIGN_QUIET_RUN_DIRS_FILE="$RUN_DIRS_FILE"
if [[ "$QUIET_SERVICES" -eq 1 ]]; then
    export CAMPAIGN_QUIET_SERVICES_OUTER=1
    export CAMPAIGN_QUIET_OUTER_STATE="$STAGE_ROOT/.outer-services.json"
fi

cmd_rc=0
"$@" &
CHILD_PID=$!
wait "$CHILD_PID" || cmd_rc=$?
CHILD_PID=""

# Restore user services immediately after measurement so quiet.json records the real restore result.
_restore_user_services

budget_rc=0
budget_json=""
budget_json=$("$PYTHON_BIN" -m campaign_toolkit.quiet_cell check-budget \
    --ram-root "$RAM_ROOT" \
    --stage-dir "$STAGE_ROOT" \
    --max-bytes "$MAX_BYTES" \
    --json) || budget_rc=$?

if [[ "$budget_rc" -ne 0 ]]; then
    exit "$budget_rc"
fi

peak_bytes=$("$PYTHON_BIN" -c 'import json, sys; print(json.loads(sys.argv[1])["stage_bytes"])' "$budget_json")
services_json=$(_build_services_json)

if [[ -n "$DEST_DIR" ]]; then
    "$PYTHON_BIN" -m campaign_toolkit.quiet_cell copy-back \
        --ram-root "$RAM_ROOT" \
        --stage-dir "$STAGE_OUT" \
        --dest "$DEST_DIR" \
        --max-bytes "$MAX_BYTES" >/dev/null
fi

manifest_target="$QUIET_JSON"
if [[ -z "$manifest_target" && -n "$DEST_DIR" ]]; then
    manifest_target="$DEST_DIR/quiet.json"
fi

if [[ -n "$manifest_target" ]]; then
    wm_args=(
        --out "$manifest_target"
        --job-id "$JOB_ID"
        --ram-root "$RAM_ROOT"
        --stage-dir "$STAGE_ROOT"
        --max-bytes "$MAX_BYTES"
        --peak-bytes "$peak_bytes"
        --cleaned
        --services-json "$services_json"
        --print-line
    )
    [[ -n "$DEST_DIR" ]] && wm_args+=(--copied-to "$DEST_DIR")
    [[ "$QUIET_SERVICES" -eq 1 ]] && wm_args+=(--services-requested)
    "$PYTHON_BIN" -m campaign_toolkit.quiet_cell write-manifest "${wm_args[@]}" >&2
fi

# If an inner record_run.py registered run directories, update their quiet.json/run.yaml/report.md with final restore state.
if [[ "$QUIET_SERVICES" -eq 1 && -s "$RUN_DIRS_FILE" ]]; then
    while IFS=$'\t' read -r croot rdir; do
        if [[ -z "${rdir:-}" ]]; then
            rdir="$croot"
            croot=""
        fi
        [[ -n "$rdir" && -d "$rdir" ]] || continue
        "$PYTHON_BIN" - "$rdir" "$services_json" "$croot" <<'PY'
import json, os, pathlib, subprocess, sys
import yaml
run_dir = pathlib.Path(sys.argv[1])
services = json.loads(sys.argv[2])
croot = sys.argv[3]
qpath = run_dir / "quiet.json"
if qpath.is_file():
    rec = json.loads(qpath.read_text())
    rec["services"] = services
    rec["services_requested"] = True
    rec.setdefault("ram_stage", {})["cleaned"] = True
    qpath.write_text(json.dumps(rec, indent=2) + "\n")
mpath = run_dir / "run.yaml"
if mpath.is_file():
    manifest = yaml.safe_load(mpath.read_text())
    if isinstance(manifest, dict) and isinstance(manifest.get("quiet_cell"), dict):
        manifest["quiet_cell"]["services"] = services
        manifest["quiet_cell"]["services_requested"] = True
        manifest["quiet_cell"].setdefault("ram_stage", {})["cleaned"] = True
        mpath.write_text(yaml.safe_dump(manifest, sort_keys=False))
        if croot and (run_dir / "report.md").is_file():
            subprocess.run(
                [sys.executable, "-m", "campaign_toolkit.report_run", "--run-dir", str(run_dir)],
                env=dict(os.environ, CAMPAIGN_ROOT=croot),
                check=False,
            )
PY
    done < "$RUN_DIRS_FILE"
fi

exit "$cmd_rc"
