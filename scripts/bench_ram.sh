#!/usr/bin/env bash
# Slurm job-side RAM staging and user-service quiet/restore harness.
#
# Usage:
#   scripts/bench_ram.sh [OPTIONS] -- COMMAND [ARGS...]
#
# Options:
#   --profile SPEC        Hardware profile name or YAML path declaring quiet_cell.ram_root
#   --job-id ID           Job ID for <ram-root>/<job-id> (default: $SLURM_JOB_ID)
#   --ram-root DIR        tmpfs root (overrides profile and $CAMPAIGN_BENCH_RAM_ROOT)
#   --max-bytes BYTES     Max staged bytes (overrides profile/env; default 8 GiB)
#   --dest DIR            Copy $BENCH_RAM_OUT here ONLY on accepted exit (0 + budget + restore ok)
#   --quiet-json PATH     Write quiet.json here (default: <dest>/quiet.json when accepted)
#   --quiet-services      Stop/restore configured user units (default: kache.service, docker.service)
#   --threads LIST        Thread list (e.g. 1,4,8,16); implies --quiet-services if 16 present
#   --unit UNIT           Override user unit list (repeatable; containerd/tailscaled forbidden)
#   --systemctl PATH      Override systemctl binary (offline tests)
#   --kache PATH          Override kache CLI binary (offline tests; clears unmanaged kache lock)
#   --python PATH         Override python3 interpreter (offline tests)
#
# Invariants:
#   - No host RAM path is hard-coded here; <ram-root> must come from --ram-root,
#     CAMPAIGN_BENCH_RAM_ROOT, or --profile (failing closed if unconfigured).
#   - Never modifies owner or mode of <ram-root>, and never writes outside <ram-root>/<job-id>.
#   - Fails closed if <ram-root> is missing/unwritable or exceeds the byte cap (never falls back to disk).
#   - Only ever calls `systemctl --user`; never touches system containerd or tailscaled.
#   - Restores stopped user units, verifies `systemctl --user is-active <unit>`, and removes
#     <ram-root>/<job-id> on catchable exits (normal, failed, exit 74, INT/TERM).
#     Slurm must leave time for teardown; SIGKILL cannot run traps.
#   - Failed, killed, exit-74, or unverified-restore runs never copy staged outputs to --dest.
#   - Post-job state can be verified with:
#       python3 -m campaign_toolkit.quiet_cell verify --profile <name> --job-id <id>
set -euo pipefail

TOOLKIT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON_BIN=${BENCH_RAM_PYTHON:-python3}
SYSTEMCTL_BIN=${BENCH_RAM_SYSTEMCTL:-systemctl}
KACHE_BIN=""
KACHE_EXPLICIT=0
if [[ "${CAMPAIGN_QUIET_KACHE_BIN+x}" == "x" ]]; then
    KACHE_BIN=$CAMPAIGN_QUIET_KACHE_BIN
    KACHE_EXPLICIT=1
elif [[ "${BENCH_RAM_KACHE+x}" == "x" ]]; then
    KACHE_BIN=$BENCH_RAM_KACHE
    KACHE_EXPLICIT=1
fi
PROFILE_SPEC=${CAMPAIGN_QUIET_PROFILE:-}
JOB_ID=${CAMPAIGN_BENCH_RAM_JOB_ID:-${SLURM_JOB_ID:-}}
RAM_ROOT=${CAMPAIGN_BENCH_RAM_ROOT:-}
MAX_BYTES=${CAMPAIGN_BENCH_RAM_MAX_BYTES:-}
DEST_DIR=""
QUIET_JSON=""
QUIET_SERVICES=0
THREADS_SPEC=""
THREADS_SET=0
declare -a UNITS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --profile) PROFILE_SPEC=${2:?--profile requires a value}; shift 2 ;;
        --job-id) JOB_ID=${2:?--job-id requires a value}; shift 2 ;;
        --ram-root) RAM_ROOT=${2:?--ram-root requires a value}; shift 2 ;;
        --max-bytes) MAX_BYTES=${2:?--max-bytes requires a value}; shift 2 ;;
        --dest) DEST_DIR=${2:?--dest requires a value}; shift 2 ;;
        --quiet-json) QUIET_JSON=${2:?--quiet-json requires a value}; shift 2 ;;
        --quiet-services) QUIET_SERVICES=1; shift ;;
        --threads)
            if [[ $# -lt 2 ]]; then
                echo "ERROR: bench_ram.sh: --threads requires a value" >&2
                exit 2
            fi
            THREADS_SPEC=$2
            THREADS_SET=1
            shift 2
            ;;
        --unit) UNITS+=("${2:?--unit requires a value}"); shift 2 ;;
        --systemctl) SYSTEMCTL_BIN=${2:?--systemctl requires a value}; shift 2 ;;
        --kache) KACHE_BIN=${2:?--kache requires a value}; KACHE_EXPLICIT=1; shift 2 ;;
        --python) PYTHON_BIN=${2:?--python requires a value}; shift 2 ;;
        --) shift; break ;;
        -h|--help)
            sed -n '2,31p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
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

if [[ "$KACHE_EXPLICIT" -eq 0 && "$SYSTEMCTL_BIN" == "systemctl" ]]; then
    if KACHE_BIN=$(command -v kache 2>/dev/null); then
        :
    elif [[ -x "${HOME:-}/.local/bin/kache" ]]; then
        KACHE_BIN="${HOME}/.local/bin/kache"
    else
        KACHE_BIN=""
    fi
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

# Resolve RAM root, byte ceiling, and user units from flags / env / profile (fails closed if unconfigured).
resolve_args=()
[[ -n "$PROFILE_SPEC" ]] && resolve_args+=(--profile "$PROFILE_SPEC")
[[ -n "$RAM_ROOT" ]] && resolve_args+=(--ram-root "$RAM_ROOT")
[[ -n "$MAX_BYTES" ]] && resolve_args+=(--max-bytes "$MAX_BYTES")
for u in "${UNITS[@]}"; do
    resolve_args+=(--unit "$u")
done

CONFIG_JSON=$("$PYTHON_BIN" -m campaign_toolkit.quiet_cell resolve-config "${resolve_args[@]}")
RAM_ROOT=$("$PYTHON_BIN" -c 'import json, sys; print(json.loads(sys.argv[1])["ram_root"])' "$CONFIG_JSON")
MAX_BYTES=$("$PYTHON_BIN" -c 'import json, sys; print(json.loads(sys.argv[1])["max_bytes"])' "$CONFIG_JSON")
UNITS_RAW=$("$PYTHON_BIN" -c 'import json, sys
for u in json.loads(sys.argv[1])["units"]:
    print(u)' "$CONFIG_JSON")
UNITS=()
while IFS= read -r unit_line; do
    [[ -n "$unit_line" ]] && UNITS+=("$unit_line")
done <<< "$UNITS_RAW"
if [[ ${#UNITS[@]} -eq 0 ]]; then
    echo "ERROR: bench_ram.sh: resolved unit list is empty" >&2
    exit 2
fi

if [[ "$THREADS_SET" -eq 1 ]]; then
    threads_has_16t=""
    if ! threads_has_16t=$("$PYTHON_BIN" -c '
import sys
from campaign_toolkit.quiet_cell import includes_16t
try:
    print("1" if includes_16t(sys.argv[1]) else "0")
except ValueError as exc:
    print(f"ERROR: bench_ram.sh: invalid --threads {sys.argv[1]!r}: {exc}", file=sys.stderr)
    sys.exit(2)
' "$THREADS_SPEC"); then
        exit 2
    fi
    if [[ "$threads_has_16t" == "1" ]]; then
        QUIET_SERVICES=1
    elif [[ "$threads_has_16t" != "0" ]]; then
        echo "ERROR: bench_ram.sh: unexpected --threads parse result '$threads_has_16t'" >&2
        exit 2
    fi
fi

# Single fail-closed gate for RAM root existence, writability, and byte budget.
STAGE_ROOT="$RAM_ROOT/$JOB_ID"
precheck_args=(--ram-root "$RAM_ROOT" --max-bytes "$MAX_BYTES")
[[ -e "$STAGE_ROOT" || -L "$STAGE_ROOT" ]] && precheck_args+=(--stage-dir "$STAGE_ROOT")
"$PYTHON_BIN" -m campaign_toolkit.quiet_cell check-budget "${precheck_args[@]}"

STAGE_OUT="$STAGE_ROOT/out"
STAGE_TMP="$STAGE_ROOT/tmp"
STAGE_CREATED=0
STAGE_CLEANED=0
SERVICES_STOP_ATTEMPTED=0
SERVICES_STOP_OK=1
SERVICES_RESTORED=0
RESTORED_OK=1
CHILD_PID=""
CANCEL_RC=0

declare -a STOP_STATUSES=()
declare -a STOP_ERRORS=()
declare -a RESTORE_STATUSES=()
declare -a RESTORE_ERRORS=()
declare -a POST_STATES=()
declare -a RESTORE_VERIFIED=()

_init_service_arrays() {
    local i
    STOP_STATUSES=()
    STOP_ERRORS=()
    RESTORE_STATUSES=()
    RESTORE_ERRORS=()
    POST_STATES=()
    RESTORE_VERIFIED=()
    for (( i = 0; i < ${#UNITS[@]}; i++ )); do
        STOP_STATUSES+=("skipped")
        STOP_ERRORS+=("")
        RESTORE_STATUSES+=("not_attempted")
        RESTORE_ERRORS+=("")
        POST_STATES+=("")
        RESTORE_VERIFIED+=("false")
    done
}

_ensure_user_systemd_env() {
    local runtime_dir="${XDG_RUNTIME_DIR:-}"
    if [[ -z "$runtime_dir" ]]; then
        local uid
        uid=$(id -u)
        if [[ -d "/run/user/$uid" ]]; then
            runtime_dir="/run/user/$uid"
            export XDG_RUNTIME_DIR="$runtime_dir"
        fi
    fi
    if [[ -n "$runtime_dir" && -z "${DBUS_SESSION_BUS_ADDRESS:-}" && -e "$runtime_dir/bus" ]]; then
        export DBUS_SESSION_BUS_ADDRESS="unix:path=$runtime_dir/bus"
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

_is_transient_active_state() {
    case "${1:-}" in
        activating|reloading|refreshing) return 0 ;;
        *) return 1 ;;
    esac
}

_query_systemctl_active() {
    local unit=$1
    local out="" err="" err_file="" rc=0 state=""
    _ensure_user_systemd_env
    if [[ -d "${STAGE_TMP:-}" ]]; then
        err_file=$(mktemp "${STAGE_TMP}/quiet-ctl.XXXXXX")
    else
        err_file=$(mktemp "${TMPDIR:-/tmp}/quiet-ctl.XXXXXX" 2>/dev/null || mktemp /tmp/quiet-ctl.XXXXXX)
    fi
    if out=$("$SYSTEMCTL_BIN" --user is-active "$unit" 2>"$err_file"); then
        rc=0
    else
        rc=$?
    fi
    err=$(cat "$err_file" 2>/dev/null || true)
    rm -f "$err_file"
    state=$(printf '%s\n' "$out" | awk 'NF { print tolower($1); exit }')
    [[ -z "$state" ]] && state="unknown"
    SYSTEMCTL_ACTIVE_RC=$rc
    SYSTEMCTL_ACTIVE_STATE=$state
    if [[ -n "$err" ]]; then
        SYSTEMCTL_ACTIVE_OUT="$err"
    else
        SYSTEMCTL_ACTIVE_OUT="$out"
    fi
}

_restore_wait_budget() {
    # How many `poll_s` polls fit in the restore wait (shared by `_wait_systemctl_active`
    # and the kache start/retry loop, so the two cannot drift).
    local wait_s=${CAMPAIGN_QUIET_RESTORE_WAIT_S:-10}
    local poll_s=${CAMPAIGN_QUIET_RESTORE_POLL_S:-0.25}
    "$PYTHON_BIN" -c '
import math, sys
try:
    wait_s = float(sys.argv[1])
    poll_s = float(sys.argv[2])
except ValueError:
    wait_s, poll_s = 10.0, 0.25
if not math.isfinite(wait_s):
    wait_s = 10.0
if not math.isfinite(poll_s) or poll_s <= 0:
    poll_s = 0.25
poll_s = max(0.01, poll_s)
if wait_s <= 0:
    print(0)
else:
    print(max(1, int(math.ceil(wait_s / poll_s)) + 1))
' "$wait_s" "$poll_s"
}

_wait_systemctl_active() {
    local unit=$1
    _query_systemctl_active "$unit"
    if [[ "$SYSTEMCTL_ACTIVE_RC" -eq 0 && "$SYSTEMCTL_ACTIVE_STATE" == "active" ]]; then
        return 0
    fi
    if ! _is_transient_active_state "$SYSTEMCTL_ACTIVE_STATE"; then
        return 0
    fi
    local poll_s=${CAMPAIGN_QUIET_RESTORE_POLL_S:-0.25}
    local max_polls
    max_polls=$(_restore_wait_budget)
    local attempt=0
    while [[ "$attempt" -lt "$max_polls" && "$CANCEL_RC" -eq 0 ]] && _is_transient_active_state "$SYSTEMCTL_ACTIVE_STATE"; do
        sleep "$poll_s"
        _query_systemctl_active "$unit"
        attempt=$((attempt + 1))
    done
}

_has_kache_bin() {
    [[ -n "${KACHE_BIN:-}" ]] || return 1
    [[ -x "$KACHE_BIN" ]] || command -v "$KACHE_BIN" >/dev/null 2>&1
}

_kache_daemon_running() {
    _has_kache_bin || return 1
    local out=""
    if ! out=$("$KACHE_BIN" daemon status --json 2>/dev/null); then
        return 1
    fi
    "$PYTHON_BIN" -c '
import json, sys
try:
    data = json.loads(sys.argv[1])
except Exception:
    sys.exit(1)
sys.exit(0 if isinstance(data, dict) and data.get("daemon_running") is True else 1)
' "$out"
}

_stop_unmanaged_kache_daemon() {
    _has_kache_bin || return 0
    if _kache_daemon_running; then
        "$KACHE_BIN" daemon stop >/dev/null 2>&1 || true
    fi
}

_stop_user_services() {
    local i unit
    SERVICES_STOP_ATTEMPTED=1
    _init_service_arrays
    for (( i = 0; i < ${#UNITS[@]}; i++ )); do
        unit=${UNITS[$i]}
        _run_systemctl_user stop "$unit"
        if [[ "$SYSTEMCTL_LAST_RC" -eq 0 ]]; then
            if [[ "$unit" == "kache.service" ]]; then
                _stop_unmanaged_kache_daemon
            fi
            STOP_STATUSES[$i]="stopped"
            STOP_ERRORS[$i]=""
        else
            local err=${SYSTEMCTL_LAST_OUT:-"exit $SYSTEMCTL_LAST_RC"}
            STOP_STATUSES[$i]="failed"
            STOP_ERRORS[$i]="$err"
            SERVICES_STOP_OK=0
            echo "WARNING: bench_ram.sh: systemctl --user stop $unit failed: $err" >&2
        fi
    done
}

_restore_user_services() {
    if [[ "$QUIET_SERVICES" -eq 0 || "$SERVICES_STOP_ATTEMPTED" -eq 0 || "$SERVICES_RESTORED" -eq 1 ]]; then
        return 0
    fi
    # Latch cancellation without interrupting a start/check or skipping later units.
    local previous_traps
    previous_traps=$(trap -p INT TERM)
    trap 'CANCEL_RC=130' INT
    trap 'CANCEL_RC=143' TERM
    if [[ ${#STOP_STATUSES[@]} -ne ${#UNITS[@]} ]]; then
        _init_service_arrays
    fi
    local i unit start_rc start_out
    for (( i = 0; i < ${#UNITS[@]}; i++ )); do
        unit=${UNITS[$i]}
        if [[ "$unit" == "kache.service" ]] && _kache_daemon_running; then
            _query_systemctl_active "$unit"
            if [[ "$SYSTEMCTL_ACTIVE_RC" -ne 0 || "$SYSTEMCTL_ACTIVE_STATE" != "active" ]]; then
                "$KACHE_BIN" daemon stop >/dev/null 2>&1 || true
            fi
        fi
        _run_systemctl_user start "$unit"
        start_rc=$SYSTEMCTL_LAST_RC
        start_out=$SYSTEMCTL_LAST_OUT
        if [[ "$start_rc" -eq 0 ]]; then
            _wait_systemctl_active "$unit"
        else
            _query_systemctl_active "$unit"
        fi
        if [[ "$unit" == "kache.service" && "$start_rc" -eq 0 && "$SYSTEMCTL_ACTIVE_STATE" != "active" ]] && _kache_daemon_running; then
            # kache keeps a run lock: a daemon started outside the unit (the rustc wrapper
            # starts one on its first use, so any other build on the host does it) makes the
            # unit's own daemon exit with "another daemon holds the run lock, exiting", and
            # systemd then keeps the unit `activating` while Restart=on-failure retries it, or
            # `inactive` when the exit was clean. Clear the lock holder and start the unit
            # again, bounded by the restore wait, so only a kache that really cannot come back
            # is recorded as a failed restore. The retries only probe (the first start above
            # already waited the settle window), so the loop stays within that window.
            local attempt=0 kache_attempts poll_s
            kache_attempts=$(_restore_wait_budget)
            poll_s=${CAMPAIGN_QUIET_RESTORE_POLL_S:-0.25}
            while [[ "$attempt" -lt "$kache_attempts" && "$SYSTEMCTL_ACTIVE_STATE" != "active" && "$CANCEL_RC" -eq 0 ]] && _kache_daemon_running; do
                "$KACHE_BIN" daemon stop >/dev/null 2>&1 || true
                sleep "$poll_s"
                _run_systemctl_user start "$unit"
                start_rc=$SYSTEMCTL_LAST_RC
                start_out=$SYSTEMCTL_LAST_OUT
                [[ "$start_rc" -eq 0 ]] || break
                _query_systemctl_active "$unit"
                attempt=$((attempt + 1))
            done
        fi
        POST_STATES[$i]="$SYSTEMCTL_ACTIVE_STATE"
        if [[ "$start_rc" -eq 0 && "$SYSTEMCTL_ACTIVE_RC" -eq 0 && "$SYSTEMCTL_ACTIVE_STATE" == "active" ]]; then
            RESTORE_STATUSES[$i]="restored"
            RESTORE_ERRORS[$i]=""
            RESTORE_VERIFIED[$i]="true"
        else
            RESTORE_STATUSES[$i]="failed"
            RESTORE_VERIFIED[$i]="false"
            RESTORED_OK=0
            if [[ "$start_rc" -ne 0 ]]; then
                local err=${start_out:-"exit $start_rc"}
                RESTORE_ERRORS[$i]="$err"
                echo "WARNING: bench_ram.sh: systemctl --user start $unit failed: $err (state=${SYSTEMCTL_ACTIVE_STATE})" >&2
            else
                local detail=${SYSTEMCTL_ACTIVE_OUT:-"exit $SYSTEMCTL_ACTIVE_RC"}
                local err="post-restore check failed: systemctl --user is-active $unit returned $SYSTEMCTL_ACTIVE_STATE ($detail)"
                RESTORE_ERRORS[$i]="$err"
                echo "WARNING: bench_ram.sh: $err" >&2
            fi
        fi
    done
    SERVICES_RESTORED=1
    eval "$previous_traps"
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
        "${RESTORE_ERRORS[@]}" \
        "${POST_STATES[@]}" \
        "${RESTORE_VERIFIED[@]}" <<'PY'
import json, sys
n = int(sys.argv[1])
args = sys.argv[2:]
units = args[0:n]
s_stat = args[n:2*n]
s_err = args[2*n:3*n]
r_stat = args[3*n:4*n]
r_err = args[4*n:5*n]
p_state = args[5*n:6*n]
r_ver = args[6*n:7*n]
records = []
for i in range(n):
    records.append({
        "unit": units[i],
        "scope": "user",
        "stop_status": s_stat[i],
        "stop_error": s_err[i] or None,
        "restore_status": r_stat[i],
        "restore_error": r_err[i] or None,
        "post_state": p_state[i] or None,
        "restore_verified": r_ver[i] == "true",
    })
print(json.dumps(records))
PY
}

_stage_peak_bytes() {
    if [[ -e "$STAGE_ROOT" ]]; then
        "$PYTHON_BIN" -c 'import sys; from campaign_toolkit.quiet_cell import dir_size_bytes; print(dir_size_bytes(sys.argv[1]))' "$STAGE_ROOT" 2>/dev/null || printf '0\n'
    else
        printf '0\n'
    fi
}

_cleanup_stage() {
    if [[ "$STAGE_CREATED" -eq 1 && -e "$STAGE_ROOT" ]]; then
        "$PYTHON_BIN" -m campaign_toolkit.quiet_cell cleanup \
            --ram-root "$RAM_ROOT" \
            --stage-dir "$STAGE_ROOT" || true
    fi
    if [[ ! -e "$STAGE_ROOT" && ! -L "$STAGE_ROOT" ]]; then
        STAGE_CLEANED=1
    else
        STAGE_CLEANED=0
    fi
}

_write_quiet_manifest() {
    local target=$1 peak=$2 accepted=$3 exit_code=$4 outcome=$5 copied_to=$6 freq_json=${7:-}
    local services_json
    services_json=$(_build_services_json)
    local wm_args=(
        --out "$target"
        --job-id "$JOB_ID"
        --ram-root "$RAM_ROOT"
        --stage-dir "$STAGE_ROOT"
        --max-bytes "$MAX_BYTES"
        --peak-bytes "$peak"
        --services-json "$services_json"
        --cell-exit-code "$exit_code"
        --cell-outcome "$outcome"
        --print-line
    )
    [[ "$STAGE_CLEANED" -eq 1 ]] && wm_args+=(--cleaned)
    [[ -n "$copied_to" ]] && wm_args+=(--copied-to "$copied_to")
    [[ -n "$freq_json" ]] && wm_args+=(--frequency-json "$freq_json")
    [[ "$QUIET_SERVICES" -eq 1 ]] && wm_args+=(--services-requested)
    if [[ "$accepted" -eq 1 ]]; then
        wm_args+=(--accepted)
    else
        wm_args+=(--rejected)
    fi
    [[ "$RESTORED_OK" -eq 0 ]] && wm_args+=(--restore-failed)
    "$PYTHON_BIN" -m campaign_toolkit.quiet_cell write-manifest "${wm_args[@]}" >&2
}

_on_exit() {
    _restore_user_services
    _cleanup_stage
}

_on_signal() {
    local sig=$1 code=$2
    # Ignore duplicate signals while forwarding and running restore/cleanup teardown.
    trap '' INT TERM
    if [[ -n "$CHILD_PID" ]]; then
        # The leader may exit while descendants keep writing. Signal the whole
        # owned session, then bound its grace period even if it ignores TERM.
        kill "-$sig" -- "-$CHILD_PID" 2>/dev/null || true
        sleep 1
        kill -KILL -- "-$CHILD_PID" 2>/dev/null || true
        wait "$CHILD_PID" 2>/dev/null || true
        CHILD_PID=""
    fi
    _restore_user_services
    local peak
    peak=$(_stage_peak_bytes)
    _cleanup_stage
    if [[ -n "$QUIET_JSON" ]]; then
        _write_quiet_manifest "$QUIET_JSON" "$peak" 0 "$code" "killed" "" || true
    fi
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
if [[ "$SERVICES_STOP_OK" -eq 1 ]]; then
    setsid "$@" &
    CHILD_PID=$!
    wait "$CHILD_PID" || cmd_rc=$?
else
    echo "ERROR: bench_ram.sh: refusing measurement because user services could not be stopped" >&2
    cmd_rc=3
fi

# Restore and verify user services immediately after measurement so quiet.json records real state.
_restore_user_services
if [[ "$CANCEL_RC" -ne 0 ]]; then
    _on_signal "$((CANCEL_RC - 128))" "$CANCEL_RC"
fi
CHILD_PID=""

# The recorder's "measured, not accepted" (#186): the measurement itself is complete, so the outputs
# are kept and accepted as measured; only the final exit status carries the refusal.
NOT_ACCEPTED_RC=0
if [[ "$cmd_rc" -eq 79 ]]; then
    NOT_ACCEPTED_RC=79
    cmd_rc=0
fi

cell_outcome="accepted"
if [[ "$cmd_rc" -gt 128 ]]; then
    cell_outcome="killed"
elif [[ "$cmd_rc" -eq 74 || "$cmd_rc" -eq 75 ]]; then
    cell_outcome="refused"
elif [[ "$cmd_rc" -ne 0 ]]; then
    cell_outcome="failed"
fi

budget_rc=0
budget_json=""
budget_json=$("$PYTHON_BIN" -m campaign_toolkit.quiet_cell check-budget \
    --ram-root "$RAM_ROOT" \
    --stage-dir "$STAGE_ROOT" \
    --max-bytes "$MAX_BYTES" \
    --json) || budget_rc=$?

if [[ "$budget_rc" -eq 0 ]]; then
    peak_bytes=$("$PYTHON_BIN" -c 'import json, sys; print(json.loads(sys.argv[1])["stage_bytes"])' "$budget_json")
else
    peak_bytes=$(_stage_peak_bytes)
fi

# Fail closed: only copy staged outputs when the cell exited 0, stayed within the RAM budget,
# and every quieted user service was restored and verified active.
ACCEPTED=0
if [[ "$cmd_rc" -eq 0 && "$budget_rc" -eq 0 && "$RESTORED_OK" -eq 1 ]]; then
    ACCEPTED=1
else
    if [[ "$cell_outcome" == "accepted" ]]; then
        cell_outcome="failed"
    fi
fi

COPIED_TO=""
if [[ "$ACCEPTED" -eq 1 && -n "$DEST_DIR" ]]; then
    "$PYTHON_BIN" -m campaign_toolkit.quiet_cell copy-back \
        --ram-root "$RAM_ROOT" \
        --stage-dir "$STAGE_OUT" \
        --dest "$DEST_DIR" \
        --max-bytes "$MAX_BYTES" >/dev/null
    COPIED_TO="$DEST_DIR"
fi

# Read any staged frequency summary and registered inner run dirs before cleaning up $STAGE_ROOT.
FREQ_SUMMARY_JSON=$("$PYTHON_BIN" -c '
import json, sys
from campaign_toolkit.quiet_cell import extract_frequency_summary
summary = extract_frequency_summary(sys.argv[1])
if summary is not None:
    print(json.dumps(summary))
' "$STAGE_OUT" 2>/dev/null || true)

REGISTERED_RUN_DIRS=()
# Each recorder's own exit status, by run directory: one arm's failure says nothing about another.
declare -A RUN_DIR_RCS=()
if [[ "$QUIET_SERVICES" -eq 1 && -s "$RUN_DIRS_FILE.rc" ]]; then
    while IFS=$'\t' read -r rc_dir rc_value; do
        [[ -n "$rc_dir" && "$rc_value" =~ ^[0-9]+$ ]] && RUN_DIR_RCS["$rc_dir"]=$rc_value
    done < "$RUN_DIRS_FILE.rc"
fi
if [[ "$QUIET_SERVICES" -eq 1 && -s "$RUN_DIRS_FILE" ]]; then
    while IFS= read -r line; do
        [[ -n "$line" ]] && REGISTERED_RUN_DIRS+=("$line")
    done < "$RUN_DIRS_FILE"
fi

# Clean up RAM stage and verify removal BEFORE writing quiet.json so `cleaned` reflects reality.
_cleanup_stage

manifest_target="$QUIET_JSON"
if [[ -z "$manifest_target" && "$ACCEPTED" -eq 1 && -n "$DEST_DIR" ]]; then
    manifest_target="$DEST_DIR/quiet.json"
fi

if [[ -n "$manifest_target" ]]; then
    _write_quiet_manifest "$manifest_target" "$peak_bytes" "$ACCEPTED" "$cmd_rc" "$cell_outcome" "$COPIED_TO" "$FREQ_SUMMARY_JSON"
fi

services_json=$(_build_services_json)

# If an inner record_run.py registered run directories, update their quiet.json/run.yaml/report.md with final restore state.
PUBLISH_RC=0
if [[ "$QUIET_SERVICES" -eq 1 && ${#REGISTERED_RUN_DIRS[@]} -gt 0 ]]; then
    for entry in "${REGISTERED_RUN_DIRS[@]}"; do
        want_publish="0"
        IFS=$'\t' read -r croot rdir want_publish <<< "$entry"
        if [[ -z "${rdir:-}" ]]; then
            rdir="$croot"
            croot=""
            want_publish="0"
        fi
        [[ -n "$rdir" && -d "$rdir" ]] || continue
        # A run that reported no status of its own takes the command's (fail closed).
        arm_rc=${RUN_DIR_RCS["$rdir"]:-$cmd_rc}
        [[ "$arm_rc" -ne 79 ]] || arm_rc=0  # measured, not accepted: the measurement is complete
        arm_outcome="accepted"
        if [[ "$arm_rc" -gt 128 ]]; then
            arm_outcome="killed"
        elif [[ "$arm_rc" -eq 74 || "$arm_rc" -eq 75 ]]; then
            arm_outcome="refused"
        elif [[ "$arm_rc" -ne 0 ]]; then
            arm_outcome="failed"
        fi
        finalize_rc=0
        "$PYTHON_BIN" - "$rdir" "$services_json" "$croot" "$STAGE_CLEANED" "$RESTORED_OK" "$arm_rc" "$arm_outcome" "${want_publish:-0}" "$budget_rc" "$TOOLKIT_ROOT" <<'PY' || finalize_rc=$?
import json, os, pathlib, subprocess, sys
import yaml
run_dir = pathlib.Path(sys.argv[1])
services = json.loads(sys.argv[2])
croot = sys.argv[3]
cleaned = sys.argv[4] == "1"
restored_ok = sys.argv[5] == "1"
cmd_rc = int(sys.argv[6])
outer_outcome = sys.argv[7]
want_publish = sys.argv[8] == "1"
budget_rc = int(sys.argv[9])
toolkit_root = sys.argv[10]

if toolkit_root and toolkit_root not in sys.path:
    sys.path.append(toolkit_root)

def finalize(rec, source):
    if not isinstance(rec, dict):
        print(
            f"ERROR: bench_ram.sh: {source}: quiet_cell record must be a mapping, "
            f"got {type(rec).__name__}",
            file=sys.stderr,
        )
        sys.exit(2)
    if "ram_stage" in rec:
        ram_stage = rec["ram_stage"]
        if not isinstance(ram_stage, dict):
            print(
                f"ERROR: bench_ram.sh: {source}: 'ram_stage' must be a mapping, "
                f"got {type(ram_stage).__name__}",
                file=sys.stderr,
            )
            sys.exit(2)
    else:
        ram_stage = {}
        rec["ram_stage"] = ram_stage
    rec["services"] = services
    rec["services_requested"] = True
    rec["restored_ok"] = restored_ok
    ram_stage["cleaned"] = cleaned
    if cmd_rc != 0:
        rec["cell_exit_code"] = cmd_rc
        rec["accepted"] = False
        rec["cell_outcome"] = outer_outcome if outer_outcome in ("failed", "killed", "refused") else "failed"
    elif not restored_ok or not cleaned:
        rec["accepted"] = False
        if rec.get("cell_outcome") in (None, "accepted"):
            rec["cell_outcome"] = "failed"
    elif rec.get("cell_exit_code") in (None, 0) and rec.get("cell_outcome") not in ("failed", "killed", "refused"):
        rec["accepted"] = True
        rec["cell_outcome"] = "accepted"

def mark_not_accepted(manifest, step, error):
    from campaign_toolkit import run_state
    if not run_state.timing_complete(manifest):
        # A hole in the grid is not a complete measurement: refused (78), never marked.
        print(run_state.incomplete_message(run_dir, manifest, step, error), file=sys.stderr)
        sys.exit(78)
    record = run_state.state_record(manifest, publish=want_publish, step=step, error=error)
    run_state.write_state(run_dir, record)
    print(run_state.not_accepted_message(run_dir, croot or os.getcwd(), step, error), file=sys.stderr)

qpath = run_dir / "quiet.json"
if qpath.is_file():
    rec = json.loads(qpath.read_text())
    finalize(rec, str(qpath))
    qpath.write_text(json.dumps(rec, indent=2) + "\n")
mpath = run_dir / "run.yaml"
if mpath.is_file():
    manifest = yaml.safe_load(mpath.read_text())
    if isinstance(manifest, dict) and isinstance(manifest.get("quiet_cell"), dict):
        finalize(manifest["quiet_cell"], f"{mpath}: quiet_cell")
        mpath.write_text(yaml.safe_dump(manifest, sort_keys=False))
        is_full_manifest = all(k in manifest for k in ("suite_id", "target_profile", "threads"))
        if croot and (run_dir / "report.md").is_file():
            env = dict(os.environ, CAMPAIGN_ROOT=croot)
            if toolkit_root:
                parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
                if toolkit_root not in parts:
                    parts.append(toolkit_root)
                env["PYTHONPATH"] = os.pathsep.join(parts)
            proc = subprocess.run(
                [sys.executable, "-m", "campaign_toolkit.report_run", "--run-dir", str(run_dir)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            out = (proc.stdout or "") + (proc.stderr or "")
            if out:
                print(out, end="" if out.endswith("\n") else "\n", file=sys.stderr)
            if proc.returncode != 0:
                if cmd_rc == 0 and budget_rc == 0:
                    if is_full_manifest:
                        mark_not_accepted(manifest, "report_run", out.strip() or f"exit {proc.returncode}")
                    sys.exit(79)
        if cmd_rc == 0 and budget_rc == 0 and (not restored_ok or not cleaned) and is_full_manifest:
            if not (run_dir / "STATE").exists():
                problems = []
                if not restored_ok:
                    problems.append("quiet_cell.restored_ok is false: service restoration was not verified")
                if not cleaned:
                    problems.append("quiet_cell.ram_stage.cleaned is false: RAM stage could not be removed")
                mark_not_accepted(manifest, "publication", "\n".join(problems))
            sys.exit(79)
PY
        if [[ "$finalize_rc" -eq 78 ]]; then
            PUBLISH_RC=1
            continue
        elif [[ "$finalize_rc" -eq 79 ]]; then
            [[ "$PUBLISH_RC" -eq 1 ]] || PUBLISH_RC=79
            continue
        elif [[ "$finalize_rc" -ne 0 ]]; then
            exit "$finalize_rc"
        fi
        if [[ -n "$croot" && "${want_publish:-0}" == "1" && "$arm_rc" -eq 0 && "$budget_rc" -eq 0 && "$RESTORED_OK" -eq 1 && "$STAGE_CLEANED" -eq 1 && ! -e "$rdir/STATE" ]]; then
            if ! CAMPAIGN_ROOT="$croot" PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$TOOLKIT_ROOT" "$PYTHON_BIN" -m campaign_toolkit.publish_report "$rdir"; then
                state_rc=0
                CAMPAIGN_ROOT="$croot" PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$TOOLKIT_ROOT" "$PYTHON_BIN" -m campaign_toolkit.run_state "$rdir" publish_report \
                    "the deferred publication failed; see the job log" || state_rc=$?
                if [[ "$state_rc" -eq 79 && "$PUBLISH_RC" -ne 1 ]]; then
                    PUBLISH_RC=79
                else
                    PUBLISH_RC=1
                fi
            fi
        fi
    done
fi

if [[ "$cmd_rc" -ne 0 ]]; then
    exit "$cmd_rc"
fi
if [[ "$budget_rc" -ne 0 ]]; then
    exit "$budget_rc"
fi
if [[ "$RESTORED_OK" -eq 0 ]]; then
    echo "ERROR: bench_ram.sh: user service restoration could not be verified" >&2
    if [[ "$PUBLISH_RC" -ne 0 ]]; then
        exit "$PUBLISH_RC"
    fi
    if [[ "$NOT_ACCEPTED_RC" -ne 0 ]]; then
        exit "$NOT_ACCEPTED_RC"
    fi
    exit 3
fi
if [[ "$STAGE_CLEANED" -eq 0 ]]; then
    echo "ERROR: bench_ram.sh: RAM stage $STAGE_ROOT could not be removed" >&2
    if [[ "$PUBLISH_RC" -ne 0 ]]; then
        exit "$PUBLISH_RC"
    fi
    if [[ "$NOT_ACCEPTED_RC" -ne 0 ]]; then
        exit "$NOT_ACCEPTED_RC"
    fi
    exit 3
fi
if [[ "$NOT_ACCEPTED_RC" -ne 0 ]]; then
    exit "$NOT_ACCEPTED_RC"
fi
if [[ "$PUBLISH_RC" -ne 0 ]]; then
    exit "$PUBLISH_RC"
fi

exit 0
