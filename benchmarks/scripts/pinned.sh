#!/usr/bin/env bash
# boundary-protocol: b1
# Run one measurement pinned to CPUS, valid only if CPUS were idle right
# before and right after it (PERFORMANCE_TIPS.md, Performance-Sensitive Tests
# And Benchmarks). The command's stdout is printed only for a valid run; a run
# spoiled by other load is retried up to PINNED_RETRIES times (default 3),
# waiting PINNED_WAIT seconds (default 30) for the cores to become idle.
#
#   pinned.sh CPUS -- COMMAND [ARGS...]
#   pinned.sh --profile NAME --threads N -- COMMAND [ARGS...]
#   pinned.sh --dry-run (CPUS | --profile NAME --threads N) [-- COMMAND [ARGS...]]
#
# With --profile the CPUS are the profile's measured set for that thread row, and the idle
# gate takes the SMT siblings from the profile (a hardware profile of the toolkit's
# `campaign_toolkit/profiles/`, or a YAML path). Without it the siblings come from the live
# topology, as before. --dry-run prints the taskset line, the measured CPUs, the CPUs the idle
# gate checks (SMT siblings included) and the observer's CPUs, and runs nothing: it reads
# neither /proc/stat nor the load, so it works on any host and for any profile.
#
# Exits 75 when no valid run was obtained. CPU affinity is Linux-only: on
# other hosts the command runs unpinned and a note goes to stderr.
# With PINNED_BOUNDARY_FD, b1 start/stop/accept/discard markers require an ok ACK;
# protocol failure (or unavailable pinning) exits 74. No unpinned fallback in b1.
# The measured command's nonzero exit status is preserved.
#
# Adapted from `tensor4all/tprims-rs` `benchmarks/scripts/pinned.sh`
# (MIT, Copyright (c) 2026 Lukas Devos and tensor4all contributors). The
# effective idle window, busy threshold and retry budget are echoed to stderr,
# so the guard log of a run records the policy that was actually in force
# rather than the one the manifest assumes.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
profile="" threads="" dry=0 cpus=""
while [[ ${1:-} == --* && ${1:-} != -- ]]; do
    case $1 in
        --dry-run) dry=1; shift ;;
        --profile) profile=${2:?--profile needs a name}; shift 2 ;;
        --threads) threads=${2:?--threads needs a count}; shift 2 ;;
        *) echo "pinned.sh: unknown option $1" >&2; exit 64 ;;
    esac
done
if [[ -n $profile ]]; then
    [[ -n $threads ]] || { echo "pinned.sh: --profile needs --threads" >&2; exit 64; }
    cpus=$(python3 "$here/idle_cpus.py" resolve --profile "$profile" --threads "$threads" --json \
        | python3 -c 'import json,sys; print(json.load(sys.stdin)["measured"])')
else
    cpus=${1:?pinned.sh: CPUS (or --profile and --threads) required}; shift
fi
[[ ${1:-} == -- ]] && shift
if (( dry )); then
    if [[ -n $profile ]]; then
        python3 "$here/idle_cpus.py" resolve --profile "$profile" --threads "$threads"
    else
        python3 "$here/idle_cpus.py" check "$cpus" --dry-run
    fi
    echo "taskset:         taskset -c $cpus ${*:-COMMAND}"
    exit 0
fi
# Check the command before taskset: otherwise taskset prints the full path it
# failed to execute, which would reach .guard and the failed-cell archive.
command_problem() {
    (( $# )) || return 0
    local cmd=$1 resolved shebang rest interp
    if [[ $cmd == */* ]]; then resolved=$cmd; else resolved=$(type -P -- "$cmd" || true); fi
    if [[ -z $resolved || ! -f $resolved || ! -x $resolved ]]; then
        echo "pinned.sh: cannot execute ${cmd##*/}: not found or not executable" >&2
        return 1
    fi
    shebang=""
    IFS= read -r shebang < "$resolved" || true
    if [[ $shebang == '#!'* ]]; then
        rest=${shebang#\#!}
        read -r interp _ <<< "$rest" || true
        if [[ -z $interp || ! -f $interp || ! -x $interp ]]; then
            echo "pinned.sh: cannot execute ${cmd##*/}: not found or not executable" >&2
            return 1
        fi
    fi
    return 0
}
seconds=${PINNED_IDLE_SECONDS:-3}
max_busy=${PINNED_MAX_BUSY:-0.05}
retries=${PINNED_RETRIES:-3}
wait=${PINNED_WAIT:-30}
check() (
    if [[ -n ${PINNED_BOUNDARY_FD:-} ]]; then
        exec {PINNED_BOUNDARY_FD}>&-
        unset PINNED_BOUNDARY_FD
    fi
    # idle_cpus names a process by pid and comm only and reports an unexpected
    # failure as one exception type, so this check adds no user, uid, command
    # line or path to the .guard file.
    python3 "$here/idle_cpus.py" check "$cpus" ${profile:+--profile "$profile"} \
        --own "$$" --own "$PPID" --seconds "$seconds" --max-busy "$max_busy" 2>&1
)
# The recorder owns sampling; this script owns the measurement/retry boundaries.
boundary() {
    [[ -n ${PINNED_BOUNDARY_FD:-} ]] || return 0
    local reply
    printf '%s\n' "$1" >&"$PINNED_BOUNDARY_FD"
    if ! IFS= read -r -t 30 -u "$PINNED_BOUNDARY_FD" reply || [[ $reply != ok ]]; then
        echo "pinned.sh: boundary protocol b1 acknowledgement failed" >&2
        exit 74
    fi
}
if [[ $(uname -s) != Linux ]] || [[ ! -r /proc/stat ]] || ! command -v taskset >/dev/null; then
    if [[ -n ${PINNED_BOUNDARY_FD:-} ]]; then
        echo "pinned.sh: boundary protocol b1 requires CPU pinning; nothing measured" >&2
        exit 74
    fi
    if ! command_problem "$@"; then
        exit 127
    fi
    echo "pinned.sh: CPU pinning unavailable on this host (Linux only); running unpinned" >&2
    exec "$@"
fi
echo "pinned.sh: cpus=$cpus idle_window=${seconds}s max_busy=$max_busy retries=$retries" >&2
tmp=$(mktemp); trap 'rm -f "$tmp"' EXIT
for attempt in $(seq 1 "$retries"); do
    if ! out=$(check); then
        printf '%s\n' "$out" >&2
        echo "pinned.sh: cpus $cpus busy before run (attempt $attempt); waiting" >&2
        sleep "$wait"; continue
    fi
    boundary start
    if ! command_problem "$@"; then
        boundary stop
        boundary discard
        exit 127
    fi
    status=0
    # Never expose the guard channel to the measured command.
    if (
        if [[ -n ${PINNED_BOUNDARY_FD:-} ]]; then
            exec {PINNED_BOUNDARY_FD}>&-
            unset PINNED_BOUNDARY_FD
        fi
        exec taskset -c "$cpus" "$@"
    ) > "$tmp"; then :; else status=$?; fi
    boundary stop
    if (( status != 0 )); then
        boundary discard
        exit "$status"
    fi
    if out=$(check); then
        boundary accept
        cat "$tmp"
        echo "pinned.sh: cpus $cpus idle before and after (attempt $attempt)" >&2
        exit 0
    fi
    printf '%s\n' "$out" >&2
    boundary discard
    echo "pinned.sh: cpus $cpus busy after run (attempt $attempt); discarding it" >&2
done
echo "pinned.sh: no valid run on cpus $cpus" >&2
exit 75
