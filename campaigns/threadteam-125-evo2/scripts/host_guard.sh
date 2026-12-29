#!/usr/bin/env bash
# Host preflight & post-flight guard for evo2 exclusive benchmark cells.
# Exits 2 (without measuring) if governor != performance, boost != 0, or host is not quiet.
set -euo pipefail

PHASE="${1:-pre}"
OUT_JSON="${2:-}"

HOST="$(hostname)"
NPROC="$(nproc)"
GOV_BAD=""
for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    g="$(cat "$f")"
    if [[ "$g" != "performance" ]]; then
        GOV_BAD="${GOV_BAD} ${f}=${g}"
    fi
done
GOV="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
BOOST="$(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null || echo missing)"

# Read per-CPU current MHz and max MHz inside the cell.
FREQ_STATS="$(python3 -c '
import glob, json, statistics
cur = []
for p in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq")):
    try:
        cur.append(int(open(p).read().strip()) / 1000.0)
    except Exception:
        pass
mx = []
for p in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/cpuinfo_max_freq")):
    try:
        mx.append(int(open(p).read().strip()) / 1000.0)
    except Exception:
        pass
print(json.dumps({
    "n_cur": len(cur),
    "min_mhz": round(min(cur), 2) if cur else None,
    "mean_mhz": round(statistics.mean(cur), 2) if cur else None,
    "max_mhz": round(max(cur), 2) if cur else None,
    "cpuinfo_max_mhz": round(max(mx), 2) if mx else None,
}))
')"

# Measure host CPU busy % over 1.0s via /proc/stat (retry once after 3s if busy on pre-check).
measure_busy() {
    python3 -c '
import time, json
def read_stat():
    res = {}
    with open("/proc/stat") as f:
        for line in f:
            if line.startswith("cpu"):
                parts = line.split()
                vals = [int(x) for x in parts[1:]]
                idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
                total = sum(vals)
                res[parts[0]] = (total, idle)
    return res
s1 = read_stat()
time.sleep(1.0)
s2 = read_stat()
def pct(k):
    dt = s2[k][0] - s1[k][0]
    di = s2[k][1] - s1[k][1]
    return round(100.0 * (dt - di) / dt, 2) if dt > 0 else 0.0
per_cpu = {k: pct(k) for k in sorted(s1) if k != "cpu"}
print(json.dumps({
    "total_busy_pct": pct("cpu"),
    "max_cpu_busy_pct": max(per_cpu.values()) if per_cpu else 0.0,
    "loadavg": open("/proc/loadavg").read().strip(),
}))
'
}

BUSY_STATS="$(measure_busy)"
TOTAL_BUSY="$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['total_busy_pct'])" "$BUSY_STATS")"
MAX_CPU_BUSY="$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['max_cpu_busy_pct'])" "$BUSY_STATS")"

if [[ "$PHASE" == "pre" ]]; then
    IS_QUIET="$(python3 -c "import sys; print(1 if float(sys.argv[1]) <= 5.0 and float(sys.argv[2]) <= 15.0 else 0)" "$TOTAL_BUSY" "$MAX_CPU_BUSY")"
    if [[ "$IS_QUIET" == "0" ]]; then
        sleep 3
        BUSY_STATS="$(measure_busy)"
        TOTAL_BUSY="$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['total_busy_pct'])" "$BUSY_STATS")"
        MAX_CPU_BUSY="$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['max_cpu_busy_pct'])" "$BUSY_STATS")"
    fi
fi

FAIL_REASON=""
if [[ -n "$GOV_BAD" ]]; then
    FAIL_REASON="governor not performance:${GOV_BAD}"
fi
if [[ "$BOOST" != "0" ]]; then
    FAIL_REASON="${FAIL_REASON:+${FAIL_REASON}; }cpufreq/boost=${BOOST} (expected 0)"
fi
if [[ "$PHASE" == "pre" ]]; then
    IS_QUIET="$(python3 -c "import sys; print(1 if float(sys.argv[1]) <= 5.0 and float(sys.argv[2]) <= 15.0 else 0)" "$TOTAL_BUSY" "$MAX_CPU_BUSY")"
    if [[ "$IS_QUIET" == "0" ]]; then
        FAIL_REASON="${FAIL_REASON:+${FAIL_REASON}; }host not quiet: total_busy=${TOTAL_BUSY}% max_cpu_busy=${MAX_CPU_BUSY}% (${BUSY_STATS})"
    fi
fi

SUMMARY="$(python3 -c '
import json, sys, datetime
doc = {
    "phase": sys.argv[1],
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "host": sys.argv[2],
    "nproc": int(sys.argv[3]),
    "governor": sys.argv[4],
    "boost": sys.argv[5],
    "freq": json.loads(sys.argv[6]),
    "busy": json.loads(sys.argv[7]),
    "passed": sys.argv[8] == "",
    "fail_reason": sys.argv[8] or None,
}
print(json.dumps(doc, indent=2))
' "$PHASE" "$HOST" "$NPROC" "$GOV" "$BOOST" "$FREQ_STATS" "$BUSY_STATS" "$FAIL_REASON")"

echo "[host_guard:$PHASE] $SUMMARY"
if [[ -n "$OUT_JSON" ]]; then
    printf '%s\n' "$SUMMARY" > "$OUT_JSON"
fi

if [[ -n "$FAIL_REASON" ]]; then
    echo "HOST GUARD FAILED ($PHASE): $FAIL_REASON" >&2
    exit 2
fi
