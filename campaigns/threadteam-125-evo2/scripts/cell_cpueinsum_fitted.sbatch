#!/usr/bin/env bash
#SBATCH -p perf
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --exclusive
#SBATCH -t 01:00:00
#SBATCH -J p170-ce131
#SBATCH -o /home/shinaoka/work/p170.1-evo2-2026-12-29/logs/ce131-%j.log
set -euo pipefail

ROOT="$HOME/work/p170.1-evo2-2026-12-29"
RES="$ROOT/results/cpueinsum-131-fitted"
BIN="$ROOT/target-cpueinsum/release/cpueinsum-replay"
CORPUS="$ROOT/repos/symtn-gemm-trace/gemm-trace-corpus"
FIT_PY="$ROOT/repos/cpueinsum-rs/benchmarks/issue80/fit_routes.py"
mkdir -p "$RES"

export PATH="$HOME/.cargo/bin:$PATH"
unset RAYON_NUM_THREADS OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS VECLIB_MAXIMUM_THREADS

bash "$ROOT/scripts/host_guard.sh" pre "$RES/guard-pre.json"

HOST="$(hostname)"
NPROC="$(nproc)"
JOB="${SLURM_JOB_ID:-local}"
CPUEINSUM_REV="$(git -C "$ROOT/repos/cpueinsum-rs" rev-parse HEAD)"
CORPUS_REV="$(git -C "$ROOT/repos/symtn-gemm-trace" rev-parse HEAD)"
WIDTH_CAPTURE="1=itebd-heff-c96fb0c9-t4-x86_64,4=itebd-heff-c96fb0c9-t4-x86_64,8=itebd-heff-c96fb0c9-t4-x86_64,16=itebd-heff-c853d94f-t96-x86_64"
ROWS="per_job,fused,strided_runs,auto"
DTYPES="float64,complex128"
REPS="${CE131_REPS:-5}"
PRIME_MS="${CE131_PRIME_MS:-250}"

echo "=== cpueinsum-rs#131 FITTED_ROWS cell: job=${JOB} host=${HOST} nproc=${NPROC} ==="
echo "cpueinsum_commit=${CPUEINSUM_REV}"
echo "corpus_commit=${CORPUS_REV}"
echo "rustc=$(rustc -V)"
echo "binary_sha256=$(sha256sum "$BIN" | awk '{print $1}')"

rm -f "$RES"/verify-w*.csv "$RES"/run-p*-w*.csv "$RES"/row-telemetry.tsv
printf "cpueinsum_commit\tslurm_job_id\tphase\tpass\twidth\tpinned_cpus\thost\tnproc\tgovernor\tboost\tmean_mhz_before\tmean_mhz_after\twall_sec\n" > "$RES/row-telemetry.tsv"

read_mean_mhz() {
    python3 -c '
import glob, statistics
vals = [int(open(p).read().strip()) / 1000.0 for p in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq"))]
print(f"{statistics.mean(vals):.2f}")
'
}

pin_for_width() {
    case "$1" in
        1) echo "0" ;;
        4) echo "0-3" ;;
        8) echo "0-7" ;;
        16) echo "0-15" ;;
    esac
}

# 1. Correctness precedes timing: verify every width on the exact declared grid.
for W in 1 4 8 16; do
    PIN="$(pin_for_width "$W")"
    MHZ_B="$(read_mean_mhz)"
    T0="$(date +%s)"
    VLOG="$RES/verify-w${W}.stdout"
    taskset -c "$PIN" "$BIN" verify \
        --threads "$W" \
        --corpus-dir "$CORPUS" \
        --width-capture "$WIDTH_CAPTURE" \
        --dtype "$DTYPES" \
        --rows "$ROWS" \
        --census-csv "$RES/verify-w${W}.csv" | tee "$VLOG"
    grep -q "all comparisons within tolerance" "$VLOG" || {
        echo "ERROR: verify failed at width ${W}" >&2
        exit 1
    }
    T1="$(date +%s)"
    MHZ_A="$(read_mean_mhz)"
    GOV="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
    BST="$(cat /sys/devices/system/cpu/cpufreq/boost)"
    printf "%s\t%s\tverify\tverify\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
        "$CPUEINSUM_REV" "$JOB" "$W" "$PIN" "$HOST" "$NPROC" "$GOV" "$BST" "$MHZ_B" "$MHZ_A" "$((T1 - T0))" >> "$RES/row-telemetry.tsv"
done

# 2. A/A-gated timing passes: two rotated process sets (p0 rotate=0, p1 rotate=2) across widths 1,4,8,16.
for PASS in 0 1; do
    ROT=$((PASS * 2))
    for W in 1 4 8 16; do
        PIN="$(pin_for_width "$W")"
        MHZ_B="$(read_mean_mhz)"
        T0="$(date +%s)"
        taskset -c "$PIN" "$BIN" run \
            --threads "$W" \
            --corpus-dir "$CORPUS" \
            --width-capture "$WIDTH_CAPTURE" \
            --dtype "$DTYPES" \
            --rows "$ROWS" \
            --rotate-rows "$ROT" \
            --reps "$REPS" \
            --prime-ms "$PRIME_MS" \
            --regime grouped-evo2 \
            --csv "$RES/run-p${PASS}-w${W}.csv"
        T1="$(date +%s)"
        MHZ_A="$(read_mean_mhz)"
        GOV="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
        BST="$(cat /sys/devices/system/cpu/cpufreq/boost)"
        printf "%s\t%s\trun\tp%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
            "$CPUEINSUM_REV" "$JOB" "$PASS" "$W" "$PIN" "$HOST" "$NPROC" "$GOV" "$BST" "$MHZ_B" "$MHZ_A" "$((T1 - T0))" >> "$RES/row-telemetry.tsv"
    done
done

# 3. Export timed + verify CSVs to cpueinsum-replay-export/1 JSON.
"$BIN" export \
    --corpus-dir "$CORPUS" \
    --host-class evo2-zen5-16c-smt-off \
    --campaign-commit "$CPUEINSUM_REV" \
    --out "$RES/export-evo2.json" \
    "$RES"/run-p*.csv "$RES"/verify-w*.csv

# 4. Fit FITTED_ROWS and compute >10% regret tables.
VENDOR="$(awk -F': ' '/^vendor_id/{print $2; exit}' /proc/cpuinfo)"
FAMILY="$(awk -F': ' '/^cpu family/{print $2; exit}' /proc/cpuinfo)"
MODEL="$(awk -F': ' '/^model[[:space:]]*:/{print $2; exit}' /proc/cpuinfo)"
NOMINAL_MHZ="$(python3 -c 'print(int(round(int(open("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq").read().strip()) / 1000.0)))')"

python3 "$FIT_PY" \
    --vendor "$VENDOR" \
    --family "$FAMILY" \
    --model "$MODEL" \
    --cpus "$NPROC" \
    --host-mhz "$NOMINAL_MHZ" \
    --nproc "$NPROC" \
    --default-width "$NPROC" \
    --emit-rust \
    "$RES/export-evo2.json" | tee "$RES/fit-routes-output.txt"

bash "$ROOT/scripts/host_guard.sh" post "$RES/guard-post.json"

python3 - "$ROOT" "$RES" "$CPUEINSUM_REV" "$CORPUS_REV" "$JOB" "$REPS" "$PRIME_MS" <<'PY'
import json, pathlib, subprocess, sys
root, res, ce_rev, corpus_rev, job, reps, prime_ms = sys.argv[1:]
root = pathlib.Path(root)
res = pathlib.Path(res)
meta = {
    "issue": "tensor4all/cpueinsum-rs#131",
    "slurm_job_id": job,
    "cpueinsum_commit": ce_rev,
    "symtn_gemm_trace_commit": corpus_rev,
    "rustc": subprocess.check_output(["rustc", "-V"], text=True).strip(),
    "binary_sha256": subprocess.check_output(
        ["sha256sum", str(root / "target-cpueinsum/release/cpueinsum-replay")], text=True
    ).split()[0],
    "export_sha256": subprocess.check_output(
        ["sha256sum", str(res / "export-evo2.json")], text=True
    ).split()[0],
    "host_class": "evo2-zen5-16c-smt-off",
    "widths": [1, 4, 8, 16],
    "dtypes": ["float64", "complex128"],
    "rows": ["per_job", "fused", "strided_runs", "auto"],
    "aa_passes": 2,
    "reps": int(reps),
    "prime_ms": int(prime_ms),
    "guard_pre": json.loads((res / "guard-pre.json").read_text()),
    "guard_post": json.loads((res / "guard-post.json").read_text()),
}
(res / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
print("Wrote", res / "meta.json")
PY
echo "=== DONE cpueinsum-131 FITTED_ROWS ==="
