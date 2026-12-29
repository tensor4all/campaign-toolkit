#!/usr/bin/env bash
#SBATCH -p perf
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --exclusive
#SBATCH -t 00:10:00
#SBATCH -J p170-dryrun
#SBATCH -o /home/shinaoka/work/p170.1-evo2-2026-12-29/logs/dryrun-%j.log
set -euo pipefail

ROOT="$HOME/work/p170.1-evo2-2026-12-29"
DRY="$ROOT/dry-runs"
mkdir -p "$DRY"

export PATH="$HOME/.cargo/bin:$PATH"
unset RAYON_NUM_THREADS OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS VECLIB_MAXIMUM_THREADS
export CELL_NPROC="$(nproc)"

bash "$ROOT/scripts/host_guard.sh" pre "$DRY/guard-dry.json"

# 1. Dry-run threadteam shared and exclusive cells (1 pass, 2 reps, 50 ms prime).
TT_BIN="$ROOT/target-threadteam/release/threadteam-125-bench"
TT_REV="$(git -C "$ROOT/repos/threadteam-rs" rev-parse HEAD)"
JOB="${SLURM_JOB_ID:-local}"
rm -f "$DRY/tt-shared-dry.csv" "$DRY/tt-exclusive-dry.csv"
for MODE in shared exclusive; do
    for SLOTS in 1 2 8; do
        case "$SLOTS" in 1) PIN="0" ;; 2) PIN="0-1" ;; 8) PIN="0-7" ;; esac
        taskset -c "$PIN" "$TT_BIN" --mode "$MODE" --slots "$SLOTS" --pass-label dry \
            --reps 2 --prime-ms 50 --target-sample-ms 1 --pinned-cpus "$PIN" \
            --commit "$TT_REV" --job-id "$JOB" --csv "$DRY/tt-${MODE}-dry.csv"
    done
    echo "DRYRUN_PASS: threadteam-$MODE"
done

# 2. Dry-run cpueinsum-replay cell: 4 f64 + 4 c64 families per capture.
CE_BIN="$ROOT/target-cpueinsum/release/cpueinsum-replay"
CORPUS="$ROOT/repos/symtn-gemm-trace/gemm-trace-corpus"
FIT_PY="$ROOT/repos/cpueinsum-rs/benchmarks/issue80/fit_routes.py"
WC="1=itebd-heff-c96fb0c9-t4-x86_64,4=itebd-heff-c96fb0c9-t4-x86_64,8=itebd-heff-c96fb0c9-t4-x86_64,16=itebd-heff-c853d94f-t96-x86_64"
CPUEINSUM_REV="$(git -C "$ROOT/repos/cpueinsum-rs" rev-parse HEAD)"

FAMS_T4="$(python3 -c '
import gzip, json, sys
p = sys.argv[1]
stem = "itebd-heff-c96fb0c9-t4-x86_64"
f64, c64 = [], []
idx = 0
with gzip.open(p, "rt") as fh:
    for line in fh:
        rec = json.loads(line)
        if rec.get("kind") != "call": continue
        fam = f"{stem}:r{idx:03d}"
        if rec["dtype"] == "F64" and len(f64) < 4: f64.append(fam)
        elif rec["dtype"] == "C64" and len(c64) < 4: c64.append(fam)
        idx += 1
print(",".join(f64 + c64))
' "$CORPUS/itebd-heff-c96fb0c9-t4-x86_64.jsonl.gz")"

FAMS_T96="$(python3 -c '
import gzip, json, sys
p = sys.argv[1]
stem = "itebd-heff-c853d94f-t96-x86_64"
f64, c64 = [], []
idx = 0
with gzip.open(p, "rt") as fh:
    for line in fh:
        rec = json.loads(line)
        if rec.get("kind") != "call": continue
        fam = f"{stem}:r{idx:03d}"
        if rec["dtype"] == "F64" and len(f64) < 4: f64.append(fam)
        elif rec["dtype"] == "C64" and len(c64) < 4: c64.append(fam)
        idx += 1
print(",".join(f64 + c64))
' "$CORPUS/itebd-heff-c853d94f-t96-x86_64.jsonl.gz")"

rm -f "$DRY"/ce-verify-w*.csv "$DRY"/ce-run-w*.csv "$DRY/ce-export-dry.json"
for W in 1 4 8 16; do
    case "$W" in 1) PIN="0"; FAMS="$FAMS_T4" ;; 4) PIN="0-3"; FAMS="$FAMS_T4" ;; 8) PIN="0-7"; FAMS="$FAMS_T4" ;; 16) PIN="0-15"; FAMS="$FAMS_T96" ;; esac
    T0="$(date +%s)"
    taskset -c "$PIN" "$CE_BIN" verify --threads "$W" --corpus-dir "$CORPUS" --width-capture "$WC" --family "$FAMS" --dtype float64,complex128 --rows per_job,fused,strided_runs,auto --census-csv "$DRY/ce-verify-w${W}.csv"
    T1="$(date +%s)"
    taskset -c "$PIN" "$CE_BIN" run --threads "$W" --corpus-dir "$CORPUS" --width-capture "$WC" --family "$FAMS" --dtype float64,complex128 --rows per_job,fused,strided_runs,auto --reps 5 --prime-ms 250 --regime grouped-evo2 --csv "$DRY/ce-run-w${W}.csv"
    T2="$(date +%s)"
    echo "DRY_CE_TIMING width=${W} n_fam=8 verify_s=$((T1-T0)) run_s=$((T2-T1))"
done

"$CE_BIN" export --corpus-dir "$CORPUS" --host-class evo2-zen5-16c-smt-off --campaign-commit "$CPUEINSUM_REV" --out "$DRY/ce-export-dry.json" "$DRY"/ce-run-w*.csv "$DRY"/ce-verify-w*.csv
VENDOR="$(awk -F': ' '/^vendor_id/{print $2; exit}' /proc/cpuinfo)"
FAMILY="$(awk -F': ' '/^cpu family/{print $2; exit}' /proc/cpuinfo)"
MODEL="$(awk -F': ' '/^model[[:space:]]*:/{print $2; exit}' /proc/cpuinfo)"
NOMINAL_MHZ="$(python3 -c 'print(int(round(int(open("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq").read().strip()) / 1000.0)))')"
python3 "$FIT_PY" --vendor "$VENDOR" --family "$FAMILY" --model "$MODEL" --cpus "$CELL_NPROC" --host-mhz "$NOMINAL_MHZ" --nproc "$CELL_NPROC" --default-width "$CELL_NPROC" --emit-rust "$DRY/ce-export-dry.json" > "$DRY/ce-fit-dry.txt"
head -n 30 "$DRY/ce-fit-dry.txt"
bash "$ROOT/scripts/host_guard.sh" post "$DRY/guard-post.json"
echo "DRYRUN_PASS: cpueinsum-131-fitted"
