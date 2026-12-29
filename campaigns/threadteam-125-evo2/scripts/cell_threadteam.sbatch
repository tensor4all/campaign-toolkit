#!/usr/bin/env bash
#SBATCH -p perf
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --exclusive
#SBATCH -t 00:20:00
#SBATCH -J p170-tt
#SBATCH -o /home/shinaoka/work/p170.1-evo2-2026-12-29/logs/tt-%j.log
set -euo pipefail

MODE="${1:?usage: cell_threadteam.sbatch shared|exclusive}"
ROOT="$HOME/work/p170.1-evo2-2026-12-29"
RES="$ROOT/results/threadteam-125-${MODE}"
BIN="$ROOT/target-threadteam/release/threadteam-125-bench"
mkdir -p "$RES"

export PATH="$HOME/.cargo/bin:$PATH"
unset RAYON_NUM_THREADS OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS VECLIB_MAXIMUM_THREADS
export CELL_NPROC="$(nproc)"

bash "$ROOT/scripts/host_guard.sh" pre "$RES/guard-pre.json"

CSV="$RES/threadteam-125-${MODE}.csv"
rm -f "$CSV"
TT_REV="$(git -C "$ROOT/repos/threadteam-rs" rev-parse HEAD)"
JOB="${SLURM_JOB_ID:-local}"

echo "=== threadteam-rs#125 cell: mode=${MODE} job=${JOB} host=$(hostname) nproc=${CELL_NPROC} ==="
echo "threadteam_commit=$TT_REV"
echo "rustc=$(rustc -V)"
echo "binary_sha256=$(sha256sum "$BIN" | awk '{print $1}')"

# A/A noise envelopes FIRST (aa0, aa1), then primary timed pass (meas), per slot count.
for SLOTS in 1 2 8; do
    case "$SLOTS" in
        1) PIN="0" ;;
        2) PIN="0-1" ;;
        8) PIN="0-7" ;;
    esac
    for PASS in aa0 aa1 meas; do
        taskset -c "$PIN" "$BIN" \
            --mode "$MODE" \
            --slots "$SLOTS" \
            --pass-label "$PASS" \
            --reps 9 \
            --prime-ms 250 \
            --target-sample-ms 2 \
            --pinned-cpus "$PIN" \
            --commit "$TT_REV" \
            --job-id "$JOB" \
            --csv "$CSV"
    done
done

bash "$ROOT/scripts/host_guard.sh" post "$RES/guard-post.json"

python3 - "$ROOT" "$MODE" "$TT_REV" "$JOB" <<'PY'
import json, os, pathlib, subprocess, sys
root, mode, tt_rev, job = sys.argv[1:]
root = pathlib.Path(root)
res = root / "results" / f"threadteam-125-{mode}"
meta = {
    "issue": "tensor4all/threadteam-rs#125",
    "mode": mode,
    "slurm_job_id": job,
    "threadteam_commit": tt_rev,
    "rustc": subprocess.check_output(["rustc", "-V"], text=True).strip(),
    "binary_sha256": subprocess.check_output(
        ["sha256sum", str(root / "target-threadteam/release/threadteam-125-bench")], text=True
    ).split()[0],
    "guard_pre": json.loads((res / "guard-pre.json").read_text()),
    "guard_post": json.loads((res / "guard-post.json").read_text()),
    "csv": str(res / f"threadteam-125-{mode}.csv"),
}
(res / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
print("Wrote", res / "meta.json")
PY
echo "=== DONE threadteam-125 ${MODE} ==="
