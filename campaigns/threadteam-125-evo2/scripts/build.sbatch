#!/usr/bin/env bash
#SBATCH -p perf
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --exclusive
#SBATCH -t 00:30:00
#SBATCH -J p170-build
#SBATCH -o /home/shinaoka/work/p170.1-evo2-2026-12-29/logs/build-%j.log
set -euo pipefail

export PATH="$HOME/.cargo/bin:$PATH"
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS FBENCH_TARGET_CPU FBENCH_TARGET_FEATURES
export RUSTC_WRAPPER=""

ROOT="$HOME/work/p170.1-evo2-2026-12-29"
export CARGO_BUILD_JOBS="$(nproc)"
mkdir -p "$ROOT/logs" "$ROOT/results"

TT_REV="$(git -C "$ROOT/repos/threadteam-rs" rev-parse HEAD)"
CE_REV="$(git -C "$ROOT/repos/cpueinsum-rs" rev-parse HEAD)"
CORPUS_REV="$(git -C "$ROOT/repos/symtn-gemm-trace" rev-parse HEAD)"
RUSTC_V="$(rustc -V)"
echo "host=$(hostname) nproc=$(nproc) job=${SLURM_JOB_ID:-local} rustc=$RUSTC_V"
echo "threadteam-rs=$TT_REV"
echo "cpueinsum-rs=$CE_REV"
echo "symtn-gemm-trace=$CORPUS_REV"

# 1. Verify symtn-gemm-trace capture SHA-256 digests against corpus README.
CORPUS="$ROOT/repos/symtn-gemm-trace/gemm-trace-corpus"
for f in "$CORPUS"/*.jsonl.gz; do
    want="$(sed -n "s/^| \`$(basename "$f")\` |.*| \`\([0-9a-f]\{64\}\)\` |$/\1/p" "$CORPUS/README.md")"
    got="$(sha256sum "$f" | cut -c1-64)"
    if [[ -z "$want" || "$want" != "$got" ]]; then
        echo "ERROR: $f sha256=$got expected=${want:-none}" >&2
        exit 1
    fi
done
echo "symtn-gemm-trace digests verified OK"

# 2. Build threadteam-125-bench (release).
CARGO_TARGET_DIR="$ROOT/target-threadteam" cargo build \
    --manifest-path "$ROOT/threadteam-bench/Cargo.toml" \
    --release --bin threadteam-125-bench

# 3. Build cpueinsum-replay (release).
CARGO_TARGET_DIR="$ROOT/target-cpueinsum" cargo build \
    --manifest-path "$ROOT/repos/cpueinsum-rs/Cargo.toml" \
    --locked --release --bin cpueinsum-replay

TT_BIN="$ROOT/target-threadteam/release/threadteam-125-bench"
CE_BIN="$ROOT/target-cpueinsum/release/cpueinsum-replay"
TT_SHA="$(sha256sum "$TT_BIN" | awk '{print $1}')"
CE_SHA="$(sha256sum "$CE_BIN" | awk '{print $1}')"
echo "threadteam-125-bench sha256=$TT_SHA"
echo "cpueinsum-replay sha256=$CE_SHA"

echo "=== threadteam-125-bench verify ==="
for mode in shared exclusive; do
    for slots in 1 2 8; do
        "$TT_BIN" --mode "$mode" --slots "$slots" --verify-only
    done
done

echo "=== cpueinsum-replay info ==="
"$CE_BIN" info --threads 16
echo "=== /proc/cpuinfo vendor/family/model ==="
grep -E '^(vendor_id|cpu family|model|model name)' /proc/cpuinfo | head -n 4

python3 - "$ROOT" "$TT_REV" "$CE_REV" "$CORPUS_REV" "$RUSTC_V" "$TT_SHA" "$CE_SHA" <<'PY'
import json, os, pathlib, socket, sys
root, tt, ce, corpus, rustc_v, tt_sha, ce_sha = sys.argv[1:]
def read(p):
    try:
        return open(p).read().strip()
    except Exception:
        return None
doc = {
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "host": socket.gethostname(),
    "nproc": os.cpu_count(),
    "threadteam_commit": tt,
    "cpueinsum_commit": ce,
    "symtn_gemm_trace_commit": corpus,
    "rustc": rustc_v,
    "threadteam_binary_sha256": tt_sha,
    "cpueinsum_binary_sha256": ce_sha,
    "governor": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
    "boost": read("/sys/devices/system/cpu/cpufreq/boost"),
    "cpuinfo_max_mhz": (float(read("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq")) / 1000.0
                        if read("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq") else None),
}
(pathlib.Path(root) / "results/build-info.json").write_text(json.dumps(doc, indent=2) + "\n")
print(json.dumps(doc, indent=2))
PY
echo "=== BUILD COMPLETE ==="
