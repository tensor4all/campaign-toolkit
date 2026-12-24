#!/usr/bin/env bash
#SBATCH --job-name=p256.1-3arm
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --exclusive
#SBATCH --time=00:30:00
set -euo pipefail
rev=12041f055d141ee2588424058a159351db04cebf
harness=61ce76a3ffd5dcc6784b2479ccccb818340bac79
fork=7b9ad9af145a9ee61eff22def10fdc9453562398
upstream=17928d9904c684c6a848aaeaa327a22a79a21bcd
printf '%s\n' "$rev"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH" CARGO_BUILD_JOBS=4 PYTHONUNBUFFERED=1
w="$PWD/$SLURM_JOB_ID"
mkdir "$w"
cd "$w"
git clone -q --branch feat/rehearse-measured-not-accepted https://github.com/tensor4all/campaign-toolkit.git toolkit
git -C toolkit checkout -q --detach "$rev"
git clone -q "$HOME/work/colmat-benchmark" harness
git -C harness checkout -q --detach "$harness"
git clone -q "$HOME/work/colmat-evo2-p213.5/extern/colmat" fork
git -C fork checkout -q --detach "$fork"
git clone -q "$HOME/work/colmat-evo2-p213.5/extern/upstream-faer" upstream
git -C upstream checkout -q --detach "$upstream"
export PYTHONPATH="$w/toolkit"
py="$HOME/work/colmat-evo2-p213.5/venv/bin/python"
cd harness
source scripts/evo2/common.sh
evo2_check_slurm_and_partition perf ""
observer=$(< /sys/devices/system/cpu/cpu8/cache/index3/shared_cpu_list)
node=$(hostname)
cpus=$(nproc)
for arm in openblas mkl aocl; do
    evo2_check_power_state / before
    taskset -c "$observer" bash -c 'source scripts/evo2/common.sh; evo2_idle_gate "$PWD" "$(evo2_read_allocated_cpus /)" "$1"' _ "$py"
    mhz=$(( $(< /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq) / 1000 ))
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$rev" "$arm" "$SLURM_JOB_ID" "$node" "$mhz" "$cpus" "$(date -Is)" | tee -a "$w/arm-start.tsv"
    rc=0
    taskset -c "$observer" "$py" scripts/record_run.py evo2-zen5-16c-smt-off colmat-kernels \
        --checkout "$w/fork" --upstream "$w/upstream" --vendor "$arm" --job-arms openblas,mkl,aocl \
        --regimes gemm-small --families gemm --shapes 64x64x64 --dtypes f64 --threads 1 \
        --label "p256.1-$arm-$SLURM_JOB_ID" --job-id "$SLURM_JOB_ID" --no-publish 2>&1 | tee "$w/$arm.log" || rc=$?
    printf '%s\t%s\t%s\t%s\n' "$rev" "$arm" "$rc" "$(date -Is)" | tee -a "$w/arm-exit.tsv"
    evo2_check_power_state / after
    if (( rc != 0 )); then exit "$rc"; fi
done
