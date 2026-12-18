#!/usr/bin/env bash
# E8.3: NCCL's AllReduce algorithms on m H100 servers.
# Runs in the Apptainer image (setup/env.sh). Submit from the plan directory, one job per m:
#   sbatch --nodes=2 slurm/e8_3_nccl_baselines.sbatch
#   sbatch --nodes=4 slurm/e8_3_nccl_baselines.sbatch
#SBATCH --job-name=e8_3_nccl
#SBATCH --partition=alpha
#SBATCH --account=co_jlin4_agenticllm
#SBATCH --qos=test
#SBATCH --nodes=2
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:8
#SBATCH --exclusive
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=12
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
set -uo pipefail

cd "${SLURM_SUBMIT_DIR}"
# shellcheck disable=SC1091
source setup/env.sh || exit 1
stageImageToNodes
trap removeStagedImage EXIT

SERVERS="$SLURM_JOB_NUM_NODES"
RUN_DIR="$EXPERIMENT_DIR/results/$(date -u +%F)/e8_3_m${SERVERS}_job${SLURM_JOB_ID}"
mkdir -p "$RUN_DIR"
echo "job=$SLURM_JOB_ID servers=$SERVERS nodes=$SLURM_JOB_NODELIST start_utc=$(date -u +%FT%TZ)" > "$RUN_DIR/session.txt"
cp "$EVAL_STATE/versions.txt" "$RUN_DIR/" 2>/dev/null

REPEATS=3
NCCL_TEST_ARGS=(-b 64M -e 4G -f 2 -n 20 -w 5 -g 1 -c 0)
# label:NCCL_ALGO:extra nccl-tests flags. An empty NCCL_ALGO lets NCCL choose.
ARMS=(
    "ring:Ring:"
    "tree:Tree:"
    "nvls:NVLS:"
    "nvlstree:NVLSTree:"
    "default::"
    "default_symmetric::-R 2"
)

runArm() {
    local repeat="$1" arm="$2"
    local label algo extra
    IFS=: read -r label algo extra <<< "$arm"
    local out="$RUN_DIR/r${repeat}_${label}.txt"
    local algo_env=(-u NCCL_ALGO)
    if [ -n "$algo" ]; then algo_env=(NCCL_ALGO="$algo"); fi
    # shellcheck disable=SC2086
    env "${algo_env[@]}" NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,TUNING,NET \
        NCCL_TOPO_DUMP_FILE="$RUN_DIR/nccl_topo_${label}.xml" \
        srun --mpi=pmix --ntasks=$((SERVERS * 8)) --ntasks-per-node=8 --cpu-bind=cores \
        bash "$SETUP_DIR/container_exec.sh" all_reduce_perf "${NCCL_TEST_ARGS[@]}" $extra > "$out" 2>&1
    echo "repeat=$repeat arm=$label exit=$? utc=$(date -u +%FT%TZ)" >> "$RUN_DIR/session.txt"
}

# Rotate the order of the arms across repeats.
for repeat in $(seq 1 "$REPEATS"); do
    shift_by=$(( (repeat - 1) % ${#ARMS[@]} ))
    for index in $(seq 0 $(( ${#ARMS[@]} - 1 ))); do
        runArm "$repeat" "${ARMS[$(( (index + shift_by) % ${#ARMS[@]} ))]}"
    done
done

echo "end_utc=$(date -u +%FT%TZ)" >> "$RUN_DIR/session.txt"
echo "Results in $RUN_DIR"
