#!/usr/bin/env bash
# E8.0: inventory of one H100 server and the one-server reference AllReduce.
# Submit from the plan directory:  sbatch slurm/e8_0_probe_node.sbatch
# Check first:                    sbatch --test-only slurm/e8_0_probe_node.sbatch
# Inventory runs on the host; GPU work runs in the Apptainer image (setup/env.sh).
#SBATCH --job-name=e8_0_probe
#SBATCH --partition=alpha
#SBATCH --account=co_jlin4_agenticllm
#SBATCH --qos=test
#SBATCH --nodes=1
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:8
#SBATCH --exclusive
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=12
#SBATCH --time=00:40:00
#SBATCH --output=slurm-%x-%j.out
set -uo pipefail

# Slurm copies the batch script; find the plan directory from the submit directory.
cd "${SLURM_SUBMIT_DIR}"
# shellcheck disable=SC1091
source setup/env.sh || exit 1
CONTAINER_EXEC="$SETUP_DIR/container_exec.sh"
stageImageToNodes
trap removeStagedImage EXIT

RUN_DIR="$EXPERIMENT_DIR/results/$(date -u +%F)/e8_0_job${SLURM_JOB_ID}"
mkdir -p "$RUN_DIR"
echo "job=$SLURM_JOB_ID nodes=$SLURM_JOB_NODELIST image=$EVAL_IMAGE start_utc=$(date -u +%FT%TZ)" > "$RUN_DIR/session.txt"
cp "$EVAL_STATE/versions.txt" "$RUN_DIR/" 2>/dev/null

recordCommand() {
    # Run a read-only command and keep its output, even if it fails.
    local name="$1"
    shift
    { echo "\$ $*"; "$@"; echo "exit=$?"; } > "$RUN_DIR/$name.txt" 2>&1
}

# 1. Inventory on the host (read-only).
recordCommand nvidia_smi_q          nvidia-smi -q
recordCommand nvidia_smi_topo       nvidia-smi topo -m
recordCommand nvidia_smi_nvlink     nvidia-smi nvlink -s
recordCommand fabricmanager         systemctl is-active nvidia-fabricmanager
recordCommand ibstat                ibstat
recordCommand ibv_devinfo           ibv_devinfo -v
recordCommand lspci_nics            bash -c "lspci | grep -iE 'mellanox|infiniband|ethernet'"
recordCommand kernel_modules        bash -c "lsmod | grep -E 'nvidia|ib_|mlx|peermem'"
recordCommand numa                  numactl -H
recordCommand host_packages         bash -c "dpkg -l | grep -E 'libnccl|nvidia-driver|fabricmanager|doca|mlnx|perftest'"
recordCommand perftest_cuda         bash -c "ib_write_bw --help 2>&1 | grep -i cuda"
recordCommand apptainer_on_node     bash -c "command -v apptainer; ls /cm/shared/apps/apptainer; df -h /tmp"

# 2. Multimem works in the image? PyTorch symmetric memory with multicast, 8 GPUs.
srun --ntasks=1 --cpus-per-task=96 bash "$CONTAINER_EXEC" \
    torchrun --standalone --nproc-per-node 8 \
    "$EXPERIMENT_DIR/../environment_check/symm_mem_check.py" \
    > "$RUN_DIR/symm_mem_check.txt" 2>&1

# 3. Does the image's MPI start under srun with Slurm's PMIx? Small run, 8 ranks.
srun --mpi=pmix --ntasks=8 --cpu-bind=cores bash "$CONTAINER_EXEC" \
    all_reduce_perf -b 1M -e 1M -n 5 -w 1 -g 1 \
    > "$RUN_DIR/launch_check_pmix.txt" 2>&1
LAUNCH_OK=$?
echo "pmix_launch_exit=$LAUNCH_OK" >> "$RUN_DIR/session.txt"

# 4. One-server AllReduce reference, comparable with the series' 276.2 (symmetric
#    memory) and 207.7 (Ring) GB/s. One rank per GPU if PMIx launch works,
#    otherwise one process driving 8 GPUs (no symmetric-memory arm then).
NCCL_TEST_ARGS=(-b 1G -e 1G -f 2 -n 20 -w 5 -c 1)
runAllReduce() {
    local label="$1"
    shift
    local algo_env=(-u NCCL_ALGO)
    if [ -n "$1" ]; then algo_env=(NCCL_ALGO="$1"); fi
    shift
    local out="$RUN_DIR/allreduce_${label}.txt"
    if [ "$LAUNCH_OK" -eq 0 ]; then
        env "${algo_env[@]}" NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,TUNING \
            srun --mpi=pmix --ntasks=8 --cpu-bind=cores bash "$CONTAINER_EXEC" \
            all_reduce_perf "${NCCL_TEST_ARGS[@]}" -g 1 "$@" > "$out" 2>&1
    else
        env "${algo_env[@]}" NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,TUNING \
            srun --ntasks=1 --cpus-per-task=96 bash "$CONTAINER_EXEC" \
            all_reduce_perf "${NCCL_TEST_ARGS[@]}" -g 8 "$@" > "$out" 2>&1
    fi
}
runAllReduce ring      Ring
runAllReduce nvls      NVLS
runAllReduce default   ""
if [ "$LAUNCH_OK" -eq 0 ]; then
    # Symmetric-memory kernels need the buffers registered as a window (-R 2).
    runAllReduce symmetric "" -R 2
fi

# 5. MSCCL++ end to end: its own two-shot AllReduce plan (switch channel over 8 GPUs) through
#    the executor, with a correctness pass, and NVLink/NIC counters around the run.
#    Executions = n_iters x (2 + n_graph_iters): correctness, warm-up, timed launches.
MSCCLPP_SRC="$EVAL_MSCCLPP_SRC"
N_ITERS=10
N_GRAPH_ITERS=20
PAYLOAD=1G
srun --ntasks=1 --cpus-per-task=4 bash "$CONTAINER_EXEC" python \
    "$MSCCLPP_SRC/python/mscclpp/language/tests/single_node/allreduce_nvls_zero_copy.py" \
    --name allreduce_nvls --num_gpus 8 > "$RUN_DIR/plan_allreduce_nvls.json" 2> "$RUN_DIR/plan_allreduce_nvls.err"
COUNTERS="$SETUP_DIR/counters.sh"
srun --ntasks-per-node=1 --ntasks=1 --cpus-per-task=1 bash "$COUNTERS" "$RUN_DIR/counters" mscclpp_nvls_before
srun --mpi=pmix --ntasks=8 --cpu-bind=cores bash "$CONTAINER_EXEC" python \
    "$MSCCLPP_SRC/python/test/executor_test.py" -path "$RUN_DIR/plan_allreduce_nvls.json" \
    --size "$PAYLOAD" --in_place --dtype float16 --n_iters "$N_ITERS" --n_graph_iters "$N_GRAPH_ITERS" \
    > "$RUN_DIR/mscclpp_allreduce_nvls.txt" 2>&1
echo "mscclpp_nvls_exit=$? n_iters=$N_ITERS n_graph_iters=$N_GRAPH_ITERS payload=$PAYLOAD" >> "$RUN_DIR/session.txt"
srun --ntasks-per-node=1 --ntasks=1 --cpus-per-task=1 bash "$COUNTERS" "$RUN_DIR/counters" mscclpp_nvls_after

echo "end_utc=$(date -u +%FT%TZ)" >> "$RUN_DIR/session.txt"
echo "Results in $RUN_DIR"
