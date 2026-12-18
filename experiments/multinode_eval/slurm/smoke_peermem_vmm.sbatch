#!/usr/bin/env bash
# Can MSCCL++ use GPUDirect RDMA through nvidia_peermem on multicast-capable (cuMem) memory, once
# that memory is created with allocFlags.gpuDirectRDMACapable? Alpha's H100 servers have no
# DMA-BUF (proprietary kernel module), so this is the only way for one buffer to serve both
# multimem and the NIC. Needs third_party/mscclpp built from branch multimem-synthesis. Checks, in order:
#   1. per node: GPU attributes, including GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED;
#   2. plans/hier_allreduce_nvls_port.py: two-server hierarchical AllReduce where the NIC reads
#      and writes buffers bound to a multicast object, with executor_test.py's element check;
#   3. MSCCL++ two-server SendRecv and AllGather plans (both failed before: jobs 275318, 275365).
# Functional test only: the servers' other GPUs and NICs may be in use by other jobs.
#   sbatch slurm/smoke_peermem_vmm.sbatch
#SBATCH --job-name=e8_peermem_vmm
#SBATCH --partition=alpha
#SBATCH --account=co_jlin4_agenticllm
#SBATCH --qos=test
#SBATCH --nodes=2
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=00:25:00
#SBATCH --output=slurm-%x-%j.out
set -uo pipefail

cd "${SLURM_SUBMIT_DIR}"
# shellcheck disable=SC1091
source setup/env.sh || exit 1
CONTAINER_EXEC="$SETUP_DIR/container_exec.sh"
GPUS_PER_NODE="$SLURM_NTASKS_PER_NODE"
NODES="$SLURM_JOB_NUM_NODES"
RANKS=$((GPUS_PER_NODE * NODES))
LANGUAGE_TESTS="$EVAL_MSCCLPP_SRC/python/mscclpp/language/tests"
EXECUTOR_TEST="$EVAL_MSCCLPP_SRC/python/test/executor_test.py"

RUN_DIR="$EXPERIMENT_DIR/results/smoke/job${SLURM_JOB_ID}"
mkdir -p "$RUN_DIR"
{
    echo "job=$SLURM_JOB_ID nodes=$SLURM_JOB_NODELIST gpus_per_node=$GPUS_PER_NODE start_utc=$(date -u +%FT%TZ)"
    echo "mscclpp=$(git -C "$EVAL_MSCCLPP_SRC" describe --all --long --dirty) commit=$(git -C "$EVAL_MSCCLPP_SRC" rev-parse HEAD) branch=$(git -C "$EVAL_MSCCLPP_SRC" branch --show-current)"
} > "$RUN_DIR/session.txt"
# Record the MSCCL++ commit (session.txt) and any uncommitted change (empty when the tree is clean).
git -C "$EVAL_MSCCLPP_SRC" diff > "$RUN_DIR/mscclpp_patch.diff"
cp "$EVAL_STATE/versions.txt" "$RUN_DIR/" 2>/dev/null
logStep() {
    echo "$1 exit=$2 utc=$(date -u +%FT%TZ)" >> "$RUN_DIR/session.txt"
}
onePerNode() {
    srun --ntasks-per-node=1 --ntasks="$NODES" --cpus-per-task=2 "$@"
}
makePlan() {
    local label="$1"
    shift
    srun --ntasks=1 --cpus-per-task=2 bash "$CONTAINER_EXEC" python "$@" \
        > "$RUN_DIR/plan_${label}.json" 2> "$RUN_DIR/plan_${label}.err"
    logStep "plan_${label}" $?
}
# Each run gets RUN_LIMIT_S seconds; then SIGABRT makes Python's faulthandler print every thread's
# stack (job 276331 hung after the run had finished and printed its result).
RUN_LIMIT_S=180
runPlan() {
    local label="$1"
    local size="$2"
    MSCCLPP_LOG_LEVEL=INFO MSCCLPP_LOG_SUBSYS=NET PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1 \
        srun --mpi=pmix --ntasks="$RANKS" bash "$CONTAINER_EXEC" \
        timeout --signal=ABRT --kill-after=20 "$RUN_LIMIT_S" python "$EXECUTOR_TEST" \
        -path "$RUN_DIR/plan_${label}.json" --size "$size" --in_place --dtype float16 \
        --n_iters 5 --n_graph_iters 5 > "$RUN_DIR/mscclpp_${label}_${size}.txt" 2>&1
    logStep "mscclpp_${label}_${size}" $?
}

# 1. GPU attributes on each node.
onePerNode bash "$CONTAINER_EXEC" python "$EXPERIMENT_DIR/probe_rdma.py" > "$RUN_DIR/probe_rdma.json" 2>&1
logStep probe_rdma $?

# 2. Multimem + NIC on the same buffers.
makePlan hier_allreduce "$EXPERIMENT_DIR/plans/hier_allreduce_nvls_port.py" --name hier_allreduce \
    --gpus_per_node "$GPUS_PER_NODE"
runPlan hier_allreduce 1M
runPlan hier_allreduce 256M

# 3. Stock MSCCL++ two-server plans that failed without the patch.
makePlan sendrecv_2nodes "$LANGUAGE_TESTS/multi_node/send_recv.py" --name sendrecv_2nodes \
    --nnodes "$NODES" --gpus_per_node "$GPUS_PER_NODE"
runPlan sendrecv_2nodes 64M
makePlan allgather_2nodes "$LANGUAGE_TESTS/multi_node/allgather.py" --name allgather_2nodes \
    --gpus_per_node "$GPUS_PER_NODE"
runPlan allgather_2nodes 64M


echo "end_utc=$(date -u +%FT%TZ)" >> "$RUN_DIR/session.txt"
