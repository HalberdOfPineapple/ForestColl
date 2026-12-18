#!/usr/bin/env bash
# Functional smoke test of the RDMA path across two servers (no timing is kept: GPUs, NVSwitch
# and NICs may be shared with other jobs). Checks, in order:
#   1. per node: kernel module type, nvidia_peermem, GPU DMA-BUF and multicast attributes,
#      ibv_reg_dmabuf_mr in the image's libibverbs (probe_rdma.py);
#   2. NCCL AllReduce across the two servers (its network path is in the NCCL_DEBUG output);
#   3. MSCCL++ executor with its two-server AllGather plan (port channels over the NICs plus
#      memory channels over NVLink), with an element-by-element check;
#   4. MSCCL++ executor with its two-server point-to-point plan.
# Submit from the plan directory, e.g. 4 H200 GPUs (sm_90 like H100) on each of 2 servers:
#   sbatch slurm/smoke_two_nodes.sbatch
#SBATCH --job-name=e8_smoke2
#SBATCH --partition=alpha
#SBATCH --account=co_jlin4_agenticllm
#SBATCH --qos=test
#SBATCH --nodes=2
#SBATCH --gres=gpu:nvidia_h200:4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=00:30:00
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
echo "job=$SLURM_JOB_ID nodes=$SLURM_JOB_NODELIST gpus_per_node=$GPUS_PER_NODE start_utc=$(date -u +%FT%TZ)" > "$RUN_DIR/session.txt"
cp "$EVAL_STATE/versions.txt" "$RUN_DIR/" 2>/dev/null
logStep() {
    echo "$1 exit=$2 utc=$(date -u +%FT%TZ)" >> "$RUN_DIR/session.txt"
}
onePerNode() {
    srun --ntasks-per-node=1 --ntasks="$NODES" --cpus-per-task=2 "$@"
}

# 1. What each node supports for GPU-to-NIC registration.
onePerNode bash -c 'echo "== $(hostname)"; ibstat 2>&1 | grep -E "^CA |State:|Rate:|Link layer" ; nvidia-smi topo -m' \
    > "$RUN_DIR/host_nics_topo.txt" 2>&1
onePerNode bash "$CONTAINER_EXEC" python "$EXPERIMENT_DIR/probe_rdma.py" > "$RUN_DIR/probe_rdma.json" 2>&1
logStep probe_rdma $?

# 2. NCCL across the two servers.
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET \
    srun --mpi=pmix --ntasks="$RANKS" bash "$CONTAINER_EXEC" \
    all_reduce_perf -b 64M -e 64M -n 5 -w 2 -g 1 -c 1 > "$RUN_DIR/nccl_allreduce_2nodes.txt" 2>&1
logStep nccl_allreduce_2nodes $?

# 3. MSCCL++ two-server AllGather plan (port channels + memory channels).
srun --ntasks=1 --cpus-per-task=2 bash "$CONTAINER_EXEC" python \
    "$LANGUAGE_TESTS/multi_node/allgather.py" --name allgather_2nodes --gpus_per_node "$GPUS_PER_NODE" \
    > "$RUN_DIR/plan_allgather_2nodes.json" 2> "$RUN_DIR/plan_allgather_2nodes.err"
logStep plan_allgather $?
MSCCLPP_DEBUG=INFO MSCCLPP_DEBUG_SUBSYS=NET \
    srun --mpi=pmix --ntasks="$RANKS" bash "$CONTAINER_EXEC" python "$EXECUTOR_TEST" \
    -path "$RUN_DIR/plan_allgather_2nodes.json" --size 64M --in_place --dtype float16 \
    --n_iters 5 --n_graph_iters 5 > "$RUN_DIR/mscclpp_allgather_2nodes.txt" 2>&1
logStep mscclpp_allgather_2nodes $?

# 4. MSCCL++ two-server send/recv plan.
srun --ntasks=1 --cpus-per-task=2 bash "$CONTAINER_EXEC" python \
    "$LANGUAGE_TESTS/multi_node/send_recv.py" --name sendrecv_2nodes --nnodes "$NODES" \
    --gpus_per_node "$GPUS_PER_NODE" > "$RUN_DIR/plan_sendrecv_2nodes.json" 2> "$RUN_DIR/plan_sendrecv_2nodes.err"
logStep plan_sendrecv $?
srun --mpi=pmix --ntasks="$RANKS" bash "$CONTAINER_EXEC" python "$EXECUTOR_TEST" \
    -path "$RUN_DIR/plan_sendrecv_2nodes.json" --size 64M --in_place --dtype float16 \
    --n_iters 5 --n_graph_iters 5 > "$RUN_DIR/mscclpp_sendrecv_2nodes.txt" 2>&1
logStep mscclpp_sendrecv_2nodes $?

echo "end_utc=$(date -u +%FT%TZ)" >> "$RUN_DIR/session.txt"
