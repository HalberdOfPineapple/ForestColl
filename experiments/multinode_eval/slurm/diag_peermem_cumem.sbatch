#!/usr/bin/env bash
# Can nvidia_peermem register cuMem-allocated GPU memory with the NICs on this cluster, where
# the GPUs report no DMA-BUF support (proprietary kernel module)?
#   1. NCCL across 2 servers with cuMem buffers forced on and DMA-BUF off;
#   2. MSCCL++ two-server plans with MSCCLPP_ALLOW_PEERMEM_CUMEM=1 (branch alpha-peermem-cumem
#      of ~/mscclpp), which tries ibv_reg_mr through peermem instead of refusing.
#SBATCH --job-name=e8_peermem
#SBATCH --partition=alpha
#SBATCH --account=co_jlin4_agenticllm
#SBATCH --qos=test
#SBATCH --nodes=2
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=00:20:00
#SBATCH --output=slurm-%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
# shellcheck disable=SC1091
source setup/env.sh || exit 1
CONTAINER_EXEC="$SETUP_DIR/container_exec.sh"
RANKS=$((SLURM_NTASKS_PER_NODE * SLURM_JOB_NUM_NODES))
RUN_DIR="$EXPERIMENT_DIR/results/smoke/job${SLURM_JOB_ID}"
PLAN_DIR="$EXPERIMENT_DIR/results/smoke/job275318"
mkdir -p "$RUN_DIR"
echo "job=$SLURM_JOB_ID nodes=$SLURM_JOB_NODELIST mscclpp=$(git -C "$EVAL_MSCCLPP_SRC" describe --all --dirty) start_utc=$(date -u +%FT%TZ)" > "$RUN_DIR/session.txt"

# 1. NCCL: cuMem buffers, no DMA-BUF, so GPUDirect must go through peermem.
NCCL_CUMEM_ENABLE=1 NCCL_DMABUF_ENABLE=0 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,ALLOC,REG \
    srun --mpi=pmix --ntasks="$RANKS" bash "$CONTAINER_EXEC" \
    all_reduce_perf -b 64M -e 64M -n 5 -w 2 -g 1 -c 1 > "$RUN_DIR/nccl_cumem_nodmabuf.txt" 2>&1
echo "nccl_cumem_nodmabuf exit=$?" >> "$RUN_DIR/session.txt"

# 2. MSCCL++ with the opt-in peermem path.
for plan in sendrecv_2nodes allgather_2nodes; do
    MSCCLPP_ALLOW_PEERMEM_CUMEM=1 MSCCLPP_LOG_LEVEL=INFO \
        srun --mpi=pmix --ntasks="$RANKS" bash "$CONTAINER_EXEC" python \
        "$EVAL_MSCCLPP_SRC/python/test/executor_test.py" -path "$PLAN_DIR/plan_${plan}.json" \
        --size 64M --in_place --dtype float16 --n_iters 5 --n_graph_iters 5 \
        > "$RUN_DIR/mscclpp_${plan}_peermem.txt" 2>&1
    echo "$plan exit=$?" >> "$RUN_DIR/session.txt"
done
echo "end_utc=$(date -u +%FT%TZ)" >> "$RUN_DIR/session.txt"
