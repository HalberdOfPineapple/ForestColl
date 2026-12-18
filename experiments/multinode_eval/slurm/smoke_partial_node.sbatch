#!/usr/bin/env bash
# Functional smoke test on part of one server (no timing is kept: the NVSwitch and the host
# are shared with other jobs). Checks that the image, MPI under srun, NCCL, PyTorch symmetric
# memory with multicast, and the MSCCL++ executor with a switch-channel (multimem) AllReduce
# plan all work, and that the counter snapshots can be read.
# Submit from the plan directory, e.g. on 4 H200 GPUs (sm_90 like H100):
#   sbatch --gres=gpu:nvidia_h200:4 slurm/smoke_partial_node.sbatch
#SBATCH --job-name=e8_smoke
#SBATCH --partition=alpha
#SBATCH --account=co_jlin4_agenticllm
#SBATCH --qos=test
#SBATCH --nodes=1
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
GPUS="$SLURM_NTASKS_PER_NODE"
MSCCLPP_SRC="$EVAL_MSCCLPP_SRC"

RUN_DIR="$EXPERIMENT_DIR/results/smoke/job${SLURM_JOB_ID}"
mkdir -p "$RUN_DIR"
echo "job=$SLURM_JOB_ID node=$SLURM_JOB_NODELIST gpus=$GPUS visible=${CUDA_VISIBLE_DEVICES:-?} start_utc=$(date -u +%FT%TZ)" > "$RUN_DIR/session.txt"
logStep() {
    echo "$1 exit=$2 utc=$(date -u +%FT%TZ)" >> "$RUN_DIR/session.txt"
}

nvidia-smi -q > "$RUN_DIR/nvidia_smi_q.txt" 2>&1
nvidia-smi topo -m > "$RUN_DIR/nvidia_smi_topo.txt" 2>&1
command -v apptainer > "$RUN_DIR/apptainer.txt" 2>&1

# 1. GPUs visible inside the image.
srun --ntasks=1 --cpus-per-task=2 bash "$CONTAINER_EXEC" nvidia-smi -L > "$RUN_DIR/in_image_gpus.txt" 2>&1
logStep in_image_gpus $?

# 2. PyTorch symmetric memory with multicast on these GPUs.
srun --ntasks=1 --cpus-per-task="$((GPUS * 4))" bash "$CONTAINER_EXEC" \
    torchrun --standalone --nproc-per-node "$GPUS" \
    "$EXPERIMENT_DIR/../environment_check/symm_mem_check.py" > "$RUN_DIR/symm_mem_check.txt" 2>&1
logStep symm_mem_check $?

# 3. MPI under srun with Slurm's PMIx, and NCCL in the image.
srun --mpi=pmix --ntasks="$GPUS" bash "$CONTAINER_EXEC" \
    all_reduce_perf -b 64M -e 64M -n 5 -w 2 -g 1 -c 1 > "$RUN_DIR/nccl_allreduce.txt" 2>&1
logStep nccl_allreduce_pmix $?

# 4. MSCCL++: generate its switch-channel AllReduce plan for these GPUs and run it through the
#    executor; executor_test.py checks every element and fails the run on a mismatch.
srun --ntasks=1 --cpus-per-task=2 bash "$CONTAINER_EXEC" python \
    "$MSCCLPP_SRC/python/mscclpp/language/tests/single_node/allreduce_nvls_zero_copy.py" \
    --name allreduce_nvls --num_gpus "$GPUS" > "$RUN_DIR/plan_allreduce_nvls.json" 2> "$RUN_DIR/plan_allreduce_nvls.err"
logStep mscclpp_plan $?
srun --ntasks-per-node=1 --ntasks=1 --cpus-per-task=1 bash "$SETUP_DIR/counters.sh" "$RUN_DIR/counters" before
srun --mpi=pmix --ntasks="$GPUS" bash "$CONTAINER_EXEC" python \
    "$MSCCLPP_SRC/python/test/executor_test.py" -path "$RUN_DIR/plan_allreduce_nvls.json" \
    --size 64M --in_place --dtype float16 --n_iters 5 --n_graph_iters 5 \
    > "$RUN_DIR/mscclpp_executor.txt" 2>&1
logStep mscclpp_executor $?
srun --ntasks-per-node=1 --ntasks=1 --cpus-per-task=1 bash "$SETUP_DIR/counters.sh" "$RUN_DIR/counters" after

echo "end_utc=$(date -u +%FT%TZ)" >> "$RUN_DIR/session.txt"
