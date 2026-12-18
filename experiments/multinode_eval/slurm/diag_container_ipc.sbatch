#!/usr/bin/env bash
# Diagnose why MSCCL++ fails across Apptainer instances: shared /tmp and /proc between the
# instances of one node, the GPUs' DMA-BUF attribute, and MSCCL++'s own debug log.
#SBATCH --job-name=e8_diag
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
SMOKE_DIR="$EXPERIMENT_DIR/results/smoke/${PLAN_JOB:-job275318}"
mkdir -p "$RUN_DIR"
echo "job=$SLURM_JOB_ID nodes=$SLURM_JOB_NODELIST start_utc=$(date -u +%FT%TZ)" > "$RUN_DIR/session.txt"

# 1. Two instances on one node: does each see the other's /tmp file and /proc entry?
TAG="diag_$SLURM_JOB_ID"
srun --nodes=1 --ntasks=2 --ntasks-per-node=2 --cpus-per-task=2 bash "$CONTAINER_EXEC" bash -c "
  echo rank=\$SLURM_PROCID pid=\$\$ host=\$(hostname) tmp_dev=\$(stat -c %d /tmp) pidns=\$(readlink /proc/self/ns/pid) userns=\$(readlink /proc/self/ns/user) mntns=\$(readlink /proc/self/ns/mnt)
  echo \$\$ > /tmp/${TAG}_\$SLURM_PROCID; sleep 3
  other=\$((1 - SLURM_PROCID)); f=/tmp/${TAG}_\$other
  if [ -f \$f ]; then p=\$(cat \$f); echo rank=\$SLURM_PROCID sees_other_tmp_file=yes other_pid=\$p proc_visible=\$([ -d /proc/\$p ] && echo yes || echo no) fd_dir_readable=\$(ls /proc/\$p/fd >/dev/null 2>&1 && echo yes || echo no); else echo rank=\$SLURM_PROCID sees_other_tmp_file=no; fi
  sleep 2; rm -f /tmp/${TAG}_\$SLURM_PROCID" > "$RUN_DIR/instances_tmp_proc.txt" 2>&1
echo "host view of /tmp: $(stat -c %d /tmp)" >> "$RUN_DIR/instances_tmp_proc.txt"

# 2. GPU and verbs DMA-BUF support, per node.
srun --ntasks-per-node=1 --ntasks="$SLURM_JOB_NUM_NODES" --cpus-per-task=2 bash "$CONTAINER_EXEC" \
    python "$EXPERIMENT_DIR/probe_rdma.py" > "$RUN_DIR/probe_rdma.json" 2>&1

# 3. Both MSCCL++ two-server plans again, with MSCCL++'s debug log.
for plan in allgather_2nodes sendrecv_2nodes; do
    MSCCLPP_DEBUG=DEBUG MSCCLPP_DEBUG_SUBSYS=ALL \
        srun --mpi=pmix --ntasks="$RANKS" bash "$CONTAINER_EXEC" python \
        "$EVAL_MSCCLPP_SRC/python/test/executor_test.py" -path "$SMOKE_DIR/plan_${plan}.json" \
        --size 64M --in_place --dtype float16 --n_iters 2 --n_graph_iters 2 \
        > "$RUN_DIR/mscclpp_${plan}_debug.txt" 2>&1
    echo "$plan exit=$?" >> "$RUN_DIR/session.txt"
done
echo "end_utc=$(date -u +%FT%TZ)" >> "$RUN_DIR/session.txt"
