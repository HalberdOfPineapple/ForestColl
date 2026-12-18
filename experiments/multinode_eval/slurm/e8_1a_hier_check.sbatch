#!/usr/bin/env bash
# E8.1a: is the hierarchical AllReduce's rate of job 276359 (256 MiB, 2 + 2 GPUs, 11.9 GB/s)
# explained by the NIC, by MSCCL++'s NIC choice, or by the plan's single thread block? And what
# does NCCL's AllReduce reach on the same GPUs? Runs on 2 GPUs per server, so the servers are
# shared with other jobs: preliminary numbers until E8.1 runs on whole servers.
#
#   0. Per server: nearest InfiniBand NIC of each allocated GPU (nic_affinity.py), GPU attributes.
#   1. perftest ib_write_bw from GPU memory, both pairs at once, nearest NIC; GPU 0 alone with the
#      NIC MSCCL++ picks by default (i-th verbs device); host memory for reference.
#   2. MSCCL++ port channels (plans/port_pairs.py), both pairs: default vs nearest NIC, 1 and 4 channels.
#   3. Hierarchical AllReduce (plans/hier_allreduce_nvls_port.py): default vs nearest NIC,
#      1 and 4 instances (thread blocks), 64 MiB, 256 MiB, 1 GiB.
#   4. nccl-tests all_reduce_perf on the same 4 GPUs: NCCL's choice, Ring, Tree.
# Submit from the plan directory:  sbatch slurm/e8_1a_hier_check.sbatch
#SBATCH --job-name=e8_1a_hier
#SBATCH --partition=alpha
#SBATCH --account=co_jlin4_agenticllm
#SBATCH --qos=priority
#SBATCH --nodes=2
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
set -uo pipefail

cd "${SLURM_SUBMIT_DIR}"
# shellcheck disable=SC1091
source setup/env.sh || exit 1
CONTAINER_EXEC="$SETUP_DIR/container_exec.sh"
EXECUTOR_TEST="$EVAL_MSCCLPP_SRC/python/test/executor_test.py"
GPUS_PER_NODE="$SLURM_NTASKS_PER_NODE"
NODES="$SLURM_JOB_NUM_NODES"
RANKS=$((GPUS_PER_NODE * NODES))

RUN_DIR="$EXPERIMENT_DIR/results/$(date -u +%F)/e8_1a_job${SLURM_JOB_ID}"
mkdir -p "$RUN_DIR"
mapfile -t HOSTS < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
HOST_A="${HOSTS[0]}"
HOST_B="${HOSTS[1]}"
{
    echo "job=$SLURM_JOB_ID host_a=$HOST_A host_b=$HOST_B gpus_per_node=$GPUS_PER_NODE start_utc=$(date -u +%FT%TZ)"
    echo "mscclpp_commit=$(git -C "$EVAL_MSCCLPP_SRC" rev-parse HEAD) branch=$(git -C "$EVAL_MSCCLPP_SRC" branch --show-current)"
    echo "forestcoll_commit=$(git -C "$EVAL_REPO" rev-parse HEAD)"
    echo "perftest=$(ib_write_bw --version 2>&1 | head -1)"
} > "$RUN_DIR/session.txt"
git -C "$EVAL_MSCCLPP_SRC" diff > "$RUN_DIR/mscclpp_uncommitted.diff"
cp "$EVAL_STATE/versions.txt" "$RUN_DIR/" 2>/dev/null
logStep() {
    echo "$1 exit=$2 utc=$(date -u +%FT%TZ)" >> "$RUN_DIR/session.txt"
}

# ---------------------------------------------------------------- 0. inventory
srun --ntasks-per-node=1 --ntasks="$NODES" --cpus-per-task=2 bash -c '
    out="$1"; host="$SLURMD_NODENAME"
    python3 "$2/nic_affinity.py" > "$out/affinity_${host}.json"
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-} SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-}" > "$out/gpus_${host}.txt"
    nvidia-smi --query-gpu=index,pci.bus_id,uuid --format=csv >> "$out/gpus_${host}.txt" 2>&1
    python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(\"NIC_FOR_GPU=\\\"%s\\\"\" % d[\"nic_for_gpu\"]); print(\"HCA_LIST=%s\" % d[\"mscclpp_hca_devices\"]); print(\"IB_ORDER=\\\"%s\\\"\" % \" \".join(d[\"ib_device_order\"] or []))" \
        "$out/affinity_${host}.json" > "$out/affinity_${host}.env"
' _ "$RUN_DIR" "$EXPERIMENT_DIR"
logStep inventory $?
# shellcheck disable=SC1090
source "$RUN_DIR/affinity_${HOST_A}.env"
read -r -a NICS_A <<< "$NIC_FOR_GPU"
read -r -a ORDER_A <<< "$IB_ORDER"
# shellcheck disable=SC1090
source "$RUN_DIR/affinity_${HOST_B}.env"
read -r -a NICS_B <<< "$NIC_FOR_GPU"
read -r -a ORDER_B <<< "$IB_ORDER"
echo "nearest_a=${NICS_A[*]} nearest_b=${NICS_B[*]} verbs_order_a=${ORDER_A[*]} verbs_order_b=${ORDER_B[*]}" >> "$RUN_DIR/session.txt"
if [ "${#NICS_A[@]}" -ne "$GPUS_PER_NODE" ] || [ "${#NICS_B[@]}" -ne "$GPUS_PER_NODE" ]; then
    echo "expected one InfiniBand NIC per GPU; see affinity_*.json" >&2
    exit 1
fi

stageImageToNodes
trap removeStagedImage EXIT
srun --ntasks-per-node=1 --ntasks="$NODES" --cpus-per-task=2 bash "$CONTAINER_EXEC" \
    python "$EXPERIMENT_DIR/probe_rdma.py" > "$RUN_DIR/probe_rdma.json" 2>&1
logStep probe_rdma $?

# ---------------------------------------------------------------- 1. perftest (host binaries)
# No NUMA binding: a partial allocation may not own CPUs on the NIC's NUMA node.
DURATION_OPTS=(-s $((8 << 20)) -D 10 --report_gbits)
BASE_PORT=18515
perfPair() {
    local label="$1" tool="$2" gpu="$3" nic_a="$4" nic_b="$5" port="$6"
    shift 6
    local mem=()
    if [ "$gpu" != "host" ]; then mem=(--use_cuda="$gpu"); fi
    srun --nodes=1 --ntasks=1 --cpus-per-task=2 -w "$HOST_A" --overlap \
        timeout 120 "$tool" -d "$nic_a" "${mem[@]}" -p "$port" -F "$@" \
        > "$RUN_DIR/perftest_${label}_server.txt" 2>&1 &
    sleep 3
    srun --nodes=1 --ntasks=1 --cpus-per-task=2 -w "$HOST_B" --overlap \
        timeout 120 "$tool" -d "$nic_b" "${mem[@]}" -p "$port" -F "$@" "$HOST_A" \
        > "$RUN_DIR/perftest_${label}_client.txt" 2>&1 &
}
runPerftest() {
    local r="$1"
    for gpu in $(seq 0 $((GPUS_PER_NODE - 1))); do
        perfPair "r${r}_write_both_nearest_gpu${gpu}" ib_write_bw "$gpu" "${NICS_A[$gpu]}" "${NICS_B[$gpu]}" $((BASE_PORT + gpu)) "${DURATION_OPTS[@]}"
    done
    wait
    perfPair "r${r}_write_nearest_gpu0" ib_write_bw 0 "${NICS_A[0]}" "${NICS_B[0]}" "$BASE_PORT" "${DURATION_OPTS[@]}"
    wait
    perfPair "r${r}_write_default_gpu0" ib_write_bw 0 "${ORDER_A[0]}" "${ORDER_B[0]}" "$BASE_PORT" "${DURATION_OPTS[@]}"
    wait
    perfPair "r${r}_write_host" ib_write_bw host "${NICS_A[0]}" "${NICS_B[0]}" "$BASE_PORT" "${DURATION_OPTS[@]}"
    wait
    logStep "perftest_r${r}" 0
}

# ---------------------------------------------------------------- 2 and 3. MSCCL++
makePlan() {
    local label="$1" script="$2"
    shift 2
    srun --ntasks=1 --cpus-per-task=2 bash "$CONTAINER_EXEC" python "$EXPERIMENT_DIR/plans/$script" "$@" \
        > "$RUN_DIR/plan_${label}.json" 2> "$RUN_DIR/plan_${label}.err"
    logStep "plan_${label}" $?
}
# runMscclpp <label> <plan label> <size> <nic choice: default|nearest> [executor_test options...]
runMscclpp() {
    local label="$1" plan="$2" size="$3" nic_choice="$4"
    shift 4
    srun --overlap --mpi=pmix --ntasks="$RANKS" --ntasks-per-node="$GPUS_PER_NODE" \
        bash -c '
            run_dir="$1" nic_choice="$2"; shift 2
            # shellcheck disable=SC1090
            source "$run_dir/affinity_${SLURMD_NODENAME}.env"
            if [ "$nic_choice" = nearest ]; then export MSCCLPP_HCA_DEVICES="$HCA_LIST"; fi
            exec "$@"' _ "$RUN_DIR" "$nic_choice" \
        env MSCCLPP_LOG_LEVEL=INFO MSCCLPP_LOG_SUBSYS=CONN PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1 \
        bash "$CONTAINER_EXEC" timeout --signal=ABRT --kill-after=20 240 \
        python "$EXECUTOR_TEST" -path "$RUN_DIR/plan_${plan}.json" --size "$size" --dtype float16 \
        --n_iters 10 --n_graph_iters 10 "$@" \
        > "$RUN_DIR/mscclpp_${label}_${size}.txt" 2>&1
    logStep "mscclpp_${label}_${size}" $?
}
for channels in 1 4; do
    makePlan "pairs_ch${channels}" port_pairs.py --name "pairs_ch${channels}" --gpus_per_node "$GPUS_PER_NODE" --channels "$channels"
done
for instances in 1 4; do
    makePlan "hier_in${instances}" hier_allreduce_nvls_port.py --name "hier_allreduce_in${instances}" \
        --gpus_per_node "$GPUS_PER_NODE" --instances "$instances"
done
runMscclppRepeat() {
    local r="$1"
    for size in 64M 256M; do
        for channels in 1 4; do
            for nic in nearest default; do
                runMscclpp "r${r}_pairs_${nic}_ch${channels}" "pairs_ch${channels}" "$size" "$nic" --split_mask $((GPUS_PER_NODE - 1))
            done
        done
    done
    for size in 64M 256M 1G; do
        for instances in 1 4; do
            for nic in nearest default; do
                runMscclpp "r${r}_hier_${nic}_in${instances}" "hier_in${instances}" "$size" "$nic" --in_place
            done
        done
    done
}

# ---------------------------------------------------------------- 4. NCCL AllReduce
runNccl() {
    local label="$1"
    shift
    env NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,TUNING "$@" \
        srun --overlap --mpi=pmix --ntasks="$RANKS" --ntasks-per-node="$GPUS_PER_NODE" \
        bash "$CONTAINER_EXEC" timeout 300 all_reduce_perf -b 1M -e 1G -f 4 -g 1 -n 20 -w 5 \
        > "$RUN_DIR/nccl_${label}.txt" 2>&1
    logStep "nccl_${label}" $?
}
runNcclRepeat() {
    local r="$1"
    runNccl "r${r}_allreduce_auto"
    runNccl "r${r}_allreduce_ring" NCCL_ALGO=Ring
    runNccl "r${r}_allreduce_tree" NCCL_ALGO=Tree
}

for r in 1 2; do
    runPerftest "$r"
    runMscclppRepeat "$r"
    runNcclRepeat "$r"
done

echo "end_utc=$(date -u +%FT%TZ)" >> "$RUN_DIR/session.txt"
echo "Results in $RUN_DIR"
