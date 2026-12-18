#!/usr/bin/env bash
# E8.1: what a NIC delivers from GPU memory between two Alpha H100 servers, measured with three
# tools on the same pairs: raw verbs (perftest, on the host), NCCL (nccl-tests), and MSCCL++ port
# channels (plans/port_pairs.py, the runtime the synthesized schedules will use).
# GPU g of server A is always paired with GPU g of server B.
#
# Arms (see 08_multinode_eval.md, E8.1):
#   0. Inventory per server: GPU-NIC affinity (nic_affinity.py), ibstat, PCIe tree, NUMA, GPU attributes.
#   1. perftest ib_write_bw, GPU memory via nvidia_peermem (cudaMalloc-type memory):
#      size sweep 2 B-8 MiB on GPU 0; the same from host memory; every GPU alone with its nearest
#      NIC; all 8 pairs at once (one way, both ways); GPU 0 with a far NIC; 4 QPs; ib_read_bw;
#      ib_write_lat; one DMA-BUF attempt (expected to fail: the driver has no DMA-BUF).
#   2. nccl-tests sendrecv_perf: one pair, and 8 pairs at once.
#   3. MSCCL++ port channels (cuMem memory, registered through nvidia_peermem): 8 pairs with the
#      default NIC choice (local rank i -> i-th verbs device) and with the nearest NIC per GPU,
#      1 and 4 channels per GPU, 1 MiB, 64 MiB, 1 GiB; and one pair alone.
# Submit from the plan directory:  sbatch slurm/e8_1_nic_rate.sbatch
# With fewer GPUs per server (shares the servers with other jobs; "all8" labels become "all<n>"):
#   sbatch --gres=gpu:nvidia_h100_80gb_hbm3:4 --ntasks-per-node=4 --mem=128G slurm/e8_1_nic_rate.sbatch
# Not exclusive: 8 GPUs per server already own every GPU and NIC; --exclusive also waited for all CPUs.
#SBATCH --job-name=e8_1_nic
#SBATCH --partition=alpha
#SBATCH --account=co_jlin4_agenticllm
#SBATCH --qos=priority
#SBATCH --nodes=2
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=4
#SBATCH --mem=256G
#SBATCH --time=01:30:00
#SBATCH --output=slurm-%x-%j.out
set -uo pipefail

cd "${SLURM_SUBMIT_DIR}"
# shellcheck disable=SC1091
source setup/env.sh || exit 1
CONTAINER_EXEC="$SETUP_DIR/container_exec.sh"
EXECUTOR_TEST="$EVAL_MSCCLPP_SRC/python/test/executor_test.py"
GPUS_PER_NODE="$SLURM_NTASKS_PER_NODE"
NODES="$SLURM_JOB_NUM_NODES"
if [ "$NODES" -ne 2 ]; then
    echo "E8.1 needs exactly 2 servers" >&2
    exit 1
fi

RUN_DIR="$EXPERIMENT_DIR/results/$(date -u +%F)/e8_1_job${SLURM_JOB_ID}"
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
    { ibstat; echo; ibv_devinfo -v; } > "$out/ibstat_${host}.txt" 2>&1
    lspci -tv > "$out/lspci_tree_${host}.txt" 2>&1
    { numactl -H || lscpu; } > "$out/numa_${host}.txt" 2>&1
    nvidia-smi -q > "$out/nvidia_smi_q_${host}.txt" 2>&1
    # Shell-readable copy of the pairing, for the steps below.
    python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(\"NIC_FOR_GPU=\\\"%s\\\"\" % d[\"nic_for_gpu\"]); print(\"HCA_LIST=%s\" % d[\"mscclpp_hca_devices\"]); [print(\"NUMA_%s=%s\" % (n[\"name\"], n[\"numa_node\"])) for n in d[\"nics\"]]" \
        "$out/affinity_${host}.json" > "$out/affinity_${host}.env"
' _ "$RUN_DIR" "$EXPERIMENT_DIR"
logStep inventory $?
for host in "$HOST_A" "$HOST_B"; do
    if [ ! -s "$RUN_DIR/affinity_${host}.env" ]; then
        echo "no NIC affinity for $host" >&2
        exit 1
    fi
done
# shellcheck disable=SC1090
source "$RUN_DIR/affinity_${HOST_A}.env"
read -r -a NICS_A <<< "$NIC_FOR_GPU"
# shellcheck disable=SC1090
source "$RUN_DIR/affinity_${HOST_B}.env"
read -r -a NICS_B <<< "$NIC_FOR_GPU"
echo "nics_a=${NICS_A[*]} nics_b=${NICS_B[*]}" >> "$RUN_DIR/session.txt"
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
PERF_LIMIT_S=120
DURATION_S=10
LARGE_MSG_BYTES=$((8 << 20))
BASE_PORT=18515

# Run on one host, bound to the NIC's NUMA node when numactl exists.
onHost() {
    local host="$1" numa="$2"
    shift 2
    srun --nodes=1 --ntasks=1 --cpus-per-task=4 -w "$host" --overlap bash -c '
        numa="$1"; shift
        # Bind only when the job owns CPUs on that NUMA node: on a shared server Slurm may give us
        # CPUs of one socket only, and numactl then fails (job 280898).
        if command -v numactl >/dev/null && [ -n "$numa" ] && [ "$numa" -ge 0 ] \
            && numactl --cpunodebind="$numa" --membind="$numa" true 2>/dev/null; then
            exec numactl --cpunodebind="$numa" --membind="$numa" "$@"
        fi
        echo "numa_binding=none requested=$numa allowed_cpus=$(taskset -cp $$ | cut -d: -f2)"
        exec "$@"' _ "$numa" timeout "$PERF_LIMIT_S" "$@"
}
numaOf() {
    local var="NUMA_$1"
    echo "${!var:-}"
}
# One perftest pair: server side on host A, client on host B. Starts in the background.
#   perfPair <label> <tool> <gpu or "host"> <nic A> <nic B> <port> [perftest options...]
perfPair() {
    local label="$1" tool="$2" gpu="$3" nic_a="$4" nic_b="$5" port="$6"
    shift 6
    local mem=()
    if [ "$gpu" != "host" ]; then mem=(--use_cuda="$gpu"); fi
    # shellcheck disable=SC1090
    source "$RUN_DIR/affinity_${HOST_A}.env"
    onHost "$HOST_A" "$(numaOf "$nic_a")" "$tool" -d "$nic_a" "${mem[@]}" -p "$port" -F "$@" \
        > "$RUN_DIR/perftest_${label}_server.txt" 2>&1 &
    sleep 3
    # shellcheck disable=SC1090
    source "$RUN_DIR/affinity_${HOST_B}.env"
    onHost "$HOST_B" "$(numaOf "$nic_b")" "$tool" -d "$nic_b" "${mem[@]}" -p "$port" -F "$@" "$HOST_A" \
        > "$RUN_DIR/perftest_${label}_client.txt" 2>&1 &
}
LAST_GPU=$((GPUS_PER_NODE - 1))
DURATION_OPTS=(-s "$LARGE_MSG_BYTES" -D "$DURATION_S" --report_gbits)

runPerftestRepeat() {
    local r="$1"
    perfPair "r${r}_write_sweep_gpu0" ib_write_bw 0 "${NICS_A[0]}" "${NICS_B[0]}" "$BASE_PORT" -a --report_gbits
    wait
    perfPair "r${r}_write_sweep_host" ib_write_bw host "${NICS_A[0]}" "${NICS_B[0]}" "$BASE_PORT" -a --report_gbits
    wait
    for gpu in $(seq 0 "$LAST_GPU"); do
        perfPair "r${r}_write_alone_gpu${gpu}" ib_write_bw "$gpu" "${NICS_A[$gpu]}" "${NICS_B[$gpu]}" "$BASE_PORT" "${DURATION_OPTS[@]}"
        wait
    done
    for gpu in $(seq 0 "$LAST_GPU"); do
        perfPair "r${r}_write_all${GPUS_PER_NODE}_gpu${gpu}" ib_write_bw "$gpu" "${NICS_A[$gpu]}" "${NICS_B[$gpu]}" $((BASE_PORT + gpu)) "${DURATION_OPTS[@]}"
    done
    wait
    for gpu in $(seq 0 "$LAST_GPU"); do
        perfPair "r${r}_write_all${GPUS_PER_NODE}_bidir_gpu${gpu}" ib_write_bw "$gpu" "${NICS_A[$gpu]}" "${NICS_B[$gpu]}" $((BASE_PORT + gpu)) "${DURATION_OPTS[@]}" --bidirectional
    done
    wait
    perfPair "r${r}_write_bidir_gpu0" ib_write_bw 0 "${NICS_A[0]}" "${NICS_B[0]}" "$BASE_PORT" "${DURATION_OPTS[@]}" --bidirectional
    wait
    # GPU 0 with the NIC nearest to the last GPU (normally across the CPU interconnect).
    perfPair "r${r}_write_farnic_gpu0" ib_write_bw 0 "${NICS_A[$LAST_GPU]}" "${NICS_B[$LAST_GPU]}" "$BASE_PORT" "${DURATION_OPTS[@]}"
    wait
    perfPair "r${r}_write_4qp_gpu0" ib_write_bw 0 "${NICS_A[0]}" "${NICS_B[0]}" "$BASE_PORT" "${DURATION_OPTS[@]}" -q 4
    wait
    perfPair "r${r}_read_gpu0" ib_read_bw 0 "${NICS_A[0]}" "${NICS_B[0]}" "$BASE_PORT" "${DURATION_OPTS[@]}"
    wait
    # perftest has no CUDA latency test with plain RDMA write; write-with-immediate is allowed.
    perfPair "r${r}_write_lat_gpu0" ib_write_lat 0 "${NICS_A[0]}" "${NICS_B[0]}" "$BASE_PORT" -a --write_with_imm
    wait
    logStep "perftest_repeat_$r" 0
}

perfPair "dmabuf_attempt_gpu0" ib_write_bw 0 "${NICS_A[0]}" "${NICS_B[0]}" "$BASE_PORT" "${DURATION_OPTS[@]}" --use_cuda_dmabuf
wait
logStep perftest_dmabuf_attempt 0

# ---------------------------------------------------------------- 2. NCCL
# One pair = a 2-rank job, one rank per server, both on GPU <gpu>.
ncclPair() {
    local label="$1" gpu="$2"
    NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET \
        srun --overlap --mpi=pmix --nodes=2 --ntasks=2 --ntasks-per-node=1 --cpus-per-task=4 \
        bash -c 'export CUDA_VISIBLE_DEVICES="$1"; shift; exec "$@"' _ "$gpu" \
        bash "$CONTAINER_EXEC" timeout 300 sendrecv_perf -b 1M -e 1G -f 4 -g 1 -n 20 -w 5 \
        > "$RUN_DIR/nccl_${label}.txt" 2>&1
}
runNcclRepeat() {
    local r="$1"
    ncclPair "r${r}_pair_gpu0" 0
    logStep "nccl_r${r}_pair_gpu0" $?
    for gpu in $(seq 0 "$LAST_GPU"); do
        ncclPair "r${r}_all${GPUS_PER_NODE}_gpu${gpu}" "$gpu" &
    done
    wait
    logStep "nccl_r${r}_all${GPUS_PER_NODE}" 0
}

# ---------------------------------------------------------------- 3. MSCCL++
makePlan() {
    local label="$1"
    shift
    srun --ntasks=1 --cpus-per-task=2 bash "$CONTAINER_EXEC" python "$EXPERIMENT_DIR/plans/port_pairs.py" "$@" \
        > "$RUN_DIR/plan_${label}.json" 2> "$RUN_DIR/plan_${label}.err"
    logStep "plan_${label}" $?
}
MSCCLPP_LIMIT_S=240
# runMscclpp <label> <plan> <size> <ranks per server> <nic choice: default|nearest> [gpu for one pair]
runMscclpp() {
    local label="$1" plan="$2" size="$3" per_server="$4" nic_choice="$5" gpu="${6:-}"
    local ranks=$((per_server * NODES))
    local split_mask=$((per_server - 1))
    srun --overlap --mpi=pmix --nodes=2 --ntasks="$ranks" --ntasks-per-node="$per_server" --cpus-per-task=4 \
        bash -c '
            run_dir="$1" nic_choice="$2" gpu="$3"; shift 3
            # shellcheck disable=SC1090
            source "$run_dir/affinity_${SLURMD_NODENAME}.env"
            if [ "$nic_choice" = nearest ]; then
                if [ -n "$gpu" ]; then
                    read -r -a nics <<< "$NIC_FOR_GPU"
                    export MSCCLPP_HCA_DEVICES="${nics[$gpu]}"
                else
                    export MSCCLPP_HCA_DEVICES="$HCA_LIST"
                fi
            fi
            if [ -n "$gpu" ]; then export CUDA_VISIBLE_DEVICES="$gpu"; fi
            exec "$@"' _ "$RUN_DIR" "$nic_choice" "$gpu" \
        env MSCCLPP_LOG_LEVEL=INFO MSCCLPP_LOG_SUBSYS=CONN PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1 \
        bash "$CONTAINER_EXEC" timeout --signal=ABRT --kill-after=20 "$MSCCLPP_LIMIT_S" \
        python "$EXECUTOR_TEST" -path "$RUN_DIR/plan_${plan}.json" --size "$size" --dtype float16 \
        --split_mask "$split_mask" --n_iters 10 --n_graph_iters 10 \
        > "$RUN_DIR/mscclpp_${label}_${size}.txt" 2>&1
    logStep "mscclpp_${label}_${size}" $?
}
for channels in 1 4; do
    makePlan "pairs${GPUS_PER_NODE}_ch${channels}" --name "pairs${GPUS_PER_NODE}_ch${channels}" --gpus_per_node "$GPUS_PER_NODE" --channels "$channels"
    makePlan "pair1_ch${channels}" --name "pair1_ch${channels}" --gpus_per_node 1 --channels "$channels"
done
runMscclppRepeat() {
    local r="$1"
    for size in 1M 64M 1G; do
        for channels in 1 4; do
            runMscclpp "r${r}_all${GPUS_PER_NODE}_nearest_ch${channels}" "pairs${GPUS_PER_NODE}_ch${channels}" "$size" "$GPUS_PER_NODE" nearest
            runMscclpp "r${r}_all${GPUS_PER_NODE}_default_ch${channels}" "pairs${GPUS_PER_NODE}_ch${channels}" "$size" "$GPUS_PER_NODE" default
            runMscclpp "r${r}_pair_gpu0_nearest_ch${channels}" "pair1_ch${channels}" "$size" 1 nearest 0
        done
    done
}

# ---------------------------------------------------------------- run, repeats interleaved
for r in 1 2 3; do
    runPerftestRepeat "$r"
    if [ "$r" -le 2 ]; then
        runNcclRepeat "$r"
        runMscclppRepeat "$r"
    fi
done

echo "end_utc=$(date -u +%FT%TZ)" >> "$RUN_DIR/session.txt"
echo "Results in $RUN_DIR"
