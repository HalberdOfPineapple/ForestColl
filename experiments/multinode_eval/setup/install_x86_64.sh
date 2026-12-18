#!/usr/bin/env bash
# Set up plan 08's software on the Alpha login node alpha1 (x86_64, same architecture as
# the H100 servers). No Slurm job and no GPU: the image is pulled and the code is built
# for sm_90 inside the image, on the login node.
#
# Usage:  bash install_x86_64.sh [pull|build|all] [MSCCLPP_REF]
#   pull   pull the NGC PyTorch image to $EVAL_IMAGE (about 10 GB)
#   build  build the venv, nccl-tests and MSCCL++ inside the image (paths in env.sh)
#   hostdev copy InfiniBand and NUMA development files from the host (run on alpha1)
#   all    pull and build (default); run hostdev before
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"

STAGE="${1:-all}"
export MSCCLPP_REF="${2:-}"
export BUILD_JOBS="${BUILD_JOBS:-2}"   # alpha1 allows 2 CPUs per user
umask 002

stepPull() {
    if [ -f "$EVAL_IMAGE" ]; then
        echo "Image exists: $EVAL_IMAGE"
        return
    fi
    mkdir -p "$(dirname "$EVAL_IMAGE")" "$APPTAINER_CACHEDIR"
    # Unpacking needs about 30 GB of temporary space with many small files. In a job,
    # use the node's local disk when it has 100 GB free (alpha GPU nodes: about 830 GB);
    # otherwise the Lustre scratch.
    local local_free_gb
    local_free_gb=$(df -BG --output=avail /tmp | tail -1 | tr -dc '0-9')
    if [ -n "${SLURM_JOB_ID:-}" ] && [ "${local_free_gb:-0}" -ge 100 ]; then
        export APPTAINER_TMPDIR="/tmp/$USER-apptainer-$SLURM_JOB_ID"
    fi
    export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-$EVAL_SCRATCH/tmp-$(hostname)-$$}"
    mkdir -p "$APPTAINER_TMPDIR"
    # mksquashfs starts one thread per visible core. On alpha1 that is 192 threads against a
    # per-user limit of 2 CPUs and 8 GB, so cap it there; in a job, use the job's CPUs.
    local squash_args="-processors 2 -mem 2G"
    if [ -n "${SLURM_CPUS_PER_TASK:-}" ]; then
        squash_args="-processors $SLURM_CPUS_PER_TASK -mem 8G"
    fi
    echo "unpack dir: $APPTAINER_TMPDIR; mksquashfs: $squash_args"
    apptainer build --arch amd64 --mksquashfs-args "${EVAL_MKSQUASHFS_ARGS:-$squash_args}" \
        "$EVAL_IMAGE" "docker://nvcr.io/nvidia/pytorch:$EVAL_IMAGE_TAG"
    rm -rf "$APPTAINER_TMPDIR"
}

stepHostDev() {
    # The image has the InfiniBand and NUMA runtime libraries but not their development
    # files, which MSCCL++ needs to compile. The host (Ubuntu 24.04, like the image) has them.
    # Copy headers and link-time libraries only: the linker records the SONAME
    # (libibverbs.so.1 ...), so at run time the image's own libraries are loaded.
    local dev="$EVAL_HOSTDEV"
    mkdir -p "$dev/include" "$dev/lib"
    cp -r /usr/include/infiniband "$dev/include/"
    cp /usr/include/numa.h /usr/include/numaif.h "$dev/include/"
    local name
    for name in libibverbs libmlx5 libnuma; do
        cp -L "/usr/lib/x86_64-linux-gnu/$name.so" "$dev/lib/$name.so"
    done
    dpkg -l libibverbs-dev libnuma-dev | awk '/^ii/{print $2, $3}' > "$dev/host_versions.txt"
    echo "host development files copied to $dev"
}

stepBuild() {
    if [ ! -f "$EVAL_HOSTDEV/include/infiniband/verbs.h" ]; then
        echo "run 'bash setup/install_x86_64.sh hostdev' on alpha1 first" >&2
        exit 1
    fi
    runInContainer bash "$SCRIPT_DIR/build_in_container.sh"
}

case "$STAGE" in
    pull) stepPull ;;
    hostdev) stepHostDev ;;
    build) stepBuild ;;
    all) stepPull; stepBuild ;;
    *) echo "unknown stage: $STAGE" >&2; exit 1 ;;
esac
