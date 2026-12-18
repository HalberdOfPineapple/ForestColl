# Host-side environment for plan 08 on the Alpha cluster (x86_64). Source it; do not execute it.
# Software runs inside an Apptainer image; this file only knows where things are and how to
# start a command in the image. Every path can be overridden from the caller's environment.

# The image and the builds are x86_64. Only pulling the image may run elsewhere
# (EVAL_PULL_ONLY=1), because converting an image does not run its code.
if [ "$(uname -m)" != "x86_64" ] && [ "${EVAL_PULL_ONLY:-0}" != "1" ]; then
    echo "env.sh: this environment is built for x86_64, not $(uname -m)" >&2
    return 1
fi

# srun tasks may not have the module function; then use the module's binary directly.
if ! command -v apptainer >/dev/null 2>&1; then
    if type module >/dev/null 2>&1; then
        module load apptainer/1.6.0 >/dev/null 2>&1
    fi
    if ! command -v apptainer >/dev/null 2>&1 && [ -x /cm/shared/apps/apptainer/1.6.0/bin/apptainer ]; then
        export PATH="/cm/shared/apps/apptainer/1.6.0/bin:$PATH"
    fi
fi
if ! command -v apptainer >/dev/null 2>&1; then
    echo "env.sh: apptainer not found" >&2
    return 1
fi

: "${PROJECT_DIR:=/projects/co/jlin4/agenticllm}"
export PROJECT_DIR

# Image: NGC PyTorch, pinned tag. The tag is part of every path built against it.
: "${EVAL_IMAGE_TAG:=25.06-py3}"
: "${EVAL_IMAGE_SHORT:=pt2506}"
: "${EVAL_IMAGE:=$PROJECT_DIR/wli10/containers/amd64/pytorch_${EVAL_IMAGE_TAG}.sif}"
export EVAL_IMAGE_TAG EVAL_IMAGE_SHORT EVAL_IMAGE

# Source repos live in home (edited during development); builds against the image live inside
# each repo as build-x86_64-<image>, following ~/.claude/CLAUDE.md. Home and $PROJECT_DIR are
# the same NFS system, so this costs nothing at run time; files are only read at process start.
# MSCCL++ is a git submodule of this repository (third_party/mscclpp), so the ForestColl commit
# pins the MSCCL++ commit that a result used.
: "${EVAL_REPO:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
: "${EVAL_MSCCLPP_SRC:=$EVAL_REPO/third_party/mscclpp}"
: "${EVAL_MSCCLPP_BUILD:=$EVAL_MSCCLPP_SRC/build-x86_64-$EVAL_IMAGE_SHORT}"
: "${EVAL_MSCCLPP_INSTALL:=$EVAL_MSCCLPP_BUILD/install}"
: "${EVAL_NCCL_TESTS_SRC:=$HOME/nccl-tests}"
: "${EVAL_NCCL_TESTS_BIN:=$EVAL_NCCL_TESTS_SRC/build-x86_64-$EVAL_IMAGE_SHORT}"
: "${EVAL_VENV:=$EVAL_REPO/.venv-x86_64-$EVAL_IMAGE_SHORT}"
# InfiniBand and NUMA development files copied from the host (the image lacks them).
: "${EVAL_HOSTDEV:=$HOME/arch/x86_64/hostdev-ubuntu2404}"
# versions.txt and build logs
: "${EVAL_STATE:=$EVAL_VENV/eval-state}"
export EVAL_REPO EVAL_MSCCLPP_SRC EVAL_MSCCLPP_BUILD EVAL_MSCCLPP_INSTALL EVAL_NCCL_TESTS_SRC \
    EVAL_NCCL_TESTS_BIN EVAL_VENV EVAL_HOSTDEV EVAL_STATE

# Apptainer's layer cache and unpack directory need tens of GB: keep them on the
# Lustre scratch (5 TB per user), not in home (100 GB quota) or a node's /tmp (size unknown).
: "${EVAL_SCRATCH:=/ddn/scratch/cornell/wli10/apptainer}"
: "${APPTAINER_CACHEDIR:=$EVAL_SCRATCH/cache}"
export EVAL_SCRATCH APPTAINER_CACHEDIR

SETUP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXPERIMENT_DIR="$(cd "$SETUP_DIR/.." && pwd)"
export SETUP_DIR EXPERIMENT_DIR

# Host paths visible in the container at the same place.
EVAL_BIND="$HOME,$PROJECT_DIR"
if [ -d /ddn/scratch/cornell/wli10 ]; then
    EVAL_BIND="$EVAL_BIND,/ddn/scratch/cornell/wli10"
fi
export EVAL_BIND

# Run one command in the image with the GPUs, the binds and the plan's environment.
# The host environment is kept (no --cleanenv): srun's PMIx variables must reach MPI.
runInContainer() {
    apptainer exec --nv --bind "$EVAL_BIND" "$EVAL_IMAGE" \
        bash "$SETUP_DIR/in_container.sh" "$@"
}

# Copy the image once to every server's local disk and use that copy for the rest of the
# job. Reason: the shared copy lives on NFS, and /ddn is Lustre over InfiniBand, which may
# share the NICs being measured; no image reads should cross the network while timing.
# Call once in a batch script, before any srun that uses the image.
stageImageToNodes() {
    local local_dir="${EVAL_LOCAL_DIR:-/tmp/$USER-eval-$SLURM_JOB_ID}"
    local local_image="$local_dir/$(basename "$EVAL_IMAGE")"
    if ! srun --ntasks-per-node=1 --ntasks="$SLURM_JOB_NUM_NODES" --cpus-per-task=1 \
        bash -c "command -v apptainer >/dev/null || [ -x /cm/shared/apps/apptainer/1.6.0/bin/apptainer ] || { echo \"no apptainer on \$(hostname)\" >&2; exit 1; }; mkdir -p '$local_dir' && cp '$EVAL_IMAGE' '$local_image'"; then
        echo "stageImageToNodes: copy failed; using the shared image $EVAL_IMAGE" >&2
        return 1
    fi
    export EVAL_SHARED_IMAGE="$EVAL_IMAGE"
    export EVAL_IMAGE="$local_image"
    echo "image staged to $local_image on every node"
}

# Remove the staged copies at the end of a job (also done by the node's /tmp cleanup).
removeStagedImage() {
    if [ -n "${EVAL_SHARED_IMAGE:-}" ]; then
        srun --ntasks-per-node=1 --ntasks="$SLURM_JOB_NUM_NODES" --cpus-per-task=1 \
            rm -rf "$(dirname "$EVAL_IMAGE")"
    fi
}
