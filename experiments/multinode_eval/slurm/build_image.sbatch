#!/usr/bin/env bash
# Pull the NGC PyTorch image (stage "pull") or build plan 08's software inside it (stage
# "build"), on a compute node. The pull may run on an aarch64 grace node:
#   sbatch -p grace slurm/build_image.sbatch pull
# The build must run on x86_64 (an alpha node, or alpha1 with bash setup/install_x86_64.sh build).
# The login node alpha1 limits each user to 2 CPUs and 8 GB of memory, too little to
# convert a 10 GB image. No GPU is requested: the code is compiled for sm_90 without one.
# Submit from the plan directory:  sbatch slurm/build_image.sbatch [pull|build|all] [MSCCLPP_REF]
#SBATCH --job-name=e8_build
#SBATCH --partition=alpha
#SBATCH --account=co_jlin4_agenticllm
#SBATCH --qos=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
echo "job=$SLURM_JOB_ID node=$(hostname) start_utc=$(date -u +%FT%TZ)"

# Which container tools does this node have? (Unknown for the H100/H200 nodes.)
echo "--- container tools on $(hostname)"
command -v apptainer singularity enroot || true
ls /cm/shared/apps/apptainer 2>&1 || true
srun --help 2>&1 | grep -i container || true
df -h /tmp | tail -1
echo "---"

# The login node may still be converting the same image (setup/pull.log has no
# pull_exit line yet). Wait for it instead of writing the same file twice.
PULL_LOG="setup/pull.log"
waited_s=0
while [ -f "$PULL_LOG" ] && ! grep -q 'pull_exit=' "$PULL_LOG" && [ "$waited_s" -lt 3600 ]; do
    sleep 30
    waited_s=$((waited_s + 30))
done
echo "waited ${waited_s}s for the login-node conversion"

# Unpack directory on the Lustre scratch (about 30 GB); removed when the job ends.
export APPTAINER_TMPDIR="/ddn/scratch/cornell/wli10/apptainer/tmp-job$SLURM_JOB_ID"
mkdir -p "$APPTAINER_TMPDIR"
trap 'rm -rf "$APPTAINER_TMPDIR"' EXIT

export BUILD_JOBS="$SLURM_CPUS_PER_TASK"
STAGE="${1:-all}"
if [ "$(uname -m)" != "x86_64" ]; then
    export EVAL_PULL_ONLY=1
    STAGE=pull
fi
bash setup/install_x86_64.sh "$STAGE" "${2:-}"
echo "end_utc=$(date -u +%FT%TZ)"
