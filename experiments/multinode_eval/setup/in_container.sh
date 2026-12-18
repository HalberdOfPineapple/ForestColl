#!/usr/bin/env bash
# Runs inside the image: set up the plan's paths, then execute the given command.
# Usage (from the host): runInContainer <command> [args...]   (see env.sh)
set -e

if [ -z "${EVAL_VENV:-}" ]; then
    echo "in_container.sh: EVAL_VENV is not set; source setup/env.sh on the host first" >&2
    exit 1
fi

# Host modules or ~/.bashrc may have put host libraries on these paths.
# Keep the image's own entries and drop host module paths.
dropHostEntries() {
    echo "$1" | tr ':' '\n' | grep -vE '^/cm/|^/usr/local/cuda-13|^/mnt/home/wli10/(miniconda3|envs|arch)' | paste -sd: -
}
export LD_LIBRARY_PATH="$(dropHostEntries "${LD_LIBRARY_PATH:-}")"
export PATH="$(dropHostEntries "$PATH")"
export PYTHONNOUSERSITE=1

export LD_LIBRARY_PATH="$EVAL_MSCCLPP_INSTALL/lib:$LD_LIBRARY_PATH"
export PATH="$EVAL_MSCCLPP_INSTALL/bin:$EVAL_NCCL_TESTS_BIN:$PATH"

if [ -f "$EVAL_VENV/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$EVAL_VENV/bin/activate"
fi

exec "$@"
