#!/usr/bin/env bash
# Start one command in the plan's image. Usable where a shell function is not, e.g. as
# one task per GPU under srun:
#   srun --mpi=pmix --ntasks=16 bash setup/container_exec.sh all_reduce_perf -b 1G -e 1G
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh" || exit 1
exec apptainer exec --nv --bind "$EVAL_BIND" "$EVAL_IMAGE" \
    bash "$SCRIPT_DIR/in_container.sh" "$@"
