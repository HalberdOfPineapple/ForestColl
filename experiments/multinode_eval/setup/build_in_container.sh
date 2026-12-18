#!/usr/bin/env bash
# Builds the plan's software inside the NGC PyTorch image. Called by install_x86_64.sh
# through runInContainer; needs no GPU (code is compiled for sm_90, H100).
#
# Inputs (environment, from setup/env.sh): EVAL_MSCCLPP_SRC, EVAL_MSCCLPP_BUILD,
# EVAL_MSCCLPP_INSTALL, EVAL_NCCL_TESTS_SRC, EVAL_NCCL_TESTS_BIN, EVAL_VENV, EVAL_HOSTDEV,
# EVAL_STATE; MSCCLPP_REF (optional: tag or commit to check out first; empty = build the
# checkout as it is, so local branches and edits are kept); BUILD_JOBS.
# Writes $EVAL_STATE/versions.txt.
set -euo pipefail

MSCCLPP_REF="${MSCCLPP_REF:-}"
BUILD_JOBS="${BUILD_JOBS:-2}"   # alpha1 allows 2 CPUs per user
mkdir -p "$EVAL_STATE"

# The image's MPI (HPC-X Open MPI) and CUDA.
MPI_HOME="${MPI_HOME:-/usr/local/mpi}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

stepPythonEnv() {
    # A venv on top of the image's Python, so torch, NCCL bindings and NumPy come
    # from the image and only what is missing is added.
    if [ ! -f "$EVAL_VENV/bin/activate" ]; then
        python -m venv --system-site-packages "$EVAL_VENV"
    fi
    # shellcheck disable=SC1091
    source "$EVAL_VENV/bin/activate"
    pip install --upgrade pip
    # Never replace the image's NumPy or torch: torch was built against them.
    python -c "import numpy, torch; print('numpy==' + numpy.__version__); print('torch==' + torch.__version__)" \
        > "$EVAL_STATE/image_constraints.txt"
    pip install -c "$EVAL_STATE/image_constraints.txt" "cmake>=3.25" ninja scipy networkx matplotlib pybind11 \
        "scikit-build-core>=0.10.0" "setuptools-scm[toml]>=8" nanobind \
        blake3 sortedcontainers prettytable netifaces pytest mpi4py \
        cupy-cuda12x "cuda-bindings>=12,<13"
}

stepNcclTests() {
    local repo="$EVAL_NCCL_TESTS_SRC"
    if [ ! -d "$repo" ]; then
        git clone https://github.com/NVIDIA/nccl-tests.git "$repo"
    fi
    make -C "$repo" -j "$BUILD_JOBS" MPI=1 MPI_HOME="$MPI_HOME" \
        CUDA_HOME="$CUDA_HOME" NCCL_HOME=/usr \
        NVCC_GENCODE="-gencode=arch=compute_90,code=sm_90" \
        BUILDDIR="$EVAL_NCCL_TESTS_BIN"
}

stepMscclpp() {
    local repo="$EVAL_MSCCLPP_SRC"
    # MSCCL++ is a submodule of this repository (fork with the Alpha patches, branch multimem-synthesis).
    if [ ! -e "$repo/CMakeLists.txt" ]; then
        git -C "$EVAL_REPO" submodule update --init third_party/mscclpp
    fi
    if [ -n "$MSCCLPP_REF" ]; then
        git -C "$repo" checkout "$MSCCLPP_REF"
    fi

    # No GPU here: skip MSCCL++'s device probe and build for H100.
    local cmake_args=(
        -DCMAKE_BUILD_TYPE=Release
        -DCMAKE_CUDA_ARCHITECTURES=90
        -DMSCCLPP_BYPASS_GPU_CHECK=ON
        -DMSCCLPP_USE_CUDA=ON
        -DMSCCLPP_GPU_ARCHS=90
        -DIBVERBS_ROOT_DIR="$EVAL_HOSTDEV"
        -DMLX5_ROOT_DIR="$EVAL_HOSTDEV"
        -DNUMA_ROOT_DIR="$EVAL_HOSTDEV"
    )
    cmake -S "$repo" -B "$EVAL_MSCCLPP_BUILD" -G Ninja \
        -DCMAKE_INSTALL_PREFIX="$EVAL_MSCCLPP_INSTALL" \
        -DMSCCLPP_BUILD_TESTS=ON "${cmake_args[@]}"
    cmake --build "$EVAL_MSCCLPP_BUILD" -j "$BUILD_JOBS"
    cmake --install "$EVAL_MSCCLPP_BUILD"

    # Python package: the language (mscclpp.language) and the executor bindings.
    # scikit-build-core's own build tree: keep it inside the per-architecture build directory.
    (cd "$repo" && SKBUILD_BUILD_DIR="$EVAL_MSCCLPP_BUILD/python-wheel" \
        CMAKE_ARGS="${cmake_args[*]}" CMAKE_BUILD_PARALLEL_LEVEL="$BUILD_JOBS" \
        pip install --no-build-isolation -v .) > "$EVAL_STATE/mscclpp_pip.log" 2>&1 \
        || { echo "pip install of mscclpp failed; see $EVAL_STATE/mscclpp_pip.log" >&2; exit 1; }
}

stepRecordVersions() {
    local out="$EVAL_STATE/versions.txt"
    {
        echo "built_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ) on $(hostname)"
        echo "image: $EVAL_IMAGE (tag $EVAL_IMAGE_TAG)"
        echo "nvcc: $(nvcc --version | grep release)"
        echo "mpi: $("$MPI_HOME/bin/mpirun" --version 2>&1 | head -n 1)"
        echo "nccl_header: $(grep -E '#define NCCL_(MAJOR|MINOR|PATCH) ' /usr/include/nccl.h | awk '{print $3}' | paste -sd.)"
        echo "nccl_tests: $(git -C "$EVAL_NCCL_TESTS_SRC" rev-parse HEAD)"
        echo "mscclpp: $(git -C "$EVAL_MSCCLPP_SRC" describe --tags --always --dirty) $(git -C "$EVAL_MSCCLPP_SRC" rev-parse HEAD)"
        echo "image ibverbs runtime: $(ls /usr/lib/x86_64-linux-gnu/libibverbs.so.1* 2>/dev/null | paste -sd' ')"
        echo "host dev files: $(paste -sd';' "$EVAL_HOSTDEV/host_versions.txt")"
        echo "libmscclpp resolves:"; ldd "$EVAL_MSCCLPP_INSTALL/lib/libmscclpp.so" | grep -E 'ibverbs|mlx5|numa|nccl|cuda' || true
        python -c "import torch, scipy, networkx; print('torch:', torch.__version__, 'cuda', torch.version.cuda, 'nccl', torch.cuda.nccl.version()); print('scipy:', scipy.__version__); print('networkx:', networkx.__version__)"
        python -c "import mscclpp; print('mscclpp_python:', getattr(mscclpp, '__version__', 'unknown'))" \
            || echo "mscclpp_python: IMPORT FAILED"
        # The schedules need switch channels (multimem); report whether the language has them.
        python -c "import mscclpp.language.channel as c; print('switch_channel:', 'present' if hasattr(c, 'SwitchChannel') else 'MISSING')" \
            || echo "switch_channel: mscclpp.language.channel not importable"
    } 2>&1 | tee "$out"
}

stepPythonEnv
stepNcclTests
stepMscclpp
stepRecordVersions
