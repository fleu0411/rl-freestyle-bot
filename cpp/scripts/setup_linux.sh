#!/usr/bin/env bash
# One-command automatic setup & Release build for FreestyleTrainer (GigaLearnCPP) on Linux.
# Works on Ubuntu/Debian and Vast.ai rented servers (auto-detects CUDA vs CPU).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CPP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ROOT_DIR="$(cd "$CPP_DIR/.." && pwd)"
THIRD_PARTY="$CPP_DIR/third_party"
GIGA_DIR="$THIRD_PARTY/GigaLearnCPP-Leak"
LIBTORCH_DIR="$THIRD_PARTY/libtorch"
BUILD_DIR="$CPP_DIR/build"

FORCE_CPU=0
for arg in "$@"; do
    case "$arg" in
        --cpu) FORCE_CPU=1 ;;
    esac
done

echo "=== [1/4] Checking Linux build dependencies ==="
NEED_APT=0
for cmd in g++ cmake ninja git unzip curl python3; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        NEED_APT=1
    fi
done
if ! python3-config --includes >/dev/null 2>&1; then
    NEED_APT=1
fi

if [ "$NEED_APT" -eq 1 ]; then
    SUDO=""
    if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
        SUDO="sudo"
    fi
    $SUDO apt-get update -qq
    $SUDO apt-get install -y -qq g++ cmake ninja-build build-essential python3-dev unzip curl git pkg-config
fi

echo "=== [2/4] Fetching GigaLearnCPP-Leak ==="
mkdir -p "$THIRD_PARTY"
if [ ! -d "$GIGA_DIR/GigaLearnCPP" ]; then
    git clone --recursive --depth 1 https://github.com/ZealanL/GigaLearnCPP-Leak.git "$GIGA_DIR"
fi
python3 "$SCRIPT_DIR/patch_gigalearn.py" "$GIGA_DIR"

echo "=== [3/4] Fetching LibTorch 2.5.1 (cxx11 ABI) ==="
if [ ! -d "$LIBTORCH_DIR/lib" ]; then
    USE_CUDA=0
    if [ "$FORCE_CPU" -eq 0 ] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
        USE_CUDA=1
    fi
    if [ "$USE_CUDA" -eq 1 ]; then
        echo "NVIDIA GPU detected -> downloading LibTorch 2.5.1 CUDA 12.4..."
        LT_URL="https://download.pytorch.org/libtorch/cu124/libtorch-cxx11-abi-shared-with-deps-2.5.1%2Bcu124.zip"
    else
        echo "No CUDA GPU detected (or --cpu set) -> downloading LibTorch 2.5.1 CPU..."
        LT_URL="https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.5.1%2Bcpu.zip"
    fi
    curl -fSL "$LT_URL" -o "$THIRD_PARTY/libtorch.zip"
    unzip -q "$THIRD_PARTY/libtorch.zip" -d "$THIRD_PARTY"
    rm -f "$THIRD_PARTY/libtorch.zip"
fi

echo "=== [4/4] Building FreestyleTrainer + unit tests (Release) ==="
mkdir -p "$BUILD_DIR"
EXTRA_CMAKE_ARGS=()
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1 && [ "$FORCE_CPU" -eq 0 ]; then
    EXTRA_CMAKE_ARGS+=(-DTORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0")
fi
cmake -G Ninja -S "$CPP_DIR" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$LIBTORCH_DIR" \
    -DGIGALEARN_DIR="$GIGA_DIR" \
    "${EXTRA_CMAKE_ARGS[@]}"
ninja -C "$BUILD_DIR" -j"$(nproc)"

echo ""
echo "=== Build complete! ==="
echo "Trainer binary: $BUILD_DIR/FreestyleTrainer"
echo "Test binary:    $BUILD_DIR/test_freestyle_rewards"
echo ""
echo "Quick start:"
echo "  $BUILD_DIR/test_freestyle_rewards"
echo "  $BUILD_DIR/FreestyleTrainer --config $ROOT_DIR/config.yaml --meshes $ROOT_DIR/collision_meshes"
