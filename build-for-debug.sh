#!/usr/bin/env bash
#
# build-for-debug.sh — InfiniLM_X 一键式 debug 编译与安装
#
# 一键完成:
#   1. git 子模块初始化/同步 (含 third_party/InfiniCore 嵌套子模块)
#   2. 编译并安装 InfiniCore 栈 (InfiniRT / InfiniOps / InfiniCCL) 到 $INFINI_ROOT
#   3. 以 debug 模式配置 xmake 并编译 InfiniLM_X C++ 扩展
#   4. pip editable 安装 InfiniLM Python 包
#   5. 验证 infinilm / _infinilm 可导入
#
# 用法:
#   ./build-for-debug.sh
#
# 环境变量 (均可选):
#   INFINI_ROOT         InfiniCore 栈安装前缀, 默认 $HOME/.infini
#   INFINILM_CXX11_ABI  C++11 ABI (0/1), 默认自动取 torch.compiled_with_cxx11_abi()
#   STACK_BUILD_TYPE    InfiniCore 栈的 CMAKE_BUILD_TYPE, 默认 Release
#   JOBS                并行编译线程数, 默认 $(nproc)
#   REBUILD_STACK       设为 1 强制重建 InfiniCore 栈 (默认前缀完整时跳过)

set -euo pipefail

# 初始化/同步 git 子模块
git submodule sync --recursive
git submodule update --init --recursive

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

log() { printf '\n==> %s\n' "$*"; }
die() { printf '错误: %s\n' "$*" >&2; exit 1; }

# xmake 拒绝以 root 直接运行, root 环境下显式放开
if [ "$(id -u)" = "0" ]; then
    export XMAKE_ROOT=y
fi

command -v cmake >/dev/null || die "未找到 cmake"
command -v xmake >/dev/null || die "未找到 xmake"
command -v python3 >/dev/null || die "未找到 python3"
command -v readelf >/dev/null || die "未找到 readelf (setup.py ELF 依赖校验需要)"

export INFINI_ROOT="${INFINI_ROOT:-$HOME/.infini}"
JOBS="${JOBS:-$(nproc)}"
STACK_BUILD_TYPE="${STACK_BUILD_TYPE:-Release}"

# C++11 ABI 与 PyTorch/InfiniCore 保持一致 (可用 INFINILM_CXX11_ABI 显式覆盖)
if [ -z "${INFINILM_CXX11_ABI:-}" ]; then
    INFINILM_CXX11_ABI="$(python3 -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))' 2>/dev/null || echo 0)"
fi
export INFINILM_CXX11_ABI

# 后端: 始终启用 CPU; 检测到 CUDA 时启用 NVIDIA (InfiniCCL 同时启用 NCCL)
BACKEND_ARGS=(-DWITH_CPU=ON)
CCL_ARGS=()
OPS_ARGS=()
if command -v nvcc >/dev/null \
    || [ -d "${CUDA_HOME:-/usr/local/cuda}" ] \
    || [ -d "${CUDA_PATH:-/usr/local/cuda}" ]; then
    BACKEND_ARGS+=(-DWITH_NVIDIA=ON)
    CCL_ARGS+=(-DWITH_NVIDIA=ON -DWITH_NCCL=ON)
    # InfiniLM 编译硬依赖这两组算子的公共 API (FlashAttn* 与 W4Marlin*)
    OPS_ARGS+=(-DBUILD_NVIDIA_FLASH_INFERENCE=ON -DBUILD_NVIDIA_W4_MARLIN=ON)
fi

CORE=third_party/InfiniCore
SUB="$CORE/submodules"

log "1/5 同步 git 子模块"
git submodule sync --recursive
git submodule update --init --recursive

# setup.py 对安装前缀的完整性要求 (capture_handle.h 另为 graph 编译所需)
stack_prefix_complete() {
    local p="$1" f
    for f in lib/libinfinirt.so lib/libinfiniops.so lib/libinfiniccl.so \
        include/infini/rt.h include/infini/ops.h include/infiniccl/infiniccl.h \
        include/capture_handle.h \
        share/licenses/InfiniOps/LICENSE share/licenses/InfiniOps/THIRD_PARTY.txt; do
        [ -e "$p/$f" ] || return 1
    done
    return 0
}

if [ "${REBUILD_STACK:-0}" = "1" ] || ! stack_prefix_complete "$INFINI_ROOT"; then
    log "2/5 编译并安装 InfiniCore 栈 -> $INFINI_ROOT (build type: $STACK_BUILD_TYPE)"

    log "构建 InfiniRT"
    cmake -S "$SUB/InfiniRT" -B build/InfiniRT \
        -DCMAKE_BUILD_TYPE="$STACK_BUILD_TYPE" \
        -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT" \
        "${BACKEND_ARGS[@]}"
    cmake --build build/InfiniRT -j "$JOBS"
    cmake --install build/InfiniRT

    log "构建 InfiniOps"
    cmake -S "$SUB/InfiniOps" -B build/InfiniOps \
        -DCMAKE_BUILD_TYPE="$STACK_BUILD_TYPE" \
        -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT" \
        -DINFINI_RT_ROOT="$INFINI_ROOT" \
        "${BACKEND_ARGS[@]}" \
        "${OPS_ARGS[@]}"
    cmake --build build/InfiniOps -j "$JOBS"
    cmake --install build/InfiniOps

    log "构建 InfiniCCL"
    cmake -S "$SUB/InfiniCCL" -B build/InfiniCCL \
        -DCMAKE_BUILD_TYPE="$STACK_BUILD_TYPE" \
        -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT" \
        "${CCL_ARGS[@]}"
    cmake --build build/InfiniCCL -j "$JOBS"
    cmake --install build/InfiniCCL

    stack_prefix_complete "$INFINI_ROOT" || die "InfiniCore 栈安装不完整: $INFINI_ROOT"
else
    log "2/5 InfiniCore 栈已完整 ($INFINI_ROOT), 跳过构建 (REBUILD_STACK=1 可强制重建)"
fi

log "3/5 配置 xmake (debug, cxx11-abi=$INFINILM_CXX11_ABI)"
xmake f -y -m debug --cxx11-abi="$INFINILM_CXX11_ABI"

log "4/5 编译并安装 InfiniLM (pip editable)"
python3 -m pip install -e . --no-build-isolation

log "5/5 验证安装"
# 清除 LD_LIBRARY_PATH: 避免环境注入的旧 libstdc++ 劫持加载; 包已自带 _lib 闭环
env -u LD_LIBRARY_PATH python3 - <<'EOF'
import _infinilm
import infinilm

print("_infinilm:", _infinilm.__file__)
print("infinilm :", infinilm.__file__)
EOF

log "完成: InfiniLM_X debug 编译安装成功"
