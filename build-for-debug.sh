#!/usr/bin/env bash
#
# build-for-debug.sh — InfiniLM_X 一键式 debug 编译与安装
#
# 一键完成:
#   1. git 子模块初始化/同步 (含 third_party/InfiniCore 嵌套子模块)
#   2. 编译并安装 InfiniCore 栈 (InfiniRT / InfiniOps / InfiniCCL) 到 $INFINI_ROOT
#      (自动检测 CANN/Ascend NPU 与 CUDA/NVIDIA 后端)
#   3. 以 debug 模式配置 xmake 并编译 InfiniLM_X C++ 扩展
#   4. pip editable 安装 InfiniLM Python 包
#   5. 验证 infinilm / _infinilm 可导入
#
# 用法:
#   ./build-for-debug.sh
#
# 环境变量 (均可选):
#   INFINI_ROOT          InfiniCore 栈安装前缀, 默认 $HOME/.infini
#   INFINILM_CXX11_ABI   C++11 ABI (0/1), 默认自动取 torch.compiled_with_cxx11_abi()
#   STACK_BUILD_TYPE     InfiniCore 栈的 CMAKE_BUILD_TYPE, 默认 Release
#   JOBS                 并行编译线程数, 默认 $(nproc)
#   REBUILD_STACK        设为 1 强制重建 InfiniCore 栈 (默认前缀完整时跳过)
#   ASCEND_HOME_PATH     CANN 工具链根目录 (未设置时自动探测)
#   BUILD_ASCEND_CUSTOM  设为 OFF 可跳过 AscendC 自定义算子 (默认 ON)
#   WITH_ASCEND          0/1 显式关闭/开启 Ascend 后端 (默认自动检测)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

log() { printf '\n==> %s\n' "$*"; }
die() { printf '错误: %s\n' "$*" >&2; exit 1; }

# xmake 默认安装到 ~/.local/bin
export PATH="$HOME/.local/bin:$PATH"

# xmake 拒绝以 root 直接运行, root 环境下显式放开
if [ "$(id -u)" = "0" ]; then
    export XMAKE_ROOT=y
fi

# 部分容器将 RLIMIT_NOFILE 设为极大值, 会导致 xmake 内置 poller 溢出报错
_nofile="$(ulimit -n 2>/dev/null || true)"
if [ -n "$_nofile" ] && [ "$_nofile" -gt 65536 ] 2>/dev/null; then
    ulimit -n 65536 || true
fi

command -v cmake >/dev/null || die "未找到 cmake"
command -v python3 >/dev/null || die "未找到 python3"
command -v readelf >/dev/null || die "未找到 readelf (setup.py ELF 依赖校验需要)"
command -v xmake >/dev/null || die "未找到 xmake (可将 xmake 安装到 ~/.local/bin 或加入 PATH)"

export INFINI_ROOT="${INFINI_ROOT:-$HOME/.infini}"
JOBS="${JOBS:-$(nproc)}"
STACK_BUILD_TYPE="${STACK_BUILD_TYPE:-Release}"
BUILD_ASCEND_CUSTOM="${BUILD_ASCEND_CUSTOM:-ON}"

# C++11 ABI 与 PyTorch/InfiniCore 保持一致 (可用 INFINILM_CXX11_ABI 显式覆盖)
if [ -z "${INFINILM_CXX11_ABI:-}" ]; then
    INFINILM_CXX11_ABI="$(python3 -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))' 2>/dev/null || echo 0)"
fi
export INFINILM_CXX11_ABI

# 显式提供 pybind11 / Python 头文件, 避免离线或受限网络下 xmake 拉取 xrepo 包
if [ -z "${PYBIND11_INCLUDE:-}" ]; then
    _pybind11_include="$(python3 -c 'import pybind11; print(pybind11.get_include())' 2>/dev/null || true)"
    [ -n "$_pybind11_include" ] && export PYBIND11_INCLUDE="$_pybind11_include"
fi
if [ -z "${PYTHON_INCLUDE_DIR:-}" ]; then
    _python_include="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["include"])' 2>/dev/null || true)"
    [ -n "$_python_include" ] && export PYTHON_INCLUDE_DIR="$_python_include"
fi

# 探测后端: 优先 CANN/Ascend, 其次 CUDA/NVIDIA (InfiniCore 同时只允许一个加速器后端)
ASCEND_FOUND=0
ASCEND_ROOT=""
for cand in \
    "${ASCEND_HOME_PATH:-}" \
    "${ASCEND_TOOLKIT_HOME:-}" \
    "${ASCEND_HOME:-}" \
    /usr/local/Ascend/ascend-toolkit/latest \
    /usr/local/Ascend/cann \
    /usr/local/Ascend/cann-*; do
    if [ -n "$cand" ] && [ -f "$cand/include/acl/acl.h" ]; then
        ASCEND_ROOT="$cand"
        break
    fi
done
if [ "${WITH_ASCEND:-}" = "0" ]; then
    ASCEND_ROOT=""
fi
if [ -n "$ASCEND_ROOT" ]; then
    ASCEND_FOUND=1
    export ASCEND_HOME_PATH="$ASCEND_ROOT"
fi

NVIDIA_FOUND=0
if command -v nvcc >/dev/null \
    || [ -d "${CUDA_HOME:-/usr/local/cuda}" ] \
    || [ -d "${CUDA_PATH:-/usr/local/cuda}" ]; then
    NVIDIA_FOUND=1
fi

BACKEND_ARGS=(-DWITH_CPU=ON)
CCL_ARGS=()
OPS_ARGS=()
BACKEND_DESC=""
OPS_PROFILE=""
if [ "$ASCEND_FOUND" = "1" ] && { [ "${WITH_ASCEND:-}" = "1" ] || [ "$NVIDIA_FOUND" = "0" ] || [ -n "${ASCEND_HOME_PATH:-}" ]; }; then
    BACKEND_ARGS+=(-DWITH_ASCEND=ON -DASCEND_HOME="$ASCEND_ROOT")
    OPS_ARGS+=(-DWITH_ASCEND=ON -DASCEND_HOME="$ASCEND_ROOT" -DWITH_TORCH=OFF)
    CCL_ARGS+=(-DWITH_ASCEND=ON -DWITH_HCCL=ON -DASCEND_HOME="$ASCEND_ROOT")
    BACKEND_DESC="CPU+ASCEND(cann=$ASCEND_ROOT)"
    if [ "$BUILD_ASCEND_CUSTOM" = "ON" ]; then
        OPS_ARGS+=(-DBUILD_ASCEND_CUSTOM=ON)
    else
        OPS_ARGS+=(-DBUILD_ASCEND_CUSTOM=OFF)
    fi
    # Ascend/CPU 缺少部分仅 CUDA 实现的算子 (如 LayerNorm); 生成 ops 配置,
    # 对当前后端可用算子启用全部实现, 对 InfiniLM 引用但后端缺失的算子只暴露公共 API
    OPS_PROFILE="$INFINI_ROOT/share/infinilm/ops_ascend.json"
elif [ "$NVIDIA_FOUND" = "1" ]; then
    BACKEND_ARGS+=(-DWITH_NVIDIA=ON)
    CCL_ARGS+=(-DWITH_NVIDIA=ON -DWITH_NCCL=ON)
    # InfiniLM 编译硬依赖这两组算子的公共 API (FlashAttn* 与 W4Marlin*)
    OPS_ARGS+=(-DBUILD_NVIDIA_FLASH_INFERENCE=ON -DBUILD_NVIDIA_W4_MARLIN=ON)
    BACKEND_DESC="CPU+NVIDIA"
else
    BACKEND_DESC="CPU"
fi

CORE=third_party/InfiniCore
SUB="$CORE/submodules"

log "1/5 同步 git 子模块"
submodules_ready() {
    [ -f "$SUB/InfiniRT/CMakeLists.txt" ] \
        && [ -f "$SUB/InfiniOps/CMakeLists.txt" ] \
        && [ -f "$SUB/InfiniCCL/CMakeLists.txt" ] \
        && [ -f third_party/json/single_include/nlohmann/json.hpp ] \
        && [ -d third_party/spdlog/include/spdlog ]
}
if [ -d .git ]; then
    if submodules_ready; then
        log "子模块文件已就绪, 跳过同步 (避免重复联网)"
    else
        git submodule sync --recursive
        if ! timeout 60 git submodule update --init --recursive; then
            log "直接访问 github 失败, 使用镜像重试"
            git -c 'url.https://gh-proxy.com/https://github.com/.insteadOf=https://github.com/' \
                submodule update --init --recursive
        fi
    fi
else
    log "当前目录不是 git 仓库, 跳过子模块同步"
fi

# InfiniOps Ascend 算子依赖 InfiniRT 的 graph task update API; 若当前 InfiniRT
# pin 版本过旧 (缺少 GraphTaskGroup), 切到兼容提交后重新编译
ensure_infinirt_ascend_graph_api() {
    local rt="$SUB/InfiniRT"
    local compat="d648fe2667e3ff94c9b235e51e1bf36f523a0390"
    [ -f "$rt/src/native/ascend/runtime_.h" ] || return 0
    grep -q "GraphTaskGroup" "$rt/src/native/ascend/runtime_.h" && return 0
    log "InfiniRT 缺少 Ascend graph task update API, 切换到兼容提交 ${compat:0:7}"
    if ! git -C "$rt" cat-file -e "${compat}^{commit}" 2>/dev/null; then
        timeout 60 git -C "$rt" fetch --depth 1 origin "$compat" \
            || git -C "$rt" fetch --depth 1 \
                https://gh-proxy.com/https://github.com/InfiniTensor/InfiniRT.git "$compat" \
            || die "无法获取兼容的 InfiniRT 提交 $compat"
    fi
    git -C "$rt" checkout -q -f "$compat"
}

# InfiniLM 使用 GeluTanhMul / FusedRmsNormAddRmsNorm 等较新算子, 需较新的 InfiniOps
ensure_infiniops_modern_ops() {
    local ops="$SUB/InfiniOps"
    local compat="b86639ca276cc389fcdf59fc25f0ff72518eef5c"
    local current
    [ -d "$ops" ] || return 0
    current="$(git -C "$ops" rev-parse HEAD 2>/dev/null || true)"
    [ "$current" = "$compat" ] && return 0
    log "切换 InfiniOps 到与 InfiniLM 算子 API 匹配的提交 ${compat:0:7}"
    if ! git -C "$ops" cat-file -e "${compat}^{commit}" 2>/dev/null; then
        timeout 60 git -C "$ops" fetch --depth 1 origin "$compat" \
            || git -C "$ops" fetch --depth 1 \
                https://gh-proxy.com/https://github.com/for67904-cmd/InfiniOps.git "$compat" \
            || die "无法获取兼容的 InfiniOps 提交 $compat"
    fi
    git -C "$ops" checkout -q -f "$compat"
}

if [ "$ASCEND_FOUND" = "1" ] && command -v git >/dev/null; then
    ensure_infinirt_ascend_graph_api
    ensure_infiniops_modern_ops
fi

# InfiniOps AscendC 自定义算子所需的 ops-transformer 子模块 (update=none, 需显式初始化)
ensure_ops_transformer() {
    local ops_ot="$SUB/InfiniOps/third_party/ops-transformer"
    local expected actual
    [ -d "$SUB/InfiniOps" ] || return 0
    expected="$(git -C "$SUB/InfiniOps" ls-tree HEAD third_party/ops-transformer 2>/dev/null | awk '{print $3}' || true)"
    actual="$(git -C "$ops_ot" rev-parse HEAD 2>/dev/null || true)"
    if [ -f "$ops_ot/CMakeLists.txt" ] && { [ -z "$expected" ] || [ "$actual" = "$expected" ]; }; then
        return 0
    fi
    log "初始化 ops-transformer 子模块 (${expected:-HEAD})"
    rm -rf "$ops_ot"
    mkdir -p "$ops_ot"
    git -C "$ops_ot" init -q
    git -C "$ops_ot" remote add origin https://gitcode.com/cann/ops-transformer.git
    if [ -n "$expected" ]; then
        git -C "$ops_ot" fetch --depth 1 origin "$expected"
    else
        git -C "$ops_ot" fetch --depth 1 origin HEAD
    fi
    git -C "$ops_ot" checkout -q FETCH_HEAD
}

if [ "$ASCEND_FOUND" = "1" ] && [ "$BUILD_ASCEND_CUSTOM" = "ON" ] && command -v git >/dev/null; then
    ensure_ops_transformer
fi

# Ascend + PyTorch 后端需要较新的 torch_npu (提供 getStreamFromExternal)
check_torch_npu_api() {
    command -v python3 >/dev/null || return 0
    python3 -c 'import torch' 2>/dev/null || return 0
    python3 -c 'import torch_npu' 2>/dev/null || return 0
    python3 - <<'PY' || die "当前 torch_npu 缺少 getStreamFromExternal, 请升级: python3 -m pip install -U 'torch-npu>=2.10.0.post4'"
import pathlib
import sys
import torch_npu

root = pathlib.Path(torch_npu.__file__).resolve().parent
header = root / "include/torch_npu/csrc/core/npu/NPUStream.h"
if not header.is_file() or "getStreamFromExternal" not in header.read_text():
    sys.exit(1)
PY
}
if [ "$ASCEND_FOUND" = "1" ]; then
    check_torch_npu_api
fi

generate_ascend_ops_profile() {
    local ops_root="$SUB/InfiniOps"
    local profile="$1"
    [ -d "$ops_root" ] || return 0
    mkdir -p "$(dirname "$profile")"
    python3 - "$ops_root" "$SCRIPT_DIR/csrc" "$profile" <<'PY'
import json
import os
import pathlib
import re
import sys

ops_root = pathlib.Path(sys.argv[1]).resolve()
csrc_root = pathlib.Path(sys.argv[2])
output = pathlib.Path(sys.argv[3])

sys.path.insert(0, str(ops_root / "scripts"))
import generate_wrappers as gw  # noqa: E402

os.chdir(ops_root)
active = set(gw._get_all_ops(["cpu", "ascend"], with_torch=False))

config = {name: {"implementations": "all"} for name in sorted(active)}
base_dir = ops_root / "src" / "base"

used = set()
for path in csrc_root.rglob("*"):
    if path.suffix not in {".h", ".hpp", ".cpp", ".cc"}:
        continue
    text = path.read_text(encoding="utf-8", errors="ignore")
    used.update(re.findall(r"infini::ops::([A-Za-z_][A-Za-z0-9_]*)", text))

for name in sorted(used):
    snake = re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()
    if snake in active or not (base_dir / f"{snake}.h").is_file():
        continue
    config[snake] = {"public_api_only": True}

output.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
}

if [ -n "$OPS_PROFILE" ]; then
    log "生成 Ascend InfiniOps 算子配置 -> $OPS_PROFILE"
    generate_ascend_ops_profile "$OPS_PROFILE"
    OPS_ARGS+=(-DINFINI_OPS_OPS="$OPS_PROFILE")
fi

# setup.py 对安装前缀的完整性要求 (capture_handle.h 另为 graph 编译所需)
STACK_STAMP="$INFINI_ROOT/share/infinilm/stack-signature"
OPS_SIGNATURE=""
if [ -n "$OPS_PROFILE" ] && [ -f "$OPS_PROFILE" ]; then
    OPS_SIGNATURE="$(python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest()[:16])' "$OPS_PROFILE")"
fi
STACK_SIGNATURE="${BACKEND_DESC};build_type=${STACK_BUILD_TYPE};cxx11_abi=${INFINILM_CXX11_ABI};ops=${OPS_SIGNATURE}"
if command -v git >/dev/null && [ -d "$SUB/InfiniRT/.git" ] || [ -f "$SUB/InfiniRT/.git" ]; then
    STACK_SIGNATURE+=";rt=$(git -C "$SUB/InfiniRT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
fi
if command -v git >/dev/null && { [ -d "$SUB/InfiniOps/.git" ] || [ -f "$SUB/InfiniOps/.git" ]; }; then
    STACK_SIGNATURE+=";infinops=$(git -C "$SUB/InfiniOps" rev-parse --short HEAD 2>/dev/null || echo unknown)"
fi

stack_prefix_complete() {
    local p="$1" f
    for f in libinfinirt.so libinfiniops.so libinfiniccl.so; do
        if [ ! -e "$p/lib/$f" ] && [ ! -e "$p/lib64/$f" ]; then
            return 1
        fi
    done
    for f in include/infini/rt.h include/infini/ops.h include/infiniccl/infiniccl.h \
        include/capture_handle.h \
        share/licenses/InfiniOps/LICENSE share/licenses/InfiniOps/THIRD_PARTY.txt; do
        [ -e "$p/$f" ] || return 1
    done
    [ -f "$STACK_STAMP" ] || return 1
    [ "$(cat "$STACK_STAMP")" = "$STACK_SIGNATURE" ] || return 1
    return 0
}

if [ "${REBUILD_STACK:-0}" = "1" ] || ! stack_prefix_complete "$INFINI_ROOT"; then
    log "2/5 编译并安装 InfiniCore 栈 -> $INFINI_ROOT (backend: $BACKEND_DESC, build type: $STACK_BUILD_TYPE)"
    # 清理旧栈安装产物, 避免子模块版本切换后残留过期头文件 (如 base/routed_experts.h)
    rm -rf "$INFINI_ROOT/include" "$INFINI_ROOT/lib" "$INFINI_ROOT/lib64" \
        "$INFINI_ROOT/bin" "$INFINI_ROOT/share/licenses"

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

    stack_prefix_complete "$INFINI_ROOT" || true
    mkdir -p "$(dirname "$STACK_STAMP")"
    printf '%s\n' "$STACK_SIGNATURE" > "$STACK_STAMP"
    stack_prefix_complete "$INFINI_ROOT" || die "InfiniCore 栈安装不完整: $INFINI_ROOT (期望: $STACK_SIGNATURE)"
else
    log "2/5 InfiniCore 栈已完整且后端匹配 ($INFINI_ROOT, $STACK_SIGNATURE), 跳过构建 (REBUILD_STACK=1 可强制重建)"
fi

log "3/5 配置 xmake (debug, cxx11-abi=$INFINILM_CXX11_ABI)"
xmake f -y -m debug --cxx11-abi="$INFINILM_CXX11_ABI"

log "4/5 编译并安装 InfiniLM (pip editable)"
# 先以受限并发预编译 C++ 扩展, 避免 setup.py 内 xmake 默认按 CPU 数全开导致 OOM
xmake build -j "$JOBS" infinilm_runtime
xmake build -j "$JOBS" _infinilm
python3 -m pip install -e . --no-build-isolation

log "5/5 验证安装"
# 清除环境注入的 LD_LIBRARY_PATH (可能含旧 libstdc++), 仅保留 InfiniLM / CANN 所需运行库目录
VERIFY_LD_DIRS=("$INFINI_ROOT/lib" "$INFINI_ROOT/lib64" "$SCRIPT_DIR/python/infinilm/_lib")
if [ "$ASCEND_FOUND" = "1" ]; then
    VERIFY_LD_DIRS+=("$ASCEND_ROOT/lib64" "$ASCEND_ROOT/runtime/lib64")
    [ -d "$ASCEND_ROOT/../driver/lib64/driver" ] && VERIFY_LD_DIRS+=("$ASCEND_ROOT/../driver/lib64/driver")
    [ -d /usr/local/Ascend/driver/lib64/driver ] && VERIFY_LD_DIRS+=(/usr/local/Ascend/driver/lib64/driver)
    if [ -n "${ATB_HOME_PATH:-}" ] && [ -d "$ATB_HOME_PATH/lib" ]; then
        VERIFY_LD_DIRS+=("$ATB_HOME_PATH/lib")
    else
        for d in /usr/local/Ascend/nnal/atb/*/atb/cxx_abi_1/lib; do
            [ -d "$d" ] && VERIFY_LD_DIRS+=("$d") && break
        done
    fi
fi
VERIFY_LD_LIBRARY_PATH="$(IFS=:; printf '%s' "${VERIFY_LD_DIRS[*]}")"
env -u LD_LIBRARY_PATH LD_LIBRARY_PATH="$VERIFY_LD_LIBRARY_PATH" python3 - <<'EOF'
import _infinilm
import infinilm

print("_infinilm:", _infinilm.__file__)
print("infinilm :", infinilm.__file__)
EOF

log "完成: InfiniLM_X debug 编译安装成功 (backend: $BACKEND_DESC)"
