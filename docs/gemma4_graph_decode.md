# Gemma 4 Decode 图捕获实验

目标是减少单 token 解码时主机向设备提交小算子的次数。先看每步是否真的回放了设备图，再对比输出和耗时。首版采用分段图，保留动态注意力。在 InfiniLM 中，Graph 包含两层操作。

1. 录制。模型正常调用 execution::submit，框架保存算子实例、参数、张量地址和工作区。这个阶段不会跑完整的数值计算。
2. 设备捕获。Graph::instantiate 按捕获能力分段，借助 InfiniRT 在同一条流上捕获连续的安全算子。Mars 使用 hcStreamBeginCapture，MetaX 使用 mcStreamBeginCapture。回放时 Graph::run 顺序启动设备图和需要主机调度的算子。主机只计算元数据、切片和调度，张量计算仍由设备完成。

## 静态 Decode 路径选择

默认构建使用 P0 分段图。Mars 启用 hcFlashAttn 或 MetaX 启用 mcFlashAttn，并注册 `FlashAttnWithKvcache` 实现 1 后，静态单行 BF16 图解码可以使用原生 FA。要求头维为 256 或 512，有设备端 KV 槽位写入实现和总长度张量。若 KV 写入需要推迟到回放，仍使用 P0，避免读取尚未更新的缓存。普通 eager 路径不变。对比两条路径需分别构建 InfiniOps，切换后重启进程。原生 FA 的严格 logits 回归仍未通过。26B MoE 的专家并行评测保持关闭图回放。

P0 写完当前槽位，P1 从设备上的 int32 总长度读出 end。全局层读取 [0, end)，滑窗层读取 [max(0, end - W), end)。传给接口的左侧范围是 W - 1，另一个位置由当前 token 占用。KV 仍按头连续存储，视图转换不复制。共享层只读缓存。

在 InfiniOps 目录下，用启用 hcFlashAttn 的 SDK 运行 Mars 独立测试。随后在 InfiniLM 根目录运行严格回归，保留逐元素比较。

```bash
g++ -std=c++17 -I"$INFINI_ROOT/include" tests/static_decode_replay.cc -L"$INFINI_ROOT/lib" -linfiniops -linfinirt -o replay
LD_LIBRARY_PATH="$INFINI_ROOT/lib:$LD_LIBRARY_PATH" ./replay
# 切换到 InfiniLM 根目录
GEMMA4_DEVICE=mars python -m pytest -q test/models/gemma4/test_graph_decode.py
```

### Mars 原生 hcFlashAttn 构建

在上述实现 1 的构建中，给 InfiniOps 的 CMake 配置追加 `-DINFINIOPS_MARS_HC_FLASH=ON`，并指定 `docs/ops_mars_gemma4.json` 作为算子配置。该选项默认关闭，仅 Mars 生效。需 HPCC 的 flash_attn/flash_attn.h 和 libhcFlashAttn.so。核对进程实际加载的 libinfiniops.so 路径与 hcFlashAttn 依赖。

原生路径直接调用 C++ mha_fwd_kvcache，使用现有 KV 的步长、设备长度和当前流。P0 已追加 K/V，调用时不重复写入。缩放为 1，num_splits 为 0 时自动选择，每个查询头预留一个 FP32 LSE。多分片时额外预留分片的 FP32 LSE 和输出，工作区各区段按 256 字节对齐。此调用共用于 HPCC 3.8.2.5 和 MACA 3.10.2.6。比较不同构建要使用同一批输入，并分别核验回放命中、与 eager 的差异以及真实吞吐。

### MetaX C550 原生 mcFlashAttn

从 InfiniLM 根目录配置 InfiniOps，使用已安装 MetaX 版 InfiniRT、InfiniCCL 的独立 SDK。保持构建、链接与运行时前缀一致。MACA 3.10.2.6 需要 cu-bridge 头文件和配套 OpenMP 运行库。

```bash
OPS="$PWD/third_party/InfiniCore/submodules/InfiniOps"
export CPLUS_INCLUDE_PATH="$MACA_PATH/tools/cu-bridge/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
export LD_LIBRARY_PATH="$INFINI_ROOT/lib:$MACA_PATH/lib:$MACA_PATH/mxgpu_llvm/lib:$LD_LIBRARY_PATH"
cmake -S "$OPS" -B build/ops-metax-fa -DCMAKE_BUILD_TYPE=Release \
  -DWITH_CPU=ON -DWITH_METAX=ON -DINFINIOPS_METAX_MC_FLASH=ON \
  -DCMAKE_CXX_COMPILER="$OPS/scripts/mxcc_wrapper.sh" \
  -DOpenMP_CXX_LIB_NAMES=omp -DOpenMP_omp_LIBRARY="$MACA_PATH/mxgpu_llvm/lib/libomp.so" \
  -DINFINI_OPS_OPS="$PWD/docs/ops_metax_gemma4.json" \
  -DINFINI_RT_ROOT="$INFINI_ROOT" -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT"
cmake --build build/ops-metax-fa -j8
cmake --install build/ops-metax-fa
g++ -std=c++17 -DWITH_METAX -I"$INFINI_ROOT/include" -I"$MACA_PATH/include" "$OPS/tests/static_decode_replay.cc" -L"$INFINI_ROOT/lib" -linfiniops -linfinirt -o replay
for s in 0 3 8 12 24; do ./replay "$s" || exit 1; done
g++ -std=c++17 -O2 -DWITH_METAX -I"$OPS/src" -I"$MACA_PATH/include" "$OPS/tests/native_flash_splits.cc" -L"$MACA_PATH/lib" -lmcFlashAttn -lmcruntime -o scan
for m in E2B E4B 31B; do
  for d in 256 512; do
    ./scan "$d" scan "$m" > "$m-$d.csv" || exit 1
  done
done
```

重新编译 InfiniLM 后，用统一 performance 命令传入 `--device metax --graph`。检查每步报告为 `device_graph`、设备段为 1、主机段为 0。仅设置严格模式不能排除分段图。按文末稳定性测试顺序执行 eager、device_graph、host_replay，均加 `--device metax`。P0 对照用独立的 OFF 构建运行 mixed_graph。

C550 分片按设备名、Q 头数、KV 头数、头维、容量和左窗精确匹配。E2B、E4B 的 4096 缓存用滑窗 24、全局 8，31B 的 2048 缓存用滑窗 12、全局 3。其他布局回退到 1。仅在构造时查询设备。MACA 实测仍有相对 eager 的数值差异，保持默认关闭。

### Mars 分片扫描

模型将 num_splits 设为 0，交给 InfiniOps 根据设备和布局选择。回放时分片数固定。手动扫描由独立微基准完成。

```bash
INFINILM_REQUIRE_DEVICE_GRAPH=1 python scripts/gemma4_eval/run.py performance --device mars --graph \
  --model /data/models/gemma-4-E2B-it --eval-root /data/eval_gemma4 --output results/fa32-12
```

| Mars X203 布局 | 查询头 / KV 头 | 容量 | 滑窗 / 全局分片 |
| --- | --- | ---: | --- |
| E2B、E4B | 8 / 1 或 2 | 4096 | 32 / 12 |
| 31B | 32 / 滑窗 16、全局 4 | 2048 | 16 / 3 |

分片表按后端编译。Mars 需要同时定义 `WITH_MARS` 和 `INFINIOPS_MARS_HC_FLASH`，MetaX 需要同时定义 `WITH_METAX` 和 `INFINIOPS_METAX_MC_FLASH`。自动模式只在构造算子时查询设备名。设备型号、头数、头维、缓存容量或窗口与表中配置不匹配时，原生实现将 `num_splits` 设为 1。若未注册相应的原生实现，框架使用分段图。

在 InfiniOps 根目录执行下列命令复现单算子扫描。默认采用 E2B 的 8 个查询头、1 个 KV 头，缓存容量 4096。可用第三个参数指定 E4B（8 个查询头、2 个 KV 头、容量 4096）或 31B（32 个查询头、滑窗 16 个 KV 头、全局 4 个 KV 头、容量 2048）。窗口长度分别为 512 和 1024。每组只捕获一次，按不同有效长度回放，包括满缓存后重回 17。CSV 各列为头维、分片数、长度、工作区字节数、相对单分片最大绝对差和回放中位耗时（微秒）。退出码检查运行错误、非有限值和尾部保护区；检查数值差异还需查看 CSV。

```bash
g++ -std=c++17 -O2 -Isrc -I/opt/hpcc/include -L/opt/hpcc/lib tests/native_flash_splits.cc -lhcFlashAttn -lhcruntime -o scan
for s in 1 2 4 8 16 32 3 6 12 24; do
  for d in 256 512; do
    ./scan "$d" "$s" > "$d-$s.csv" || exit 1
  done
done
```

对 E4B 和 31B 分开扫描两种头维。scan 模式在一个进程中依次测试 10 个分片数，异常时立即停止，保留非零退出码和已有输出。可单独运行 `./scan 256 6 31B` 复核某一组合。

```bash
for model in E4B 31B; do
  for dim in 256 512; do
    ./scan "$dim" scan "$model" > "$model-$dim.csv" || exit 1
  done
done
```

单层耗时来自独立设备图回放，覆盖 hcFlashAttn 和分片归并，不含 QKV 投影、RoPE、KV 写入和输出投影。将滑窗和全局注意力的单层耗时分别乘以各自的层数，再将两项相加，可估算每步的注意力计算开销。完整图中不存在每层单独启动设备图的开销，且缓存状态不同，估算值须与模型实测分开报告。

### Mars X203 单行 BF16 GEMV 实验

生产路径使用 hcBLAS。自写 GEMV 仅保留在历史提交中，InfiniOps `a13b6ba` 可复现早期实验。当前微基准只比较厂商接口，在 InfiniOps 根目录编译。

```bash
htcc -std=c++17 -O3 -I/opt/hpcc/include tests/mars_gemv.cu -L/opt/hpcc/lib -lhcblas -o mars_gemv
```

#### P3 补测 · 直接调用 hcBLAS GEMV（2026-12-19）

Mars X203，HPCC 3.8.2.5。保留框架的 hcblasGemmStridedBatchedEx。使用上面的微基准可执行文件，运行 `for s in 42 43 44 45 46; do ./mars_gemv "$s" >"$s.csv" || exit 1; done`。另用 `/opt/hpcc/bin/hcTracer --odname trace ./mars_gemv 42` 检查内核。原始记录位于本地 `Mars_Graph_20261219/GEMV/vendor`。

BF16 输入和输出，单批，权重按列主序 [K,N] 转置，alpha=1、beta=0。按表头顺序测量，指针数组提前放入设备。表中单位为 µs，取五个种子各自耗时中位数的中位数。

| N × K | GEMM 自动 | hcblasTSTgemvStridedBatched | hcblasTSTgemvBatched |
| --- | ---: | ---: | ---: |
| 12288 × 1536 | 29.332 | 29.230 | 29.855 |
| 1536 × 6144 | 17.249 | 17.203 | 17.608 |
| 24576 × 1536 | 52.004 | 51.988 | 53.151 |
| 1536 × 12288 | 29.112 | 29.082 | 29.558 |
| 20480 × 2560 | 70.272 | 70.246 | 71.905 |
| 2560 × 10240 | 39.245 | 39.060 | 40.796 |
| 43008 × 5376 | 285.906 | 285.880 | 287.974 |
| 5376 × 21504 | 151.716 | 151.747 | 153.016 |

两种直接接口各 40 组输出均与 GEMM 基线逐元素数值一致。独立跟踪共 6264 次 GEMV，GEMM 与 Strided 的内核名、模板参数、grid 和 block 对应相同，含两种 down 形状上的 b16gemvt_wave_kernel。Strided 耗时变化 −0.47% 至 +0.02%，固定测试顺序下无法据此断言加速。指针数组版慢 0.72% 至 3.95%。本次仅测设备图内投影，不含整模型与 MACA。

### Mars Decode 性能跟踪

使用同一 Release SDK 编译和运行。下面命令针对 HPCC 3.8.2.5 单卡、单行、无其他 GPU 任务的原生 FA 图。E2B 与 E4B 使用容量 4096，31B 使用 2048。按实际路径指定 trace 文件。

```bash
export INFINILM_REQUIRE_DEVICE_GRAPH=1
P=scripts/gemma4_eval/mars_decode_profile.py
/opt/hpcc/bin/hcTracer --odname e4trace python "$P" probe /data/models/gemma-4-E4B-it --eval-root /data/eval_gemma4 --cache-len 4096
python "$P" report E4B e4trace/tracer_out-*.json E4B-profile.csv
```

分析器按相邻 hcGraphLaunch 分步，排除首次和无后续边界的末次。设备事件来自此版本的类别 1，时间戳单位纳秒。按内核名识别 FA、Norm、RoPE 等，按 Gemma 4 执行顺序区分 MLP、逐层嵌入、注意力投影和词表投影。若更改融合方式、后端或并发设置，请重新核验事件布局。跟踪中的启动间隔只用于分析，正式计时需关闭跟踪。

在 InfiniOps 根目录编译策略测试。以下命令分别检查两个后端开启和关闭原生 FA 的参数选择，不需要 GPU。

```bash
g++ -std=c++17 -Isrc -fsyntax-only -DWITH_MARS=1 -DINFINIOPS_MARS_HC_FLASH=1 tests/static_decode_policy.cc
g++ -std=c++17 -Isrc -fsyntax-only -DWITH_MARS=1 tests/static_decode_policy.cc
g++ -std=c++17 -Isrc -fsyntax-only -DWITH_METAX=1 tests/static_decode_policy.cc
g++ -std=c++17 -Isrc -fsyntax-only -DWITH_METAX=1 -DINFINIOPS_METAX_MC_FLASH=1 tests/static_decode_policy.cc
```

安装匹配的 InfiniRT 后，还可在 InfiniOps 根目录检查公共接口的头维、精度和批次限制。该测试只构造张量元数据，不申请设备内存。它不验证原生库是否已注册或回放结果是否正确。

```bash
g++ -std=c++17 -DNDEBUG -Isrc -I"$INFINI_ROOT/include" tests/static_decode_metadata.cc -L"$INFINI_ROOT/lib" -linfinirt -o check_decode_metadata
LD_LIBRARY_PATH="$INFINI_ROOT/lib:${LD_LIBRARY_PATH:-}" ./check_decode_metadata
```

## 沿一条请求读代码

| 位置 | 观察点 |
| --- | --- |
| python/infinilm/llm/model_runner/model_runner.py | enable_graph 传到原生推理引擎。静态缓存行数由 static_cache_capacity 控制。 |
| csrc/models/gemma4/gemma4_for_conditional_generation.cpp | single_row_decode_layout 声明每层真实 head_dim。零表示该层读其他层的 KV，没有自己的存储。E2B 的局部和全局头维分别是 256 和 512。 |
| csrc/engine/compiler/static_batching_compiler.cpp | compile 为 [1,1] 建立稳定输入，用 past=0、total=1 预热并录制。PrepareStateGuard 备份并恢复所有持有 KV 的层的第零槽。 |
| csrc/execution/submit.hpp 和 csrc/execution/graph/graph.cc | 区分算子录制、设备捕获和回放。DeviceOnly 算子缺少捕获资格时，严格模式报错。 |
| InfiniOps 的 src/native/cuda/{mars,metax}/ops | capture_safe 是具体实现的承诺。检查算子调用阶段是否在指定流提交、元数据是否在构造阶段就绪、工作区和指针是否稳定。GEMM 只放行单行、单批、beta=0 的 BF16 投影，Embedding 排除 max_norm。 |
| csrc/engine/rank_worker.cpp | 多 token prefill 没有匹配计划，走 eager。后续 decode 调 get_compiled，命中后调用 graph->run()。 |
| csrc/models/gemma4/gemma4_attention.cpp | QKV 投影、归一化和 RoPE 可录入设备段。P0 将非共享层的 K/V 一次写入设备图。显式主机段按本步长度提交 Gemm、Softmax、Gemm，输出固定地址供下一段的 O 投影读取。 |

## 手算一次跨窗

假设输入长度为 509，窗口为 512。Prefill 产生第一个输出，接下来每次 decode 消耗上一步生成的 token。每次都要刷新 input_ids 和 position_ids 所在的稳定缓冲区。缓存写入位置来自验证后的 past，不能拿 RoPE 的位置替代。

| past | 写入槽 | total | 滑窗读区间 | 全局读区间 |
| --- | --- | --- | --- | --- |
| 509 | 509 | 510 | [0,510) | [0,510) |
| 511 | 511 | 512 | [0,512) | [0,512) |
| 512 | 512 | 513 | [1,513) | [0,513) |

P0 复用 InfiniOps 的 `ReshapeAndCacheFlash`，语义对齐 vLLM 的 `_custom_ops.reshape_and_cache_flash`。在图预热和录制时，非共享层传入 BF16 K/V [1,H,D]、设备 int64 slot_mapping [1]，以及两块从 [1,H,S,D] 转为 [1,S,H,D] 的零拷贝视图。物理存储仍按头排列。auto 模式不量化，沿用框架静态后端的空 scale 描述。设备读取 slot 后按步幅写入 K 和 V，同一条流保证写后再读。单行时 slot 等于 past。GPU 不检查正数越界，依赖框架在提交前验证。只构建公共 API 的旧配置仍用主机调度的两次 Copy，须按设备使用 ops_mars_gemma4.json 或 ops_metax_gemma4.json 重编译并加载对应库。

共享层只读取源层的缓存。录制时若直接执行 narrow 并把生成的地址放进图，每次回放都会写入槽 0。现在 get_compiled 先验证 CPU 长度、行号和槽号，确认 total=past+1，再更新计划持有的 past。主机段执行时读取该值，重新构造视图。所有操作由同一 rank worker 串行调度。

另一个容易漏掉的问题是内存复用。InfiniRT 的 reusable_memory_pool.cc 中，pin 保证地址存在，逻辑使用者释放后该块可以再次分配。录制期间如果没为主机段的临时分数矩阵安排空间，回放中的申请可能覆盖跨段存活的 residual 或逐层输入。现在录制时就分配分数缓冲，回放只截取前 H×kv_len 个元素并 view 成分组形状。BF16 下每个滑窗层最多占 2×H×min(窗口,缓存长度) 字节，全局层为 2×H×缓存长度。以后若增加临时张量或算子 workspace，也要重新审查跨段生命周期。

## 在机器上复现

依照 scripts/gemma4_eval/README.md 构建对应后端。需包含 InfiniOps 工作区的捕获声明和 InfiniLM 工作区的模型改动。确认 Python 加载的是本次构建的动态库。下面的命令从仓库根目录执行。

```bash
export GEMMA4_DEVICE=mars  # MACA 环境改为 metax
export GEMMA4_E2B_MODEL_DIR=/data/models/gemma-4-E2B-it
python -m pytest -q test/models/gemma4/test_graph_decode.py
for mode in eager graph; do
    flags=()
    if [ "$mode" = graph ]; then flags+=(--graph); fi
    INFINILM_REQUIRE_DEVICE_GRAPH=1 python scripts/gemma4_eval/run.py performance \
        --device "$GEMMA4_DEVICE" --model "$GEMMA4_E2B_MODEL_DIR" \
        --eval-root /data/eval_gemma4 --modality text --output "results/$mode" "${flags[@]}"
done
```

E4B 可设置 GEMMA4_GRAPH_MODEL_DIR=/data/models/gemma-4-E4B-it 再运行测试。31B 在 64 GiB 上用较短缓存验证边界，命令如下。

```bash
GEMMA4_GRAPH_MODEL_DIR=/data/models/gemma-4-31B-it GEMMA4_GRAPH_CACHE_LEN=1280 \
    python -m pytest -q test/models/gemma4/test_graph_decode.py
```

测试读取配置中的 sliding_window 再构造提示，并核查实际分词长度。模板会改变输入长度，不能只数重复词。若新模板导致窗口断言失败，先观察分词后的长度，再调整提示长度以保证解码过程中跨窗。

打开 results/graph/performance.json。experiment.graph 表示用户开关，execution 才是实际执行情况。eager 是普通前向，host_replay 是仅回放录制算子，mixed_graph 是设备图和主机调度交替，device_graph 是全部设备段。生成 128 个 token 通常对应一次 prefill 和 127 次 decode。一次预热加三次测量应有 508 步图回放。严格模式可以拦截捕获失败，仍需看命中步数。

回归测试在同一模型上连续发短、跨窗、短三条请求，用贪心解码并强制各生成 16 个 token。逐步比较 token 和完整 logits，检查 45 次真实图回放。首 token 来自 prefill，单看它不能验证 decode。回归会读回 logits，性能测试不要开启这个观察器。

排错时取消严格模式，单独运行 INFINICORE_DISABLE_DEVICE_GRAPH_SEGMENTS=1 加 --graph。若 host_replay 也错，先核对输入更新、视图和内存复用。若只有设备图错，检查 provider 的流、同步、指针和生命周期。诊断完清掉该环境变量。不要把 capture 子命令当作图捕获开关，它保存的是精度对照数据。

## Mars 稳定性与边界回归

先运行 `test/models/gemma4/test_graph_decode.py`，在 E2B 上检查短请求、跨窗、超容量拒绝、恢复和连续长生成。严格对照逐元素检查 logits。原生 FA 与 eager 归约顺序不同。[已有实验](gemma4_experiments.md)中两种后端均未通过严格对照，不能只看首 token。InfiniOps 的 `tests/static_decode_replay.cc` 另外用标记行检查 1、2、511–514、1023–1026、1279、1280，最后回到 1、2。编译后分别传入 0、1、3、12、16、32，覆盖自动和手动分片。

整模型对照使用 `scripts/gemma4_eval/graph_stability.py`。准备两套 Python 包和配套动态库，OFF 对应默认分段图，ON 对应 hcFlashAttn。每个模型用新的结果目录，依次执行下列四个独立进程。相同模型、权重、缓存容量和素材必须保持不变。示例中的 ON 和 OFF 目录各含 python/infinilm/_lib，SDK 和驱动路径已配置。

```bash
set -e
for m in E2B E4B 31B; do
    cap=4096
    rounds=20
    if [ "$m" = E2B ]; then rounds=150; fi
    if [ "$m" = 31B ]; then cap=2048; fi
    for mode in eager mixed_graph device_graph host_replay; do
        pkg=OFF
        n=$rounds
        if [ "$mode" = device_graph ] || [ "$mode" = host_replay ]; then pkg=ON; fi
        if [ "$mode" = host_replay ]; then n=0; fi
        PYTHONPATH="$PWD/$pkg/python:$PYTHONPATH" \
        LD_LIBRARY_PATH="$PWD/$pkg/python/infinilm/_lib:$LD_LIBRARY_PATH" \
        python scripts/gemma4_eval/graph_stability.py "/data/models/gemma-4-$m-it" "$mode" \
            --cache-len "$cap" --rounds "$n" --eval-root /data/eval_gemma4 --output "results/stability/$m"
    done
done
```

每次请求核验实际输入长度、生成长度和 logits 有限性。同一路径重复请求比较全部 token 和 logits 摘要。每个图进程检查 prefill 次数和回放模式，短请求循环开始前、每 10 轮及结束时采样设备剩余显存。采样反映设备整体变化，不能证明不存在泄漏。

- `eager` 保存参考 logits。静态缓存最后一格写入后还能输出一个 token，该输出无需再次写入缓存。
- `mixed_graph` 要求与 eager 的 token 和 logits 完全一致。
- `device_graph` 要求恰好 1 个设备段、0 个主机段，且首步 logits 一致，记录相对 eager 的完整差异。查看 `same_tokens`、`same_logits` 和 `max_abs`。最大误差仅比较相同历史，包括首个分歧位置。脚本正常退出不代表通过严格数值回归。
- `host_replay` 在 ON 构建中保留录制的算子，禁用设备图段，检查与 `device_graph` 的输入、token 和 logits 摘要一致。张量计算仍在 GPU 上。

## 怎么拆分性能收益

在同一 Release 构建中，额外跑一次仅回放算子的对照。确保没有设置 INFINILM_REQUIRE_DEVICE_GRAPH。这个开关只用于诊断。

```bash
INFINICORE_DISABLE_DEVICE_GRAPH_SEGMENTS=1 python scripts/gemma4_eval/run.py performance \
    --device "$GEMMA4_DEVICE" --model "$GEMMA4_E2B_MODEL_DIR" \
    --eval-root /data/eval_gemma4 --modality text --graph --output results/host
```

把吞吐转为每步毫秒再相减。eager 到 host_replay 反映复用录制计划、缓冲区和算子实例的综合影响。host_replay 到 mixed_graph 反映设备段批量提交的增量收益。三组都要核对输入长度、输出长度和采样参数。计时包括 Python 处理，不能把差额直接当作单个 kernel 的耗时。检查 competition_length_match，输入不是 2048 时只做同机诊断。模型加载和图编译时间另看 model_load_ms。

## 后续工作

当前范围是 BF16、TP=1、静态单行、稠密模型。多模态编码与 prefill 仍走 eager，MoE、TP 和多行缓存没有启用此计划。[实验记录](gemma4_experiments.md) 跟踪验证状态。
