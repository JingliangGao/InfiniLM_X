# Gemma 4 Decode 图捕获实验

目标是减少单 token 解码时主机向设备提交小算子的次数。先看每步是否真的回放了设备图，再对比输出和耗时。首版采用分段图，保留动态注意力。在 InfiniLM 中，Graph 包含两层操作。

1. 录制。模型正常调用 execution::submit，框架保存算子实例、参数、张量地址和工作区。这个阶段不会跑完整的数值计算。
2. 设备捕获。Graph::instantiate 按捕获能力分段，借助 InfiniRT 在同一条流上捕获连续的安全算子。Mars 使用 hcStreamBeginCapture，MetaX 使用 mcStreamBeginCapture。回放时 Graph::run 顺序启动设备图和需要主机调度的算子。主机只计算元数据、切片和调度，张量计算仍由设备完成。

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

P0 复用 InfiniOps 的 `ReshapeAndCacheFlash`，语义对齐 vLLM 的 `_custom_ops.reshape_and_cache_flash`。在图预热和录制时，非共享层传入 BF16 K/V [1,H,D]、设备 int64 slot_mapping [1]，以及两块从 [1,H,S,D] 转为 [1,S,H,D] 的零拷贝视图。物理存储仍按头排列。auto 模式不量化，沿用框架静态后端的空 scale 描述。设备读取 slot 后按步幅写入 K 和 V，同一条流保证写后再读。单行时 slot 等于 past。GPU 不检查正数越界，依赖框架在提交前验证。只构建公共 API 的旧配置仍用主机调度的两次 Copy，须用更新的 ops_metax_gemma4.json 重编译并加载对应库。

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

## 怎么拆分性能收益

在同一 Release 构建中，额外跑一次仅回放算子的对照。确保没有设置 INFINILM_REQUIRE_DEVICE_GRAPH。这个开关只用于诊断。

```bash
INFINICORE_DISABLE_DEVICE_GRAPH_SEGMENTS=1 python scripts/gemma4_eval/run.py performance \
    --device "$GEMMA4_DEVICE" --model "$GEMMA4_E2B_MODEL_DIR" \
    --eval-root /data/eval_gemma4 --modality text --graph --output results/host
```

把吞吐转为每步毫秒再相减。eager 到 host_replay 反映复用录制计划、缓冲区和算子实例的综合影响。host_replay 到 mixed_graph 反映设备段批量提交的增量收益。三组都要核对输入长度、输出长度和采样参数。计时包括 Python 处理，不能把差额直接当作单个 kernel 的耗时。检查 competition_length_match，输入不是 2048 时只做同机诊断。模型加载和图编译时间另看 model_load_ms。

## 后续工作

当前范围是 BF16、TP=1、静态单行、稠密模型。多模态编码与 prefill 仍走 eager，MoE、TP 和多行缓存没有启用此计划。[实验记录](gemma4_experiments.md) 跟踪验证状态。下一步可在 InfiniOps 提供读取设备端长度的静态 KV 注意力算子，保留分组查询、缩放 1.0、滑窗与共享 KV 语义，再测减少主机段的收益。
