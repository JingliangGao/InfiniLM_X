# Gemma 4 算子与模块对齐说明 (`modeling_gemma4.py` -> MetaX InfiniLM C++)

本文档记录 `model_type = gemma4` 在 InfiniLM 中的配置驱动（Config-Driven）C++ 实现与 HuggingFace `transformers/models/gemma4/modeling_gemma4.py` 的逐模块/逐算子对齐关系。模型张量算子通过 InfiniCore / InfiniOps 提交到 MetaX。26B-A4B 可通过带 `RoutedExperts` 的 MetaX 构建在设备端完成专家分发，构建方式见 [统一评测说明](../scripts/gemma4_eval/README.md#c550-routed-experts-for-26b-a4b)。

## MetaX 26B 解码输出分数实验

| 对照项 | 参考实现 | 本仓库实现 |
|---|---|---|
| 输出分数限制 | Transformers 5.24.1，`transformers/models/gemma4/modeling_gemma4.py` 的 `Gemma4ForConditionalGeneration.forward` | `csrc/models/gemma4/gemma4_for_conditional_generation.cpp` 的末尾投影，调用 InfiniOps `src/base/logit_softcap.h` 中的 `LogitSoftcap` |
| 输入 | BF16 分数和模型配置 `final_logit_softcapping` | MetaX 上同一连续 BF16 输入与输出缓冲区，有限正数 `float cap`。形状为 `[B,S,V]`，分片词表宽度为本卡的 V |
| 输出及精度 | 依次计算 `logits / cap`、`tanh`、`* cap`，三步分别舍入为 BF16 | 相同形状、相同设备和数据类型。融合到一个设备核中并保留三个舍入点。原地写回，不提供梯度 |

实验默认关闭。团队固定的 InfiniOps 版本尚未提供该算子，默认构建清单保持不变。测试时，在框架仓库根目录为包含 `LogitSoftcap` 的 InfiniOps 生成独立清单。

```bash
profile_dir=$(mktemp -d)
python - "$profile_dir/metax-softcap.json" <<'PY'
import json
import sys
from pathlib import Path

ops = json.loads(Path("docs/ops_metax_gemma4.json").read_text(encoding="utf8"))
ops["logit_softcap"] = {"implementations": [0]}
Path(sys.argv[1]).write_text(json.dumps(ops, indent=2), encoding="utf8")
PY
```

将 `-DINFINI_OPS_OPS="$profile_dir/metax-softcap.json"` 传给实验版 InfiniOps 的 CMake 构建，再用同一 SDK 编译框架。在启动推理进程前设置 `INFINILM_GEMMA4_BF16_SOFTCAP=1`。仅 MetaX 上的 BF16 Gemma 4 MoE 启用此分支。旧 SDK、未注册的实现和其他设备保留原有设备计算路径。

评测记录中的环境变量表示请求的配置。请再通过算子跟踪确认 `LogitSoftcap` 实际执行。用 InfiniOps 的 `tests/test_logit_softcap.py` 验证舍入，整模对照另需固定输入词元、生成长度和 HF 配置。算子逐值相等不能证明图片的长序列全部相等。

## 26B 专家并行试验

参考 vLLM `vllm/model_executor/layers/fused_moe/fused_moe.py` 的 `fused_experts` 和 Transformers `transformers/models/gemma4/modeling_gemma4.py` 的 `Gemma4TextExperts`。两卡时按专家维均分两组权重，每卡保留 64 个完整专家。路由仍使用全局 128 个专家的 Top-8。设备端 `expert_map` 为 int32 [128]，远端专家映射为 -1。单卡调用不传映射，新版 Python 接口在 `ids` 后显式传 `None`。

每卡读取 BF16 隐藏态 [N,H]、权重 [64,2I,H] 和 [64,H,I]、FP32 权重分数及 int32 专家编号 [N,8]。支持 `kFp32ExpertPartials` 的算子输出 FP32 [N,H]，跨卡求和一次，设备端 `Cast` 转回 BF16 后进入归一化。只支持映射的旧算子先舍入为 BF16。两种方式都可能因加法顺序影响结果，不能由分片测试推断整模逐词一致或双卡提速。参见[评测参数和限制](../scripts/gemma4_eval/README.md#experimental-26b-expert-parallelism)。

---

## 1. 支持的模型规格与配置驱动设计

单一套 C++ 模型代码（`csrc/models/gemma4/`）通过解析 `config.json`（`Gemma4Config`）兼容全部 Gemma 4 变体：

| 模型变体 | `text_config` 关键差异 | 多模态模态 |
| :--- | :--- | :--- |
| `gemma-4-E2B-it` | 35 层 (`hidden=1536`), `num_kv_shared_layers=20`, `use_double_wide_mlp=true`, `hidden_size_per_layer_input=256`, GQA `8/1` | Text + Vision + Audio |
| `gemma-4-E4B-it` | 42 层 (`hidden=2560`), `num_kv_shared_layers=18`, `use_double_wide_mlp=false`, `hidden_size_per_layer_input=256`, GQA `8/2` | Text + Vision + Audio |
| `gemma-4-31B-it` | 60 层 (`hidden=5376`), `num_kv_shared_layers=0`, `attention_k_eq_v=true` (full 层), `num_global_key_value_heads=4`, PLE=0 | Text + Vision |
| `gemma-4-26B-A4B-it` | MoE (`enable_moe_block=true`, 30 层, 128 专家 + 共享 MLP, top-8, `moe_intermediate_size=704`, `attention_k_eq_v=true`, 视觉 `standardize=true`) | Text + Vision |

配置文件解析与构造：`csrc/models/gemma4/gemma4_config.hpp`、`csrc/models/gemma4/gemma4_config.cpp`（`Gemma4TextConfigData`, `Gemma4VisionConfigData`, `Gemma4AudioConfigData`）。

---

## 2. 算子与模块接口对照表（§7.6 对齐规范）

主参考实现：`transformers/models/gemma4/modeling_gemma4.py`。若 InfiniOps 未单独暴露某复合算子（如 proportional RoPE、`ClippableLinear`、Conformer chunked attention），则在 C++ 模型层按 `modeling_gemma4.py` 原始数学语义拆解为已有的标准 InfiniOps 算子组合，保持与上游一致的 dtype（`BF16` / `FP16` / `FP32`）、shape、layout 与缩放/掩码语义。

### 2.1 顶层与文本主干（Text Backbone & PLE & LM Head）

| 参考框架与文件路径 | 参考类 / 函数名 | InfiniLM 实现位置 | 输入参数与 shape | 输出 shape / dtype | MetaX 原生算子与语义对齐/差异说明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4ForConditionalGeneration` / `Gemma4Model.forward` | `gemma4_for_conditional_generation.cpp` (`Gemma4Model::forward`, `Gemma4ForConditionalGeneration::forward`) | `input_ids [1, S]` (`int32/64`), `position_ids [1, S]`, 可选多模态 `pixel_values`/`tgt_sizes`/`image_grid_thw`/`image_bound` | `logits [1, R, V]`, `hidden_states [1, S, H]` (`BF16`) | `Embedding`, `Add`, `Gemm`, `Sigmoid`, `Mul`。<br>1) `tie_word_embeddings=true` 时零拷贝复用 `embed_tokens`，`TP>1` 时按词表分片 `dense_projection` + `allgather_`；<br>2) `final_logit_softcapping=30.0` 按 `tanh(x/c)*c`（等价 `2c*sigmoid(2x/c)-c`）对齐；<br>3) 多模态先 scatter 再计算 PLE（与 HF `project_per_layer_inputs` 一致）。 |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4TextScaledWordEmbedding` | `gemma4_text.cpp` (`embed_tokens_unscaled`, `scale_inputs_embeds`) | `input_ids [B, S]` | `[B, S, H]` (`cfg.dtype`) | `Embedding`, `Mul` (`embed_scale = round_to_dtype(sqrt(H), dtype)`，与 HF BF16 常量取整语义一致)。 |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4TextModel.get_per_layer_inputs` / `project_per_layer_inputs` | `gemma4_text.cpp` (`Gemma4TextModel::compute_per_layer_inputs`) | `input_ids [B, S]`, `inputs_embeds [B, S, H]` | `[B, S, L, D_ple]` (`cfg.dtype`) | `Embedding`, `Gemm`, `RMSNorm`, `Add`, `Mul`。按 `1/sqrt(H)` 与 `1/sqrt(2)` 缩放后逐层切片输入 decoder；`ple_dim == 0`（31B/26B）完全跳过。 |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4RMSNorm` (`with_scale=True/False`) | `infinilm::layers::RMSNorm` / `v_norm_ones_` | `hidden_states [..., D]`, `eps` (`rms_norm_eps`) | 同输入 shape / dtype | `RmsNorm` / `FusedAddRmsNorm`。非缩放版本通过全 1 `weight` 在 GPU 上直接执行标准 `RmsNorm`。 |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4TextRotaryEmbedding` / `apply_rotary_pos_emb` | `gemma4_attention.cpp` (`Gemma4RotaryCache::apply_inplace`) | `x [B, S, n_heads, D]`, `positions_2d [B, S]` | 就地旋转 `[B, S, n_heads, D]` (`cfg.dtype`) | `RotaryEmbedding`。<br>`sliding_attention` 使用全维度 `default` RoPE (`theta=1e4`)；`full_attention` 使用 `proportional` p-RoPE（仅前 `partial_rotary_factor=0.25` 角度旋转，其余角度 `inv_freq=0` 对应 `cos=1, sin=0`），语义与 HF 完全一致。 |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4TextAttention` (sliding / full / KV sharing / `k_eq_v`) | `gemma4_attention.cpp` (`Gemma4Attention::forward`) | `position_ids [1, S]`, `hidden_states [1, S, H]`, `vision_spans` | `[1, S, H]` (`cfg.dtype`) | `Gemm`, `RmsNorm`, `RotaryEmbedding`, `Copy`, `Tril`/`Triu`/`Fill`, `Softmax`。<br>非共享且非 `k_eq_v` 层融合 `qkv_proj_` 一次投影；`scaling=1.0`（Q/K 经 RMSNorm）；`is_kv_shared` 层复用最近同类型非共享层的 `kv_cache_vec`；当前要求 `STATIC_ATTN` 与 `batch_size == 1`。 |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4TextMLP` (`gelu_pytorch_tanh`) | `gemma4_text.cpp` (`Gemma4MLP::forward`) | `hidden_states [B, S, H]` | `[B, S, H]` (`cfg.dtype`) | `Gemm`, `Gelu("tanh")`, `Mul`。融合 `gate_up_proj_` 单次投影，`use_double_wide_mlp && is_kv_shared` 时自动将中间维度翻倍；支持 `TP>=1` 列/行切分。 |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4TextRouter` (`enable_moe_block`) | `gemma4_moe.cpp` (`Gemma4TextRouter::forward`) | `hidden_states_2d [N, H]` | `device_scores [N, K] (fp32)`, `device_ids [N, K] (int32)` | `RmsNorm` (unscaled) -> `Mul` (`scale * H^-0.5`) -> `Gemm` (`proj`) -> `TopkSoftmax` (renormalize=true) -> `Embedding` + `Mul` (GPU 侧施加 `per_expert_scale`)。MetaX BF16 设备分发构建直接传递设备侧专家编号和权重。 |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4TextExperts` (`128 experts, top-8`) | `gemma4_moe.cpp` (`Gemma4TextExperts::forward`) | `hidden_states_2d [N, H]`, `routing` | `[N, H]` (`cfg.dtype`) | `RoutedExperts` 在设备端选择专家权重，保留 `Gelu(tanh) × up`。当 N × K ≤ 专家数时直接按路由编号选择输入和权重；其余情况在设备端按路由并行计数、分配槽位并按 16 行对齐。最终沿 Top-K 顺序以 FP32 加权累加并转回 BF16。MetaX 和 Mars 的设备路径要求 BF16 输入。启用专家并行时，阈值按本卡专家数计算，归约说明见上文的“26B 专家并行试验”。 |

### 2.2 视觉编码器（Vision Encoder & Projection）

| 参考框架与文件路径 | 参考类 / 函数名 | InfiniLM 实现位置 | 输入参数与 shape | 输出 shape / dtype | MetaX 原生算子与语义说明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4VisionPatchEmbedder` | `gemma4_vision.cpp` (`Gemma4VisionPatchEmbedder::forward`) | `pixel_values [N_p, 3*P*P]`, `pos_x [N_p]`, `pos_y [N_p]` | `[N_p, H_v]` (`vcfg.dtype`) | `Mul`/`Add` (`2*x - 1`), `Gemm` (`input_proj`), `Embedding` (2D `position_embedding_table`), `Add`。 |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4VisionRotaryEmbedding` | `gemma4_vision.cpp` (`Gemma4VisionRotaryCache::apply_2d_inplace`) | `q/k [N_p, n_h, D_v]`, `pos_x`, `pos_y` | 就地 2D 旋转 | 两次调用 `RotaryEmbedding` 分别旋转前 `D_v/2`（x 维）与后 `D_v/2`（y 维），`max_pos=1024`。 |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4ClippableLinear` | `gemma4_vision.cpp` (`Gemma4ClippableLinear::forward`) | `hidden_states [..., D_in]` | `[..., D_out]` | 线性投影前后调用 `Clip`，直接比较设备上的单元素上下界，避免 BF16 大幅越界时的减法消去。 |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4VisionAttention` / `Gemma4VisionMLP` / `Gemma4VisionPooler` | `gemma4_vision.cpp` (`Gemma4VisionModel::forward`) | `pixel_values`, `image_position_ids [N_p, 2]`, `patch_h`, `patch_w` | `[N_soft, H_v]` | `Gemm`, `RmsNorm`, `Softmax`, `Gelu("tanh")`, `Mul`, `Add`。池化采用均值权重 `Gemm` + `sqrt(H_v)` 缩放；`standardize=true` 时应用 `std_bias`/`std_scale`。 |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4MultimodalEmbedder` | `gemma4_vision.cpp` (`Gemma4MultimodalEmbedder::forward`) | `inputs_embeds [N_soft, H_mm]` | `[N_soft, H_text]` | unscaled `RmsNorm` + 无 bias `Gemm`（`embed_vision` / `embed_audio` 共用）。 |

### 2.3 音频编码器（Audio Conformer Encoder）

| 参考框架与文件路径 | 参考类 / 函数名 | InfiniLM 实现位置 | 输入参数与 shape | 输出 shape / dtype | MetaX 原生算子与语义说明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4AudioSubSampleConvProjection` | `gemma4_audio.cpp` (`Gemma4AudioSubSampleConvProjection`) | `input_features [T_mel, input_feat_size]`, `valid_t` | `[T_sub, H_a]` (`acfg.dtype`) | `Convolution` (`2 x Conv2d stride=2`), `LayerNorm`, `Relu`, `Gemm`。投影维度按 `input_feat_size` 经两层 stride-2 卷积公式推导。 |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4AudioAttention` | `gemma4_audio.cpp` (`Gemma4AudioAttention::forward`) | `hidden_states [T, H_a]`, `rel_pos_enc`, `blocked_mask [1, B_blk, chunk, ctx]` | `[T, H_a]` (`acfg.dtype`) | `Gemm`, `Mul`, `Add`, `Sigmoid`, `Softmax`。加载后在设备执行 `Cast`、FP32 `Softplus(beta=1, threshold=20)`、跨头广播乘法及回转模型 dtype。Chunked Local Causal Rel-Pos Attention + `softcap=50.0`；`blocked_mask` 使用非参数临时张量并按 head 广播。 |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4AudioLightConv1d` / `Gemma4AudioFeedForward` | `gemma4_audio.cpp` | `hidden_states [T, H_a]` | `[T, H_a]` (`acfg.dtype`) | `RmsNorm` (`acfg.rms_norm_eps`), `Gemm`, `Sigmoid`, `Mul`, 因果左填充 depthwise `Convolution`, `Silu`, `Add`。 |

---

## 3. Python Processor、Remapper 与多模态调度

- `python/infinilm/processors/gemma4_processor.py`: 封装 `transformers` `AutoProcessor` / `Gemma4Processor`，规范化 OpenAI `messages` 中的 `image_url` / `audio_url` 顺序，生成 `gemma4_mm_tensors` / `gemma4_mm_positions` / `gemma4_mm_grids` / `image_bound`（`modality = 1` 图像, `modality = 2` 音频）。
- `python/infinilm/multimodal/multimodal.py`: 实现 `_load_image` 与 `_load_audio`（优先 `scipy.io.wavfile` / `soundfile` 读取 WAV，并支持 `ffmpeg` 管线解码 MP3 等重采样至 16 kHz 单声道）。
- `python/infinilm/modeling_utils.py`: `_remap_gemma4` 过滤未使用的 KV-shared 权重与缺失模态塔权重，将 0-D 标量 (`layer_scalar` / `input_min` 等) 规范为 `{1}`，并按 `tie_word_embeddings` 处理 `lm_head.weight`。

---

## 4. 零 CPU Fallback 验证方法

在编译锁定版本的 InfiniOps 时，通过 `-DINFINI_OPS_OPS=/绝对路径/InfiniLM/docs/ops_metax_gemma4.json` 选择 [Gemma 4 MetaX 配置](ops_metax_gemma4.json)。
 `Convolution`、`LayerNorm`、`ReLU`、`SiLU`，以及 MoE 路由所需的 `TopkSoftmax` 均启用实现 0。运行测试时须加载此次构建的 `libinfiniops.so`。

按[构建说明](../scripts/gemma4_eval/README.md#c550-routed-experts-for-26b-a4b)安装配套 InfiniOps。通过 `INFINI_OPS_TRACE_CALLS=1` 运行文本、图文、音文及 MoE 单元测试，断言全部算子 `device_type` 集合严格等于 `{"metax"}`：

```bash
pytest -v test/models/gemma4/
```

---

同时检查音频的 `Cast`、`Softplus`、`Clip` 和 MoE 的 `RoutedExperts` 调用。设备类型断言无法排除普通 C++ 的主机计算，需结合加载后、预填充和解码阶段的传输记录逐项核查。

## 5. 历史数据 · 沐曦 C550 实测验证与官方评测汇总（BF16 / 静态 KV Cache）

以下数据均在双卡 **沐曦 C550 64 GB × 2** 环境下实测（分支 `dev-sangelege`，不作为本次设备算子修改的验收结果）：

| 模型 | 配置与并行度 | 官方 `/data/eval_gemma4` 正确性 | 官方 Benchmark 中位数 (`128 tokens`) | 直跑 `InferEngine` 指标 (`256->128` / `2048->128`) |
| :--- | :--- | :--- | :--- | :--- |
| `gemma-4-E2B-it` | `tp=1` (单卡 C550) | Text **`18/20`**（※注：与 HF E2B 原版 greedy 输出 **`20/20`** 逐字一致）；Image **`3/3`**；Audio **`2/2`** | Text `1.196s` / **`107.05 tok/s`**<br>Image `1.341s` / **`95.45 tok/s`**<br>Audio `1.400s` / **`91.43 tok/s`** | `256->128`: TTFT `32.7ms`, TPOT `10.63ms`, Decode **`94.03 tok/s`**<br>`2048->128`: TTFT `214.9ms`, TPOT `10.28ms`, Decode **`97.24 tok/s`** |
| `gemma-4-E2B-it` | `tp=2` (双卡 C550) | 与 `tp=1` 一致 | — | `2048->128`: TTFT `136.1ms`, TPOT `10.74ms`, Decode **`93.13 tok/s`** (`Prefill 15050.7 tok/s`) |
| `gemma-4-E4B-it` | `tp=2` (双卡 C550) | Text **`20/20`**；Image 语义对齐 HF；Audio **`2/2`** | Text `1.599s` / **`80.04 tok/s`**<br>Image `1.762s` / **`72.64 tok/s`**<br>Audio `1.787s` / **`71.62 tok/s`** | `256->128`: TTFT `35.9ms`, TPOT `12.82ms`, Decode **`78.00 tok/s`**<br>`2048->128`: TTFT `197.7ms`, TPOT `13.19ms`, Decode **`75.84 tok/s`** |
| `gemma-4-31B-it` | `tp=2` (双卡 C550) | Text **`20/20`**；Image **`3/3`** | Text `4.160s` / **`30.77 tok/s`**<br>Image `4.259s` / **`30.05 tok/s`** | `256->128`: TTFT `102.3ms`, TPOT `33.14ms`, Decode **`30.18 tok/s`**<br>`2048->128`: TTFT `852.0ms`, TPOT `33.58ms`, Decode **`29.78 tok/s`** |
| `gemma-4-26B-A4B-it` (MoE) | `tp=1` (单卡 C550) | Text **`20/20`**；Image **`3/3`** | Text `2.764s` / **`46.31 tok/s`**<br>Image `2.973s` / **`43.06 tok/s`** | `256->128`: TTFT `293.5ms`, TPOT `21.40ms`, Decode **`46.72 tok/s`**<br>`2048->128`: TTFT `855.6ms`, TPOT `19.48ms`, Decode **`51.33 tok/s`** |

※ **E2B `18/20` 差异说明**：`text_prompts.json` 中 `text-007` 等 2 条对 E2B 原版 `transformers` 模型以 `temperature=0.0` greedy 推理会输出中文数字（如“四”）或简写变体，导致严格子串 `expected_contains` 未命中；我们已直接比对 HF E2B eager 参考输出与 InfiniLM greedy 输出，**20/20 逐条完全一致**，非推理精度缺陷。

## 6. CPU 与 NVIDIA 可选融合路径

以下对照以 Transformers 5.20.2 的 `transformers/models/gemma4/modeling_gemma4.py` 为准。T 表示 FP16、BF16 或 FP32，输入与输出同设备。N 是 token 数，H 是查询头数，G 是 KV 头数，D 是头维度，S 是已选取的缓存长度，X 表示末维是隐藏维度的张量。R 表示带给定权重和 epsilon 的 RMSNorm。GELU 使用 tanh 近似。

| InfiniOps 算子 | HF 类或函数 | InfiniLM 调用位置 | 输入参数 | 输出及语义 |
| --- | --- | --- | --- | --- |
| GeluTanhAndMul | Gemma4TextMLP.forward | `gemma4_text.cpp` | gate 与 up 拼成 [...,2F] | [...,F] T，GELU(gate) × up |
| GeluTanhMul | Gemma4TextExperts.forward、Gemma4TextDecoderLayer.forward | `gemma4_moe.cpp`、`gemma4_text.cpp` | 两个 X | X T，允许复用 gate 存储 |
| GemvGateUpGeluTanhMul | Gemma4TextMLP.forward | `gemma4_text.cpp` | 单向量 [K]，两份无偏置权重 [F,K] | [F] T，合并两次投影和门控 |
| GemvGeluTanhMul | Gemma4TextDecoderLayer.forward | `gemma4_text.cpp` | 单向量 [K]，权重 [F,K]，up [F] | [F] T，合并一次投影与逐层输入门控 |
| FusedRmsNormAdd | Gemma4RMSNorm.forward、Gemma4TextDecoderLayer.forward | `rmsnorm.cpp` | x、残差 r、可选权重、epsilon | r 原位更新为 r + R(x)，X T |
| FusedAddRmsNormScale | Gemma4TextDecoderLayer.forward | `rmsnorm.cpp` | x、r、可选权重、epsilon、scale | r 原位更新为 (x+r) × scale，x 更新为 R(r)，均为 X T |
| FusedRmsNormAddRmsNorm | Gemma4TextDecoderLayer.forward | `gemma4_text.cpp` | x、r、两份权重、两个 epsilon、scale | r 更新为 (r+R1(x)) × scale，输出 R2(r)，均为 X T |
| FusedQkvNormRopeCache | Gemma4TextAttention.forward、apply_rotary_pos_emb | `gemma4_attention.cpp` | Q [N,H,D]、权重、可选 K [N,G,D] 及权重、可选 V [N,G,D]、旋转表 [P,D]、位置 int64[N]、epsilon、缓存偏移 | 依次传入可写的 K/V 缓存 [G,容量,D] 和 Q 输出 [N,H,D]，均为 T。共享 KV 时只计算 Q |
| FusedDecodeAttention | Gemma4TextAttention.forward、eager_attention_forward | `gemma4_attention.cpp` | Q [H,D]、K/V [G,S,D]、scale | 单步输出 [H,D] T。调用方已选定窗口，S 超过 4096 时沿用分步计算 |

### 构建及验证边界

- [NVIDIA 融合构建清单](ops_nvidia_gemma4_fusion.json) 供构建配套 InfiniOps 时作为 `INFINI_OPS_OPS` 使用。生成的头文件和运行时动态库须来自同一次构建。老 SDK 缺少融合接口或当前设备未注册相应实现时使用原有设备算子。QKV 接口通过 `INFINI_OPS_FUSED_QKV_NORM_ROPE_CACHE_OUTPUTS_LAST` 识别。更新 SDK 后重新构建框架。
- MetaX 仍使用原设备路径。三仓各自的构建、格式化、测试和子模块指针独立维护。此表没有给出 C550 性能数据。
- 多行静态缓存要求明确指定物理行。位置决定旋转表行，缓存偏移决定写入起点。调用方应提供有效位置。动态位置越界时算子跳过该 token 的写入。不同 dtype 的 KV 缓存会被拒绝。
- NVIDIA 低精度视觉 RoPE 仅在配套实现 1 存在时选择逐项舍入。单 KV 头预填充按查询头分批，K 和 V 通过只读视图共享存储。
- 对照时记录注意力与专家后端。Transformers 的 `attn_implementation="eager"` 与 `transformers/integrations/moe.py` 中的 `grouped_mm_experts_forward` 可同时启用。具有 Cast 实现的 CPU 和 NVIDIA 分组路径保留 FP32 路由权重，以 Top-K 顺序用 FP32 累加后再转换。该路径仍有主机分桶。MetaX 的 RoutedExperts 路径单独验证。
- 逐 token 结果需标明 HF 和框架是否使用 KV 缓存。比较完整生成序列，包括提前停止和多余 token。执行 `python -m pytest -q -rs test/runtime/test_checkpoint_raw_loading.py test/runtime/test_chunked_prefill_sched.py test/models/gemma4`，缺少权重导致的跳过单独列出。

## 7. 26B 视觉与单步解码的可选路径

参考文件均为 `transformers/models/gemma4/modeling_gemma4.py`。环境开关见
[`scripts/gemma4_eval/README.md`](../scripts/gemma4_eval/README.md#optional-native-execution-settings)。

| Transformers 参考 | 框架文件与入口 | 输入 | 输出 | 计算差异和限制 |
| --- | --- | --- | --- | --- |
| `Gemma4VisionAttention.forward` | `csrc/models/gemma4/gemma4_vision.cpp` 视觉注意力 | 隐状态、Q/K/V 权重、二维位置 | 同形视觉隐状态，保留原类型 | 合并无裁剪的线性投影，按图独立计算注意力。相邻两张 BF16 图须网格一致，注意力分数合计上限 512 MiB。Mars 按单图行数执行前馈投影，保留 BF16 矩阵乘法的归约顺序 |
| `Gemma4TextAttention.forward` | `csrc/models/gemma4/gemma4_attention.cpp` 中的 `FusedQkvNormRopeCache` | Q、可选 K/V、归一化权重、RoPE 表、位置、epsilon、缓存偏移和可写缓存 | Q 为 [1,H,D]，沿用输入类型，原位更新独立层的 K/V | Mars/MetaX 单步解码需配套的缓存后置接口，图捕获沿用动态槽位路径 |
| `Gemma4TextRouter.forward` 和 `Gemma4TextDecoderLayer.forward` | `csrc/models/gemma4/gemma4_moe.cpp` 中的 `FusedRouterExpertNorm` | BF16 输入 [1,H]、两组 BF16 权重 [H]、FP32 epsilon 和缩放系数 | 路由及专家两份 BF16 [1,H] | 共享 FP32 平方和，保留两条路径各自的舍入点。路由选择和专家计算另行执行 |
| `Gemma4TextExperts.forward` 和 `Gemma4TextDecoderLayer.forward` | `gemma4_moe.cpp` 中的 `RoutedExperts` 和 `gemma4_text.cpp` 中的共享 MLP | BF16 [N,H]、路由编号及权重 [N,K]、本卡专家权重、可选 int32 专家映射 [G] | 局部和 [N,H]，支持对应能力的多卡实现保留 FP32，归约后返回 BF16 [N,H] | 按专家切分检查 `kFp32ExpertPartials`，按中间维切分检查 `kFp32WidthPartials`。映射值 -1 表示本卡不计算该专家，沿 Top-K 顺序累加与 HF eager 的逐专家顺序可能不同 |

单步 BF16 解码在 Mars 或 MetaX 上启用 `INFINILM_GEMMA4_DEVICE_DECODE=1` 且有并行通信组、未进行图捕获时，共享 MLP 的本地投影和专家部分和分别写入 [2,H] 的两行。若专家部分和为 FP32，共享行从 BF16 精确扩展到 FP32。一次 AllReduce 分别对两行跨卡求和，转回 BF16 后各自归一化。每层减少一次通信调用，单次载荷增大。用 `test/models/gemma4/test_parallel_decode.py` 检查两种切分下每张卡的通信次数、字节数和生成词元。

分块 FP32 softmax 与视觉池化用于核查低精度归约误差。请分别保存 HF eager 与框架的提示词 ID、生成 ID 和首次分歧位置。相同的多图合批结果只说明该开关的前后差异，完整 26B 仍须单独比对。
