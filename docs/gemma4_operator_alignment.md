# Gemma 4 算子与模块对齐说明 (`modeling_gemma4.py` -> MetaX InfiniLM C++)

本文档记录 `model_type = gemma4` 在 InfiniLM 中的配置驱动（Config-Driven）C++ 实现与 HuggingFace `transformers/models/gemma4/modeling_gemma4.py` 的逐模块/逐算子对齐关系。模型张量算子通过 InfiniCore / InfiniOps 提交到 MetaX。26B-A4B 可通过带 `RoutedExperts` 的 MetaX 构建在设备端完成专家分发，构建方式见 [统一评测说明](../scripts/gemma4_eval/README.md#c550-routed-experts-for-26b-a4b)。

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
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4TextRouter` (`enable_moe_block`) | `gemma4_moe.cpp` (`Gemma4TextRouter::forward`) | `hidden_states_2d [N, H]` | `topk_weights [N*K] (fp32)`, `topk_indices [N*K] (int32)` | `RmsNorm` (unscaled) -> `Mul` (`scale * H^-0.5`) -> `Gemm` (`proj`) -> `TopkSoftmax` (renormalize=true) -> `Embedding` + `Mul` (GPU 侧施加 `per_expert_scale`)。MetaX BF16 设备分发构建直接传递设备侧专家编号和权重。 |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4TextExperts` (`128 experts, top-8`) | `gemma4_moe.cpp` (`Gemma4TextExperts::forward`) | `hidden_states_2d [N, H]`, `routing` | `[N, H]` (`cfg.dtype`) | `RoutedExperts` 在设备端选择专家权重，保留 `Gelu(tanh) × up`。预填充在设备端分桶，解码直接按专家编号构造权重指针。最终沿 Top-K 顺序以 FP32 加权累加并转回 BF16。缺少设备端 `Cast` 或 `RoutedExperts` 时拒绝构造 MoE。 |

### 2.2 视觉编码器（Vision Encoder & Projection）

| 参考框架与文件路径 | 参考类 / 函数名 | InfiniLM 实现位置 | 输入参数与 shape | 输出 shape / dtype | MetaX 原生算子与语义说明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4VisionPatchEmbedder` | `gemma4_vision.cpp` (`Gemma4VisionPatchEmbedder::forward`) | `pixel_values [N_p, 3*P*P]`, `pos_x [N_p]`, `pos_y [N_p]` | `[N_p, H_v]` (`vcfg.dtype`) | `Mul`/`Add` (`2*x - 1`), `Gemm` (`input_proj`), `Embedding` (2D `position_embedding_table`), `Add`。 |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4VisionRotaryEmbedding` | `gemma4_vision.cpp` (`Gemma4VisionRotaryCache::apply_2d_inplace`) | `q/k [N_p, n_h, D_v]`, `pos_x`, `pos_y` | 就地 2D 旋转 | 两次调用 `RotaryEmbedding` 分别旋转前 `D_v/2`（x 维）与后 `D_v/2`（y 维），`max_pos=1024`。 |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4ClippableLinear` | `gemma4_vision.cpp` (`Gemma4ClippableLinear::forward`) | `hidden_states [..., D_in]` | `[..., D_out]` | `Gemm`，启用 `use_clipped_linears` 时在投影前后使用设备端 `Clip`，上下限来自各自的单元素权重。 |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4VisionAttention` / `Gemma4VisionMLP` / `Gemma4VisionPooler` | `gemma4_vision.cpp` (`Gemma4VisionModel::forward`) | `pixel_values`, `image_position_ids [N_p, 2]`, `patch_h`, `patch_w` | `[N_soft, H_v]` | `Gemm`, `RmsNorm`, `Softmax`, `Gelu("tanh")`, `Mul`, `Add`。池化采用均值权重 `Gemm` + `sqrt(H_v)` 缩放；`standardize=true` 时应用 `std_bias`/`std_scale`。 |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4MultimodalEmbedder` | `gemma4_vision.cpp` (`Gemma4MultimodalEmbedder::forward`) | `inputs_embeds [N_soft, H_mm]` | `[N_soft, H_text]` | unscaled `RmsNorm` + 无 bias `Gemm`（`embed_vision` / `embed_audio` 共用）。 |

### 2.3 音频编码器（Audio Conformer Encoder）

| 参考框架与文件路径 | 参考类 / 函数名 | InfiniLM 实现位置 | 输入参数与 shape | 输出 shape / dtype | MetaX 原生算子与语义说明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4AudioSubSampleConvProjection` | `gemma4_audio.cpp` (`Gemma4AudioSubSampleConvProjection`) | `input_features [T_mel, input_feat_size]`, `valid_t` | `[T_sub, H_a]` (`acfg.dtype`) | `Convolution` (`2 x Conv2d stride=2`), `LayerNorm`, `Relu`, `Gemm`。投影维度按 `input_feat_size` 经两层 stride-2 卷积公式推导。 |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4AudioAttention` | `gemma4_audio.cpp` (`Gemma4AudioAttention::forward`) | `hidden_states [T, H_a]`, `rel_pos_enc`, `blocked_mask [1, B_blk, chunk, ctx]` | `[T, H_a]` (`acfg.dtype`) | `Gemm`, `Mul`, `Add`, `Sigmoid`, `Softmax`。Chunked Local Causal Rel-Pos Attention + `softcap=50.0`；`blocked_mask` 使用非参数临时张量并按 head 广播。 |
| `transformers/models/gemma4/modeling_gemma4.py` | `Gemma4AudioLightConv1d` / `Gemma4AudioFeedForward` | `gemma4_audio.cpp` | `hidden_states [T, H_a]` | `[T, H_a]` (`acfg.dtype`) | `RmsNorm` (`acfg.rms_norm_eps`), `Gemm`, `Sigmoid`, `Mul`, 因果左填充 depthwise `Convolution`, `Silu`, `Add`。 |

---

### 2.4 计算布局与并行约束

- 使用可选的 `GeluTanhAndMul` 算子时，BF16 视觉 MLP（关闭裁剪）和文本共享 MLP 以一次投影生成 gate、up，再融合近似 GELU 和乘法，保留 GELU 输出的 BF16 舍入。视觉裁剪分支保留独立投影。
- Gemma 4 的连续 CPU 图像边界、网格尺寸由请求持有，直接用于主机侧调度。像素、位置编码和视觉特征仍在设备上处理。
- `RoutedExperts` 按 token 与 top-k 专家的分配记录并行计数和分配槽位，按逆映射取回结果，保持每个 token 的 top-k 求和顺序。权重切片复制时合并连续的尾部维度。
- 视觉塔保持各卡复制。关闭 `use_clipped_linears` 时，Q、K、V 的原始权重键分别写入一个融合投影的三个切片。开启裁剪时，三路投影需保留各自的输入和输出范围。两条路径均由 RMSNorm 输出连续的 `[heads, tokens, head_dim]`，二维 RoPE 通过转置视图原地更新 Q、K。
- 音频局部注意力的多块 K、V 窗口共用补零后的存储。用 `as_strided` 按块步长构造重叠视图，只读访问，并在批量矩阵乘法前一次性整理为连续布局。单块输入直接按头写入补零后的窗口。
- 26B-A4B 的专家默认采用张量并行（TP）。设中间维为 `I`，TP 数为 `P`，要求 `I % P == 0`。当 `P > 1` 时，加载器把 `gate_up_proj` 视为 `[E, 2, I, H]`，与 `down_proj [E, H, I]` 沿同一中间维切分。每卡保留全部专家和路由，计算本地 top-k 加权和，再在专家输出 RMSNorm 前执行一次求和归约。单卡保持原始权重布局。
- 通过 `moe_ep_backend="local_allreduce"` 和 `moe_ep_size=tensor_parallel_size=2` 启用 MetaX 专家并行。每层的 gate/up 和 down 沿专家轴切分。第 0 卡持有 0–63 号专家，第 1 卡持有 64–127 号专家。每卡仍对全部 128 个专家选 Top‑8，每个本地专家保留 704 维宽度。专家映射是初始化时下发的固定元数据，运行时的路由编号、分数和中间张量留在设备上。
- 同一 TP 组内复制输入，设备端将远端专家贡献记为零。局部结果在 RMSNorm 前通过 MCCL AllReduce 求和，单 token 解码继续合并共享 MLP 和专家输出的通信。该实现没有跨组 AllToAll。固定批次的矩阵乘仍可能计算填充槽，不能以专家数减半推断耗时减半。

### 2.5 C550 上的 26B 路由与残差

- 按[团队构建说明](../scripts/gemma4_eval/README.md)生成独立的 InfiniOps 源码补丁和算子配置。基于 `stable-infra` 固定版本选取队友实现，子模块指针保持不变。
- 加载阶段用 MetaX Cast 把专家缩放系数转为 FP32。无 PLE 的 BF16 MoE 层用 `ResidualAddScale` 在设备上读取每层缩放系数，先将残差和舍入为 BF16，再乘系数。缺少对应实现时保留原路径。
- 可选 `--fast-router` 在 128 选 8、无偏置和掩码、归一化的 BF16 路由上用 32 线程协作，每线程持有 4 个候选。保留完整 softmax 的求和顺序，同分时小编号优先，输出的槽位仍按 `rank * num_tokens + token` 编号。

### 2.6 方向 4、5 接口对照

参考 Transformers 5.24.1 的 `src/transformers/models/gemma4/modeling_gemma4.py`。下表列出本次实际使用的数据类型。T 表示 token 数，H 为 2816，E 为 128，K 为 8，I 为单卡专家中间维 704、TP2 每卡 352 或 EP2 每卡 704。算子文件均相对 InfiniOps 根目录。

| 算子及文件 | Transformers 参考类和方法 | 输入与属性 | 输出 | 语义说明 |
|---|---|---|---|---|
| `Cast`，`src/native/cuda/metax/ops/cast/kernel.h` | `Gemma4TextRouter.forward` | 专家缩放向量 [E] BF16 | [E] FP32 | 权重加载时一次转换。路由分数在选择后乘以专家缩放系数。 |
| `TopkSoftmax`，`src/native/cuda/metax/ops/topk_softmax/kernel.h` | `Gemma4TextRouter.forward` | [T,E] BF16 logits，无 bias 与 padding，renormalize 打开 | [T,K] FP32 权重、INT32 编号和槽位 | 先按完整专家轴做 softmax，再选择、归一化。同分优先小编号，与 PyTorch topk 的并列顺序可能不同。槽位是额外的调度信息。 |
| `RoutedExperts`，`src/base/routed_experts.h` | `Gemma4TextExperts.forward` | 输入 [T,H]、gate/up [E,2I,H]、down [E,H,I] 均为 BF16，分数 [T,K] FP32、编号 [T,K] INT32，激活 gelu_tanh | [T,H] BF16 | 默认 TP 每卡保留全部专家，用局部宽度计算后按 top-k 顺序累加。TP2 跨卡求和，舍入顺序可能与参考实现不同。 |
| `RoutedExperts` 的 EP 参数，`src/base/routed_experts.h` | `Gemma4TextExperts.forward`，映射约定参考 vLLM `vllm/model_executor/layers/fused_moe/fused_moe.py` 的 `fused_experts` | 同上，专家权重仅有本地 64 行，附加全局到本地的 `expert_map [128]` INT32 | 本地部分和 [T,H] BF16 | `-1` 表示远端，不重新归一化分数。映射为空时采用原编号。FP32 局部累加后转 BF16 再归约，生成序列可能有差异。 |
| `Clip`，`src/base/clip.h` | `Gemma4ClippableLinear.forward` | 输入或输出 [..., D] BF16，min、max 均为 [1] BF16 | [..., D] BF16 | 使用设备端张量边界，关闭裁剪时不调用。 |
| `Softplus`，`src/base/softplus.h` | `Gemma4AudioAttention.forward` | 由 per_dim_scale 转换的 [head_dim] FP32，beta=1、threshold=20 | [head_dim] FP32 | 加载后预计算，乘 Q 缩放因子，再转回模型类型。26B-A4B 无音频塔，音频用 E2B 回归。 |
| `GeluTanhAndMul`，`src/base/gelu_tanh_and_mul.h` | `Gemma4TextMLP.forward`、`Gemma4VisionMLP.forward` | 最后一维按 gate、up 拼接的 [...,2D] BF16 | [...,D] BF16 | GELU 使用 tanh 近似，乘法前按 BF16 舍入。视觉裁剪分支维持原独立投影。 |
| `ResidualAddScale`，`src/base/residual_add_scale.h` | `Gemma4TextDecoderLayer.forward` | 连续 input、residual 同形 [...,H] BF16 与单元素 BF16 scale | 原位更新 [...,H] BF16 residual | 加和先舍入再乘系数。仅在 MoE 且无逐层输入时使用，保持残差分支顺序。 |
| `TopkSoftmax` 与 `Embedding`，`src/base/topk_softmax.h` 和 `src/base/embedding.h` | `Gemma4TextRouter.forward` | [T,128] BF16 路由分数和 [128,1] FP32 缩放表 | 权重及缩放各 [T,8] FP32，编号和槽位各 [T,8] INT32 | MetaX 的 128 专家 Top-8 路由同类型输出分别使用一个 [2T,8] 分配中的两段，缩放查表时视为 [8T,1]。保留数值计算顺序。 |
| `Add`，`src/base/add.h` | `Gemma4VisionEncoderLayer.forward` | 视觉残差和分支输出 [T,D] BF16，D 为视觉隐藏维 | [T,D] BF16 | MetaX 上每次将和写回分支归一化输出，保留输入，避免为两次加法另分配结果。 |

共享 MLP 和专家输出需要各自的 RMSNorm。26B TP2 在单 token 时将两个局部结果分别写入 [2,H] 的两行，一次 AllReduce 后分别归一化。标准预填充和其他模型保持独立归约。在带完整追踪的 26B TP2 结果上运行 `python scripts/gemma4_eval/check_tp2_decode.py <trace.log>`，每个解码步骤、每卡应各有 30 条 5632 字节和 30 条 11264 字节的归约。

视觉分支使用同文件的 `Gemma4VisionAttention.forward` 作为参考。MetaX 的 16 头、头宽 72、BF16 非分组注意力保持原始 QK、Softmax 和 PV 顺序。PV 的输出使用 [T,16,72] 缓冲区的 [16,T,72] 视图，批次步长为 72，行步长为 1152，省去末尾的连续化复制。

## 3. Python Processor、Remapper 与多模态调度

- `python/infinilm/processors/gemma4_processor.py`: 封装 `transformers` `AutoProcessor` / `Gemma4Processor`，规范化 OpenAI `messages` 中的 `image_url` / `audio_url` 顺序，生成 `gemma4_mm_tensors` / `gemma4_mm_positions` / `gemma4_mm_grids` / `image_bound`（`modality = 1` 图像, `modality = 2` 音频）。
- `python/infinilm/multimodal/multimodal.py`: 实现 `_load_image` 与 `_load_audio`（优先 `scipy.io.wavfile` / `soundfile` 读取 WAV，并支持 `ffmpeg` 管线解码 MP3 等重采样至 16 kHz 单声道）。
- `python/infinilm/modeling_utils.py`: `_remap_gemma4` 过滤未使用的 KV-shared 权重与缺失模态塔权重，将 0-D 标量 (`layer_scalar` / `input_min` 等) 规范为 `{1}`，并按 `tie_word_embeddings` 处理 `lm_head.weight`。

---

## 4. 零 CPU Fallback 验证方法

在编译锁定版本的 InfiniOps 时，通过 `-DINFINI_OPS_OPS=/绝对路径/InfiniLM/docs/ops_metax_gemma4.json` 选择 [Gemma 4 MetaX 配置](ops_metax_gemma4.json)。
 `Convolution`、`LayerNorm`、`ReLU`、`SiLU`，以及 MoE 路由所需的 `TopkSoftmax` 均启用实现 0。运行测试时须加载此次构建的 `libinfiniops.so`。

通过 `INFINI_OPS_TRACE_CALLS=1` 运行文本、图文、音文及 MoE 单元测试，断言全部算子 `device_type` 集合严格等于 `{"metax"}`：

```bash
pytest -v test/models/gemma4/
```

---

## 5. 沐曦 C550 实测验证与官方评测汇总（BF16 / 静态 KV Cache）

以下数据均在双卡 **沐曦 C550 64 GB × 2** 环境下实测（分支 `dev-sangelege`，已验证零算子级 CPU fallback，`E2B`、 `E4B`、`31B`、`26B-A4B` 全路径通过）：

| 模型 | 配置与并行度 | 官方 `/data/eval_gemma4` 正确性 | 官方 Benchmark 中位数 (`128 tokens`) | 直跑 `InferEngine` 指标 (`256->128` / `2048->128`) |
| :--- | :--- | :--- | :--- | :--- |
| `gemma-4-E2B-it` | `tp=1` (单卡 C550) | Text **`18/20`**（※注：与 HF E2B 原版 greedy 输出 **`20/20`** 逐字一致）；Image **`3/3`**；Audio **`2/2`** | Text `1.196s` / **`107.05 tok/s`**<br>Image `1.341s` / **`95.45 tok/s`**<br>Audio `1.400s` / **`91.43 tok/s`** | `256->128`: TTFT `32.7ms`, TPOT `10.63ms`, Decode **`94.03 tok/s`**<br>`2048->128`: TTFT `214.9ms`, TPOT `10.28ms`, Decode **`97.24 tok/s`** |
| `gemma-4-E2B-it` | `tp=2` (双卡 C550) | 与 `tp=1` 一致 | — | `2048->128`: TTFT `136.1ms`, TPOT `10.74ms`, Decode **`93.13 tok/s`** (`Prefill 15050.7 tok/s`) |
| `gemma-4-E4B-it` | `tp=2` (双卡 C550) | Text **`20/20`**；Image 语义对齐 HF；Audio **`2/2`** | Text `1.599s` / **`80.04 tok/s`**<br>Image `1.762s` / **`72.64 tok/s`**<br>Audio `1.787s` / **`71.62 tok/s`** | `256->128`: TTFT `35.9ms`, TPOT `12.82ms`, Decode **`78.00 tok/s`**<br>`2048->128`: TTFT `197.7ms`, TPOT `13.19ms`, Decode **`75.84 tok/s`** |
| `gemma-4-31B-it` | `tp=2` (双卡 C550) | Text **`20/20`**；Image **`3/3`** | Text `4.160s` / **`30.77 tok/s`**<br>Image `4.259s` / **`30.05 tok/s`** | `256->128`: TTFT `102.3ms`, TPOT `33.14ms`, Decode **`30.18 tok/s`**<br>`2048->128`: TTFT `852.0ms`, TPOT `33.58ms`, Decode **`29.78 tok/s`** |
| `gemma-4-26B-A4B-it` (MoE) | `tp=1` (单卡 C550) | Text **`20/20`**；Image **`3/3`** | Text `2.764s` / **`46.31 tok/s`**<br>Image `2.973s` / **`43.06 tok/s`** | `256->128`: TTFT `293.5ms`, TPOT `21.40ms`, Decode **`46.72 tok/s`**<br>`2048->128`: TTFT `855.6ms`, TPOT `19.48ms`, Decode **`51.33 tok/s`** |

※ **E2B `18/20` 差异说明**：`text_prompts.json` 中 `text-007` 等 2 条对 E2B 原版 `transformers` 模型以 `temperature=0.0` greedy 推理会输出中文数字（如“四”）或简写变体，导致严格子串 `expected_contains` 未命中；我们已直接比对 HF E2B eager 参考输出与 InfiniLM greedy 输出，**20/20 逐条完全一致**，非推理精度缺陷。
