# Gemma 4 算子与模块对齐说明 (`modeling_gemma4.py` -> MetaX InfiniLM C++)

本文档记录 `model_type = gemma4` 在 InfiniLM 中的配置驱动（Config-Driven）C++ 实现与 HuggingFace `transformers/models/gemma4/modeling_gemma4.py` 的逐模块/逐算子对齐关系，所有 GPU 算子均通过 InfiniCore / InfiniOps 在 MetaX C500 (`metax`) 上原生执行（无算子级 CPU fallback）。

---

## 1. 支持的模型规格与配置驱动设计

单一套 C++ 模型代码（`csrc/models/gemma4/`）通过解析 `config.json`（`Gemma4Config`）兼容全部 Gemma 4 变体：

| 模型变体 | `text_config` 关键差异 | 多模态模态 |
| :--- | :--- | :--- |
| `gemma-4-E2B-it` | 35 层 (`hidden=1536`), `num_kv_shared_layers=20`, `use_double_wide_mlp=true`, `hidden_size_per_layer_input=256`, GQA `8/1` | Text + Vision + Audio |
| `gemma-4-E4B-it` | 42 层 (`hidden=2560`), `num_kv_shared_layers=18`, `use_double_wide_mlp=false`, `hidden_size_per_layer_input=256`, GQA `8/2` | Text + Vision + Audio |
| `gemma-4-31B-it` | 60 层 (`hidden=5376`), `num_kv_shared_layers=0`, `attention_k_eq_v=true` (full 层), `num_global_key_value_heads=4`, PLE=0 | Text + Vision |
| `gemma-4-26B-A4B-it` | MoE (`enable_moe_block=true`, 30 层, 128 专家 top-8, `moe_intermediate_size=704`, `attention_k_eq_v=true`, 视觉 `standardize=true`) | Text + Vision |

配置文件解析与构造：
- `csrc/models/gemma4/gemma4_config.hpp`, `csrc/models/gemma4/gemma4_config.cpp` (`Gemma4TextConfigData`, `Gemma4VisionConfigData`, `Gemma4AudioConfigData`)

---

## 2. 顶层多模态模型 (`Gemma4ForConditionalGeneration` / `Gemma4Model`)

对应 HF `Gemma4ForConditionalGeneration` 与 `Gemma4Model`：

| HF 模块 / 逻辑 | InfiniLM C++ 实现 | 关键对齐细节 |
| :--- | :--- | :--- |
| `Gemma4ForConditionalGeneration` | `csrc/models/gemma4/gemma4_for_conditional_generation.cpp` | `tie_word_embeddings=true` 时零拷贝复用 `text_model.embed_tokens.weight` 作为 `lm_head`（`dense_projection`）并执行 `final_logit_softcapping=30.0` (`Tanh` + 缩放)。 |
| 多模态 Scatter & PLE 次序 | `Gemma4Model::forward` (`gemma4_for_conditional_generation.cpp`) | 先按 `modality` 编码图像/音频并 scatter 到 `inputs_embeds` 占位 token，再对**融合后的 `inputs_embeds`** 调用 `compute_per_layer_inputs`（与 HF `project_per_layer_inputs` 严格一致）。 |
| Vision 双向注意力掩码 spans | `Gemma4ForConditionalGeneration::forward` -> `Gemma4TextModel` | 向 `Gemma4Attention` 传递图像 token `[start, end)` span，在视觉 token 区间内启用双向可见掩码。 |

---

## 3. 文本主干 (`Gemma4TextModel` / `Gemma4TextDecoderLayer`)

对应 HF `Gemma4TextModel`, `Gemma4TextDecoderLayer`, `Gemma4TextAttention`, `Gemma4TextMLP`, `Gemma4RMSNorm`, `Gemma4TextRotaryEmbedding`：

| HF 模块 / 算子 | InfiniLM 实现位置 | MetaX InfiniOps 原生算子 |
| :--- | :--- | :--- |
| `Gemma4TextScaledWordEmbedding` | `Gemma4TextModel::embed_tokens` (`gemma4_text.cpp`) | `Embedding` + `Mul` (`embed_scale = sqrt(hidden_size)`) |
| `embed_tokens_per_layer` + `per_layer_model_projection` (PLE) | `Gemma4TextModel::compute_per_layer_inputs` (`gemma4_text.cpp`) | `Embedding`, `Gemm`, `RMSNorm`, `Add`, `Mul` |
| `Gemma4RMSNorm` (带 weight 与无 scale 两种) | `infinilm::layers::RMSNorm` / `v_norm_ones_` (`gemma4_attention.cpp`, `gemma4_text.cpp`) | `RMSNorm` (`fused_add_rms_norm` / `rms_norm`) |
| `Gemma4TextRotaryEmbedding` (sliding `default` + full `proportional`) | `Gemma4RotaryCache` (`gemma4_attention.cpp`) | `RotaryEmbedding` (按 `layer_types` 与 `partial_rotary_factor=0.25` 预生成 cos/sin 表) |
| `Gemma4TextAttention` (sliding / full / KV sharing / `k_eq_v`) | `Gemma4Attention` (`gemma4_attention.cpp`) | `Gemm`, `RMSNorm`, `RotaryEmbedding`, `ReshapeAndCacheFlash`, `FlashAttention` / `CausalSoftmax` |
| `Gemma4TextMLP` (`gelu_pytorch_tanh` + 双倍宽 MLP) | `Gemma4MLP` (`gemma4_text.cpp`) | `Gemm`, `Gelu` (tanh 近似), `Mul` |
| `Gemma4TextRouter` (`enable_moe_block`) | `Gemma4TextRouter` (`gemma4_moe.cpp`) | `RMSNorm` (无 scale), `Mul` (`scale * d^-0.5`), `Gemm`, `TopkSoftmax` (带归一化), `per_expert_scale` 缩放 |
| `Gemma4TextExperts` (`enable_moe_block`, 128 专家 top-8) | `Gemma4TextExperts` (`gemma4_moe.cpp`) | Decode (`N=1`) 直接切片带权 `Gemm` + `Gelu(tanh)` + `Mul` + `Add`；Prefill (`N>1`) `Embedding` 聚集 -> 活跃专家 `Gemm` + `Gelu(tanh)` + `Mul` -> `Embedding` 还原 + `Gemm` K 维规约 |
| `post_feedforward_layernorm_1/2`, `pre_feedforward_layernorm_2` | `Gemma4DecoderLayer::forward` (`gemma4_text.cpp`) | `RMSNorm`, `Add` |
| `layer_scalar` & 残差连接 | `Gemma4DecoderLayer::forward` (`gemma4_text.cpp`) | `Mul`, `Add` |

---

## 4. 视觉编码器 (`Gemma4VisionModel` & `Gemma4MultimodalEmbedder`)

对应 HF `Gemma4VisionModel`, `Gemma4VisionPatchEmbedder`, `Gemma4VisionEncoderLayer`, `Gemma4VisionPooler`, `Gemma4ClippableLinear`：

| HF 模块 / 算子 | InfiniLM 实现 (`csrc/models/gemma4/gemma4_vision.cpp`) | MetaX InfiniOps 原生算子 |
| :--- | :--- | :--- |
| `Gemma4VisionPatchEmbedder` | `Gemma4VisionModel::forward` (patch 投影 + 2D 位置编码查表) | `Gemm`, `Embedding` / `Add` |
| `Gemma4VisionRotaryEmbedding` (2D RoPE) | `Gemma4VisionModel` 2D cos/sin + `RotaryEmbedding` | `RotaryEmbedding` |
| `Gemma4ClippableLinear` | `Gemma4ClippableLinear::forward` | `Gemm` + `Clip` (min/max clamp) |
| `Gemma4VisionAttention` (全双向注意力 + q/k/v norm) | `Gemma4VisionAttention::forward` | `Gemm`, `RMSNorm`, `Softmax`, `Mul` |
| `Gemma4VisionMLP` | `Gemma4VisionMLP::forward` | `Gemm`, `Gelu`, `Mul` |
| `Gemma4VisionPooler` (`pooling_kernel_size=3`) | `Gemma4VisionModel::forward` (空间平均池化 + `sqrt(hidden_size)` 缩放) | `Gemm` / `Mul` / 归约规整 |
| `Gemma4MultimodalEmbedder` | `Gemma4MultimodalEmbedder::forward` (`soft_emb_norm` + 无 bias 线性投影) | `RMSNorm`, `Gemm` |

---

## 5. 音频编码器 (`Gemma4AudioModel` & `embed_audio`)

对应 HF `Gemma4AudioModel`, `Gemma4AudioSubSampleConvProjection`, `Gemma4AudioLayer`, `Gemma4AudioAttention`, `Gemma4AudioLightConv1d`, `Gemma4AudioFeedForward`：

| HF 模块 / 算子 | InfiniLM 实现 (`csrc/models/gemma4/gemma4_audio.cpp`) | MetaX InfiniOps 原生算子 |
| :--- | :--- | :--- |
| `Gemma4AudioSubSampleConvProjection` | `Gemma4AudioSubSampleConvProjection` + `Gemma4AudioSubSampleLayer` (`2 x Conv2d stride=2` + `LayerNorm(bias=None)` + `ReLU` + `input_proj_linear`) | `Convolution`, `LayerNorm`, `Relu`, `Gemm` |
| `Gemma4AudioFeedForward` (FFN1 & FFN2, `residual_weight=0.5`) | `Gemma4AudioFeedForward` (`pre_layer_norm`, `Silu`, `Gemma4ClippableLinear`, `post_layer_norm`) | `RMSNorm`, `Gemm`, `Silu`, `Add`, `Mul` |
| `Gemma4AudioAttention` (Chunked Local Causal Rel-Pos Attention, `softcap=50.0`) | `Gemma4AudioAttention` (`per_dim_scale * softplus`, `relative_k_proj` 相对位置偏置, `tanh` logit softcap, chunked mask) | `Gemm`, `Softplus`/`Mul`, `Tanh`, `Softmax`, `Add` |
| `Gemma4AudioLightConv1d` (Causal Depthwise Separable Conv1d) | `Gemma4AudioLightConv1d` (`linear_start` GLU = `linear * sigmoid`, 左填充 causal depthwise `Conv1d(groups=1024)`, `RMSNorm`, `linear_end`) | `Gemm`, `Sigmoid`, `Mul`, `Convolution`, `RMSNorm`, `Add` |
| `output_proj` & `embed_audio` | `Gemma4AudioModel::output_proj` + `Gemma4MultimodalEmbedder` | `Gemm`, `RMSNorm` |

---

## 6. Python Processor 与多模态调度

- `python/infinilm/processors/gemma4_processor.py`: 封装 `transformers` `AutoProcessor` / `Gemma4Processor`，规范化 OpenAI `messages` 中的 `image_url` / `audio_url` 文档顺序，生成多模态 `inputs_embeds` 占位符、`mm_embeddings` 元数据（`modality = 1` 图像, `modality = 2` 音频）及 `get_mm_token_index_list`。
- `python/infinilm/multimodal/multimodal.py`: 实现 `_load_image` 与 `_load_audio`（优先 `scipy.io.wavfile` / `soundfile` 读取 16-bit WAV，并支持通过 `ffmpeg` 管线解码 MP3 等格式重采样至 16 kHz 单声道）。
- `python/infinilm/modeling_utils.py`: `_remap_gemma4` 保留多模态权重的原始前缀映射至 C++ 模块。

---

## 7. 零 CPU Fallback 验证方法

通过 `INFINI_OPS_TRACE_CALLS=1` 运行推理并统计设备调用分布，确保所有核函数仅出现在 `'metax'` 设备，无任何 `'cpu'` 算子回退：

```bash
INFINI_OPS_TRACE_CALLS=1 pytest -v test/models/gemma4/
```

---

## 8. C500 实测验证与官方评测汇总（BF16 / 静态 KV Cache）

- **零 CPU Fallback 核函数追踪**：`E2B` 图像（`{'metax': 11450}`）、`E2B` 音频（`{'metax': 94343}`）、`E4B` 图像（`{'metax': 24439}`）、`E4B` 音频（`{'metax': 133909}`）、`26B-A4B` 文本+图像（`{'metax': 71648}`）、`Qwen3-0.6B` 回归（`{'metax': 16454}`）均 **100% 命中 MetaX GPU**，0 CPU 回退。
- **官方 `/data/eval_gemma4` 评测（经 `inference_server.py`）**：
  - `gemma-4-E2B-it`: 文本 `18/20`、图像 `3/3`、音频 `2/2`；官方 Benchmark 中位数（128 tokens）文本 `1.41 s / 90.56 tok/s`，图像 `1.67 s / 76.86 tok/s`，音频 `1.70 s / 75.43 tok/s`。
  - `gemma-4-E4B-it`: 文本 `20/20`、图像 `3/3`、音频 `2/2`；官方 Benchmark 中位数（128 tokens）文本 `2.16 s / 59.26 tok/s`，图像 `2.37 s / 54.08 tok/s`，音频 `2.41 s / 53.17 tok/s`。
  - `gemma-4-26B-A4B-it`（MoE）: 文本 `20/20`、图像 `3/3`；官方 Benchmark 中位数（128 tokens）文本 `3.16 s / 40.49 tok/s`，图像 `3.50 s / 36.56 tok/s`；冷启动直跑 `LLM`（`258->128` `38.0 tok/s`、`1976->128` `32.6 tok/s`）。
  - `gemma-4-31B-it`（单卡 64GB `tie_word_embeddings` 零拷贝复用）: `256->128` 实测 `17.7 tok/s`（`TPOT 55.66 ms`）；2048 长序列受单卡 64GB 显存余量限制暂延后至多卡环境。

