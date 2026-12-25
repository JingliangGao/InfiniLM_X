#include "gemma4_vision.hpp"
#include "gemma4_precision.hpp"

#include "../../utils.hpp"
#include "../models_registry.hpp"
#include "gemma4_ops.hpp"
#include "runtime/custom_types.h"
#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"
#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <vector>

#include <cstdlib>
#include <cstring>
#include <tuple>

namespace infinilm::models::gemma4 {
namespace {

infinilm::runtime::Tensor gpu_fill_scalar(infinilm::runtime::Runtime &runtime,
                                          double value,
                                          infinilm::runtime::DataType dtype) {
    auto t = infinilm::runtime::Tensor::empty(runtime, {1}, dtype);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
        t, value, t);
    return t;
}

infinilm::runtime::Tensor gpu_fill_shape(infinilm::runtime::Runtime &runtime,
                                         const std::vector<size_t> &shape,
                                         double value,
                                         infinilm::runtime::DataType dtype) {
    auto t = infinilm::runtime::Tensor::empty(runtime, shape, dtype);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
        t, value, t);
    return t;
}

infinilm::runtime::Tensor gpu_add(infinilm::runtime::Runtime &runtime,
                                  const infinilm::runtime::Tensor &a,
                                  const infinilm::runtime::Tensor &b) {
    std::vector<size_t> out_shape = a->shape();
    auto out = infinilm::runtime::Tensor::empty(runtime, out_shape, a->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
        a, b, out);
    INFINILM_TRACE_OP(Add, out);
    return out;
}

infinilm::runtime::Tensor gpu_add_broadcast(infinilm::runtime::Runtime &runtime,
                                            const infinilm::runtime::Tensor &a,
                                            const infinilm::runtime::Tensor &scalar_1d) {
    std::vector<size_t> b_shape(a->ndim(), 1);
    return gpu_add(runtime, a, scalar_1d->view(b_shape));
}

infinilm::runtime::Tensor gpu_mul_scalar(infinilm::runtime::Runtime &runtime,
                                         const infinilm::runtime::Tensor &a,
                                         double alpha) {
    auto out = infinilm::runtime::Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        a, alpha, out);
    return out;
}

infinilm::runtime::Tensor gpu_mul(infinilm::runtime::Runtime &runtime,
                                  const infinilm::runtime::Tensor &a,
                                  const infinilm::runtime::Tensor &b) {
    auto out = infinilm::runtime::Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        a, b, out);
    return out;
}

infinilm::runtime::Tensor gpu_gelu_tanh(infinilm::runtime::Runtime &runtime,
                                        const infinilm::runtime::Tensor &a) {
    auto out = infinilm::runtime::Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Gelu>(
        runtime, infini::ops::Gelu::DefaultConfig(runtime.device().type()),
        a, std::string("tanh"), out);
    return out;
}

infinilm::runtime::Tensor gpu_rmsnorm_unscaled(infinilm::runtime::Runtime &runtime,
                                               const infinilm::runtime::Tensor &x,
                                               const infinilm::runtime::Tensor &ones,
                                               double eps) {
    auto out = infinilm::runtime::Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::RmsNorm>(
        runtime, infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
        x, ones, static_cast<float>(eps), out);
    INFINILM_TRACE_OP(RMSNorm, out);
    return out;
}

infinilm::runtime::Tensor gpu_gemm(infinilm::runtime::Runtime &runtime,
                                   const infinilm::runtime::Tensor &a,
                                   const infinilm::runtime::Tensor &b,
                                   const std::vector<size_t> &out_shape) {
    auto out = infinilm::runtime::Tensor::empty(runtime, out_shape, a->dtype());
    const auto selected = infini::ops::Gemm::DefaultConfig(runtime.device().type());
    infini::ops::GemmConfig gemm_config{infini::ops::GemmConfig::Fp32Precision::DefaultFast};
    gemm_config.set_implementation_index(selected.implementation_index());
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        gemm_config, a, b,
        std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{1.0F},
        std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, out);
    INFINILM_TRACE_OP(Gemm, out);
    return out;
}

// Device comparisons preserve BF16 bounds even when the input dwarfs the bound.
infinilm::runtime::Tensor cast_if_needed(infinilm::runtime::Runtime &runtime,
                                         const infinilm::runtime::Tensor &input, infinilm::runtime::DataType dtype) {
    if (input->dtype() == dtype) {
        return input;
    }
    auto out = infinilm::runtime::Tensor::empty(runtime, input->shape(), dtype);
    submit_required<infini::ops::Cast>(runtime, "Cast", input, out);
    return out;
}

infinilm::runtime::Tensor gpu_clip(infinilm::runtime::Runtime &runtime,
                                   const infinilm::runtime::Tensor &x,
                                   const infinilm::runtime::Tensor &lo,
                                   const infinilm::runtime::Tensor &hi) {
    using Tensor = infinilm::runtime::Tensor;
    auto out = Tensor::empty(runtime, x->shape(), x->dtype());
    submit_required<infini::ops::Clip>(runtime, "Clip",
                                       x, std::optional<Tensor>{lo}, std::optional<Tensor>{hi}, out);
    return out;
}

} // namespace

Gemma4ClippableLinear::Gemma4ClippableLinear(infinilm::runtime::Runtime &runtime,
                                             size_t in_features,
                                             size_t out_features,
                                             bool use_clipped_linears,
                                             infinilm::runtime::DataType dtype)
    : use_clipped_linears_(use_clipped_linears) {
    linear_ = this->bind_child(
        "linear",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, in_features, out_features, false, dtype));
    if (use_clipped_linears_) {
        require_provider<infini::ops::Clip>(runtime, "Clip");
        input_min_ = infinilm::weights::Weight(runtime, {1}, dtype);
        input_max_ = infinilm::weights::Weight(runtime, {1}, dtype);
        output_min_ = infinilm::weights::Weight(runtime, {1}, dtype);
        output_max_ = infinilm::weights::Weight(runtime, {1}, dtype);
        this->bind_weight("input_min", input_min_);
        this->bind_weight("input_max", input_max_);
        this->bind_weight("output_min", output_min_);
        this->bind_weight("output_max", output_max_);
    }
}

infinilm::runtime::Tensor Gemma4ClippableLinear::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
    auto x = hidden_states;
    if (use_clipped_linears_) {
        x = gpu_clip(runtime, x, input_min_.tensor(), input_max_.tensor());
    }
    auto out = linear_->forward(runtime, x);
    if (use_clipped_linears_) {
        out = gpu_clip(runtime, out, output_min_.tensor(), output_max_.tensor());
    }
    return out;
}

Gemma4MultimodalEmbedder::Gemma4MultimodalEmbedder(infinilm::runtime::Runtime &runtime,
                                                   size_t multimodal_hidden_size,
                                                   size_t text_hidden_size,
                                                   double rms_norm_eps,
                                                   infinilm::runtime::DataType dtype)
    : rms_norm_eps_(rms_norm_eps), multimodal_hidden_size_(multimodal_hidden_size) {
    norm_ones_ = gpu_fill_shape(runtime, {multimodal_hidden_size_}, 1.0, dtype);
    embedding_projection_ = this->bind_child(
        "embedding_projection",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, multimodal_hidden_size_, text_hidden_size, false, dtype));
}

infinilm::runtime::Tensor Gemma4MultimodalEmbedder::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &inputs_embeds) const {
    auto shape = inputs_embeds->shape();
    const size_t rows = inputs_embeds->numel() / multimodal_hidden_size_;
    auto flat = inputs_embeds->contiguous(runtime)->view({rows, multimodal_hidden_size_});
    auto normed = gpu_rmsnorm_unscaled(runtime, flat, norm_ones_, rms_norm_eps_);
    auto proj = embedding_projection_->forward(runtime, normed);
    shape.back() = proj->shape().back();
    return proj->view(shape);
}

Gemma4VisionRotaryCache::Gemma4VisionRotaryCache(infinilm::runtime::Runtime &runtime,
                                                 size_t head_dim,
                                                 size_t max_pos,
                                                 double rope_theta,
                                                 infinilm::runtime::DataType dtype)
    : head_dim_(head_dim), spatial_dim_(head_dim / 2) {
    runtime.assertOwnerThread();
    const size_t half_spatial = spatial_dim_ / 2;
    std::vector<float> inv_freq(half_spatial);
    for (size_t j = 0; j < half_spatial; ++j) {
        const float exp = 2.0f * static_cast<float>(j) / static_cast<float>(spatial_dim_);
        inv_freq[j] = 1.0f / std::pow(static_cast<float>(rope_theta), exp);
    }

    const size_t total = max_pos * spatial_dim_;
    auto build_and_upload = [&](auto dummy_tag) {
        using ElemT = decltype(dummy_tag);
        std::vector<ElemT> packed(total);
        for (size_t pos = 0; pos < max_pos; ++pos) {
            const float fpos = static_cast<float>(pos);
            ElemT *cos_row = packed.data() + pos * spatial_dim_;
            ElemT *sin_row = cos_row + half_spatial;
            for (size_t j = 0; j < half_spatial; ++j) {
                const float angle = fpos * inv_freq[j];
                const float c = std::cos(angle);
                const float s = std::sin(angle);
                if constexpr (std::is_same_v<ElemT, float>) {
                    cos_row[j] = c;
                    sin_row[j] = s;
                } else {
                    cos_row[j] = ::utils::cast<ElemT, float>(c);
                    sin_row[j] = ::utils::cast<ElemT, float>(s);
                }
            }
        }
        auto cpu_dev = infinilm::runtime::Device(infinilm::runtime::Device::Type::kCpu, 0);
        auto host_tensor = infinilm::runtime::Tensor::from_blob(
            packed.data(), {max_pos, spatial_dim_}, dtype, cpu_dev);
        cos_sin_cache_ = infinilm::runtime::Tensor::empty_parameter(runtime, {max_pos, spatial_dim_}, dtype);
        cos_sin_cache_->copy_from(runtime, host_tensor);
        runtime.syncStream();
    };

    if (dtype == infinilm::runtime::DataType::kFloat32) {
        build_and_upload(float{});
    } else if (dtype == infinilm::runtime::DataType::kBFloat16) {
        build_and_upload(bf16_t{});
    } else if (dtype == infinilm::runtime::DataType::kFloat16) {
        build_and_upload(fp16_t{});
    } else {
        throw std::invalid_argument("Gemma4VisionRotaryCache only supports float32, float16, and bfloat16");
    }
}

void Gemma4VisionRotaryCache::apply_2d_inplace(infinilm::runtime::Runtime &runtime,
                                               infinilm::runtime::Tensor &q,
                                               infinilm::runtime::Tensor &k,
                                               const infinilm::runtime::Tensor &pos_x,
                                               const infinilm::runtime::Tensor &pos_y) const {
    const auto device = runtime.device().type();
    auto config = infini::ops::RotaryEmbedding::DefaultConfig(device);
#if defined(INFINI_OPS_ROTARY_EMBEDDING_EAGER_INDEX)
    using Type = infinilm::runtime::Device::Type;
    if ((device == Type::kNvidia || device == Type::kMetax || device == Type::kMars)
        && q->dtype() != infinilm::runtime::DataType::kFloat32) {
        const auto indices = infini::ops::RotaryEmbedding::active_implementation_indices(device);
        if (std::find(indices.begin(), indices.end(), INFINI_OPS_ROTARY_EMBEDDING_EAGER_INDEX) != indices.end()) {
            config.set_implementation_index(INFINI_OPS_ROTARY_EMBEDDING_EAGER_INDEX);
        }
    }
#endif
    auto apply_dim = [&](const infinilm::runtime::Tensor &pos, int64_t dim_offset) {
        infinilm::execution::submit<infini::ops::RotaryEmbedding>(
            runtime,
            infinilm::execution::RecordingPolicy::AllowHostReplay,
            config,
            pos,
            q,
            std::optional<infinilm::runtime::Tensor>{k},
            cos_sin_cache_,
            static_cast<int64_t>(head_dim_),
            true,
            dim_offset,
            false);
        INFINILM_TRACE_OP(RotaryEmbedding, q);
    };
    apply_dim(pos_x, 0);
    apply_dim(pos_y, static_cast<int64_t>(spatial_dim_));
}

Gemma4VisionPatchEmbedder::Gemma4VisionPatchEmbedder(infinilm::runtime::Runtime &runtime,
                                                     const Gemma4VisionConfigData &cfg)
    : hidden_size_(cfg.hidden_size),
      position_embedding_size_(cfg.position_embedding_size) {
    neg_one_ = gpu_fill_scalar(runtime, -1.0, cfg.dtype);
    const size_t patch_dim = 3 * cfg.patch_size * cfg.patch_size;
    input_proj_ = this->bind_child(
        "input_proj",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, patch_dim, cfg.hidden_size, false, cfg.dtype));
    position_embedding_table_ = infinilm::weights::Weight(
        runtime, {2, cfg.position_embedding_size, cfg.hidden_size}, cfg.dtype);
    this->bind_weight("position_embedding_table", position_embedding_table_);
}

infinilm::runtime::Tensor Gemma4VisionPatchEmbedder::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &pixel_values,
    const infinilm::runtime::Tensor &pos_x,
    const infinilm::runtime::Tensor &pos_y) const {
    auto scaled = gpu_add_broadcast(runtime, gpu_mul_scalar(runtime, pixel_values, 2.0), neg_one_);
    auto h = input_proj_->forward(runtime, scaled);

    const auto pos_table = position_embedding_table_.tensor();
    auto table_x = pos_table->narrow({{0, 0, 1}})->squeeze(0);
    auto table_y = pos_table->narrow({{0, 1, 1}})->squeeze(0);

    const size_t n = pos_x->size(0);
    auto emb_x = infinilm::runtime::Tensor::empty(runtime, {n, hidden_size_}, h->dtype());
    auto emb_y = infinilm::runtime::Tensor::empty(runtime, {n, hidden_size_}, h->dtype());
    infinilm::execution::submit<infini::ops::Embedding>(
        runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
        pos_x, table_x, emb_x);
    INFINILM_TRACE_OP(Embedding, emb_x);
    infinilm::execution::submit<infini::ops::Embedding>(
        runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
        pos_y, table_y, emb_y);
    INFINILM_TRACE_OP(Embedding, emb_y);

    return gpu_add(runtime, h, gpu_add(runtime, emb_x, emb_y));
}

Gemma4VisionAttention::Gemma4VisionAttention(infinilm::runtime::Runtime &runtime,
                                             const Gemma4VisionConfigData &cfg)
    : hidden_size_(cfg.hidden_size),
      head_dim_(cfg.head_dim),
      num_heads_(cfg.num_attention_heads),
      num_kv_heads_(cfg.num_key_value_heads),
      rms_norm_eps_(cfg.rms_norm_eps) {
    const auto dt = cfg.dtype;
    const char *pack = std::getenv("INFINILM_GEMMA4_VISION_QKV");
    const bool packed = pack && std::strcmp(pack, "1") == 0;
    if (cfg.use_clipped_linears || !packed) {
        // The three learned input ranges can differ, even for a shared input.
        auto projection = [&](const char *name, size_t heads) {
            return this->bind_child(name, std::make_shared<Gemma4ClippableLinear>(
                                              runtime, hidden_size_, heads * head_dim_, cfg.use_clipped_linears, dt));
        };
        q_proj_ = projection("q_proj", num_heads_);
        k_proj_ = projection("k_proj", num_kv_heads_);
        v_proj_ = projection("v_proj", num_kv_heads_);
    } else {
        // The vision tower is replicated. Keep the original checkpoint keys,
        // binding each weight to a slice of one packed projection.
        qkv_proj_ = std::make_shared<infinilm::layers::linear::QKVParallelLinear>(
            runtime, hidden_size_, head_dim_, num_heads_, num_kv_heads_,
            "q_proj.linear", "k_proj.linear", "v_proj.linear",
            [this](const std::string &name, infinilm::weights::Weight w) {
                this->bind_weight(name, std::move(w));
            },
            nullptr, false, dt, infinilm::engine::distributed::RankInfo(runtime.device()));
    }
    o_proj_ = this->bind_child(
        "o_proj",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, num_heads_ * head_dim_, hidden_size_, cfg.use_clipped_linears, dt));

    q_norm_ = this->bind_child(
        "q_norm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, rms_norm_eps_, dt));
    k_norm_ = this->bind_child(
        "k_norm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, rms_norm_eps_, dt));
    v_norm_ones_ = gpu_fill_shape(runtime, {head_dim_}, 1.0, dt);
}

infinilm::runtime::Tensor Gemma4VisionAttention::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    const Gemma4VisionRotaryCache &rope_cache,
    const infinilm::runtime::Tensor &pos_x,
    const infinilm::runtime::Tensor &pos_y, size_t image_count) const {
    const size_t n = hidden_states->size(0);
    if (!image_count || image_count > 2 || n % image_count
        || (image_count == 2 && num_heads_ != num_kv_heads_)) {
        throw std::invalid_argument("Paired Gemma 4 images need equal token counts and ungrouped vision heads.");
    }
    infinilm::runtime::Tensor q_raw, k_raw, v_raw;
    if (qkv_proj_) {
        auto packed_input = hidden_states->view({1, n, hidden_size_});
        std::tie(q_raw, k_raw, v_raw) = qkv_proj_->forward_split(runtime, packed_input);
    } else {
        q_raw = q_proj_->forward(runtime, hidden_states);
        k_raw = k_proj_->forward(runtime, hidden_states);
        v_raw = v_proj_->forward(runtime, hidden_states);
    }
    auto q = q_norm_->forward(runtime, q_raw->view({n, num_heads_, head_dim_}));
    auto k = k_norm_->forward(runtime, k_raw->view({n, num_kv_heads_, head_dim_}));
    rope_cache.apply_2d_inplace(runtime, q, k, pos_x, pos_y);

    auto v = gpu_rmsnorm_unscaled(runtime, v_raw->view({n, num_kv_heads_, head_dim_}), v_norm_ones_, rms_norm_eps_);

    // Each head and image form a separate GEMM batch. Softmax never spans images.
    const size_t patches = n / image_count;
    const size_t batches = num_kv_heads_ * image_count;
    const size_t ngroup = num_heads_ / num_kv_heads_;
    auto Q = q->view({n, num_kv_heads_, ngroup, head_dim_})
                 ->permute({1, 2, 0, 3})
                 ->contiguous(runtime)
                 ->view({batches, ngroup * patches, head_dim_});
    auto K_T = k->permute({1, 0, 2})->contiguous(runtime)->view({batches, patches, head_dim_})->permute({0, 2, 1});
    auto V = v->permute({1, 0, 2})->contiguous(runtime)->view({batches, patches, head_dim_});

    // Bidirectional attention with scaling = 1.0 (because Q and K are RMSNorm'd).
    auto attn_weights = gpu_gemm(runtime, Q, K_T, {batches, ngroup * patches, patches});
    auto attn_probs = attn_weights->view({num_heads_ * n, patches});
    attention_softmax(runtime, attn_probs, infini::ops::Softmax::DefaultConfig(runtime.device().type()));
    INFINILM_TRACE_OP(CausalSoftmax, attn_probs);

    auto attn_out = gpu_gemm(runtime, attn_weights, V, {batches, ngroup * patches, head_dim_});
    auto out_flat = attn_out->view({num_heads_, n, head_dim_})
                        ->permute({1, 0, 2})
                        ->contiguous(runtime)
                        ->view({n, num_heads_ * head_dim_});
    return o_proj_->forward(runtime, out_flat);
}

Gemma4VisionMLP::Gemma4VisionMLP(infinilm::runtime::Runtime &runtime,
                                 const Gemma4VisionConfigData &cfg) {
    const auto dt = cfg.dtype;
    gate_proj_ = this->bind_child(
        "gate_proj",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, cfg.hidden_size, cfg.intermediate_size, cfg.use_clipped_linears, dt));
    up_proj_ = this->bind_child(
        "up_proj",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, cfg.hidden_size, cfg.intermediate_size, cfg.use_clipped_linears, dt));
    down_proj_ = this->bind_child(
        "down_proj",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, cfg.intermediate_size, cfg.hidden_size, cfg.use_clipped_linears, dt));
}

infinilm::runtime::Tensor Gemma4VisionMLP::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
    auto gate = gpu_gelu_tanh(runtime, gate_proj_->forward(runtime, hidden_states));
    auto up = up_proj_->forward(runtime, hidden_states);
    return down_proj_->forward(runtime, gpu_mul(runtime, gate, up));
}

Gemma4VisionEncoderLayer::Gemma4VisionEncoderLayer(infinilm::runtime::Runtime &runtime,
                                                   const Gemma4VisionConfigData &cfg) {
    const auto dt = cfg.dtype;
    self_attn_ = this->bind_child("self_attn", std::make_shared<Gemma4VisionAttention>(runtime, cfg));
    mlp_ = this->bind_child("mlp", std::make_shared<Gemma4VisionMLP>(runtime, cfg));
    input_layernorm_ = this->bind_child(
        "input_layernorm", std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, dt));
    post_attention_layernorm_ = this->bind_child(
        "post_attention_layernorm", std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, dt));
    pre_feedforward_layernorm_ = this->bind_child(
        "pre_feedforward_layernorm", std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, dt));
    post_feedforward_layernorm_ = this->bind_child(
        "post_feedforward_layernorm", std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, dt));
}

infinilm::runtime::Tensor Gemma4VisionEncoderLayer::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    const Gemma4VisionRotaryCache &rope_cache,
    const infinilm::runtime::Tensor &pos_x,
    const infinilm::runtime::Tensor &pos_y, size_t image_count) const {
    auto h = input_layernorm_->forward(runtime, hidden_states);
    h = self_attn_->forward(runtime, h, rope_cache, pos_x, pos_y, image_count);
    h = post_attention_layernorm_->forward(runtime, h);
    auto hidden = gpu_add(runtime, hidden_states, h);

    auto f = pre_feedforward_layernorm_->forward(runtime, hidden);
    // Doubling the FFN row count can change BF16 rounding on Mars and
    // MetaX. Keep the per-image GEMM shape while sharing attention and norms.
    using DeviceType = infinilm::runtime::Device::Type;
    const auto device = runtime.device().type();
    const bool split_ffn = image_count == 2
                        && (device == DeviceType::kMars || device == DeviceType::kMetax)
                        && f->dtype() == infinilm::runtime::DataType::kBFloat16;
    if (split_ffn) {
        const size_t rows = f->size(0) / 2;
        for (size_t i = 0; i < image_count; ++i) {
            auto slice = f->narrow({{0, i * rows, rows}});
            auto projected = mlp_->forward(runtime, slice);
            infinilm::execution::submit<infini::ops::Copy>(
                runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
                projected, false, slice);
        }
    } else {
        f = mlp_->forward(runtime, f);
    }
    f = post_feedforward_layernorm_->forward(runtime, f);
    return gpu_add(runtime, hidden, f);
}

Gemma4VisionEncoder::Gemma4VisionEncoder(infinilm::runtime::Runtime &runtime,
                                         const Gemma4VisionConfigData &cfg) {
    rotary_emb_ = std::make_shared<Gemma4VisionRotaryCache>(
        runtime, cfg.head_dim, /*max_pos=*/1024, cfg.rope_theta, cfg.dtype);
    layers_.reserve(cfg.num_hidden_layers);
    for (size_t i = 0; i < cfg.num_hidden_layers; ++i) {
        layers_.push_back(this->bind_child(
            "layers." + std::to_string(i),
            std::make_shared<Gemma4VisionEncoderLayer>(runtime, cfg)));
    }
}

infinilm::runtime::Tensor Gemma4VisionEncoder::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &inputs_embeds,
    const infinilm::runtime::Tensor &pos_x,
    const infinilm::runtime::Tensor &pos_y, size_t image_count) const {
    auto h = inputs_embeds;
    for (const auto &layer : layers_) {
        h = layer->forward(runtime, h, *rotary_emb_, pos_x, pos_y, image_count);
    }
    return h;
}

Gemma4VisionModel::Gemma4VisionModel(infinilm::runtime::Runtime &runtime,
                                     const Gemma4VisionConfigData &cfg)
    : cfg_(cfg), root_hidden_size_(std::sqrt(static_cast<double>(cfg.hidden_size))) {
    patch_embedder_ = this->bind_child("patch_embedder", std::make_shared<Gemma4VisionPatchEmbedder>(runtime, cfg_));
    encoder_ = this->bind_child("encoder", std::make_shared<Gemma4VisionEncoder>(runtime, cfg_));

    const size_t k2 = cfg_.pooling_kernel_size * cfg_.pooling_kernel_size;
    using DType = infinilm::runtime::DataType;
    const bool high_precision = cfg_.dtype == DType::kBFloat16 && fp32_reductions_enabled();
    pool_weights_ = gpu_fill_shape(runtime, {k2, 1}, 1.0 / static_cast<double>(k2), high_precision ? DType::kFloat32 : cfg_.dtype);

    if (cfg_.standardize) {
        std_bias_ = infinilm::weights::Weight(runtime, {cfg_.hidden_size}, cfg_.dtype);
        std_scale_ = infinilm::weights::Weight(runtime, {cfg_.hidden_size}, cfg_.dtype);
        this->bind_weight("std_bias", std_bias_);
        this->bind_weight("std_scale", std_scale_);
    }
}

void Gemma4VisionModel::process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool) {
    if (cfg_.standardize && std_bias_.tensor()) {
        neg_std_bias_ = gpu_mul_scalar(runtime, std_bias_.tensor(), -1.0);
    }
}

infinilm::runtime::Tensor Gemma4VisionModel::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &pixel_values,
    const infinilm::runtime::Tensor &image_position_ids,
    size_t patch_h,
    size_t patch_w, size_t image_count) const {
    const size_t k = cfg_.pooling_kernel_size;
    if (image_count == 0 || image_count > 2 || !k || patch_h == 0 || patch_w == 0 || patch_h % k != 0 || patch_w % k != 0) {
        throw std::invalid_argument("Gemma4VisionModel requires patch_h and patch_w divisible by pooling_kernel_size");
    }
    if (patch_h > 1024 || patch_w > 1024) {
        throw std::invalid_argument("Gemma4VisionModel patch dimensions exceed max rotary cache (1024)");
    }
    const size_t n_patches = image_count * patch_h * patch_w;
    if (pixel_values->ndim() != 2 || pixel_values->size(0) != n_patches
        || pixel_values->size(1) != 3 * cfg_.patch_size * cfg_.patch_size
        || image_position_ids->ndim() != 2 || image_position_ids->size(0) != n_patches
        || image_position_ids->size(1) != 2) {
        throw std::invalid_argument("Gemma 4 pixel and position rows must match the patch grid.");
    }

    auto pos_x = image_position_ids->narrow({{1, 0, 1}})->squeeze(1)->contiguous(runtime);
    auto pos_y = image_position_ids->narrow({{1, 1, 1}})->squeeze(1)->contiguous(runtime);

    auto h = patch_embedder_->forward(runtime, pixel_values, pos_x, pos_y);
    h = encoder_->forward(runtime, h, pos_x, pos_y, image_count);

    if (k > 1) {
        const size_t h_out = image_count * (patch_h / k);
        const size_t w_out = patch_w / k;
        const size_t n_soft = h_out * w_out;
        auto grouped = h->view({h_out, k, w_out, k, cfg_.hidden_size})
                           ->permute({0, 2, 4, 1, 3})
                           ->contiguous(runtime)
                           ->view({n_soft * cfg_.hidden_size, k * k});
        grouped = cast_if_needed(runtime, grouped, pool_weights_->dtype());
        h = gpu_gemm(runtime, grouped, pool_weights_, {n_soft * cfg_.hidden_size, 1})
                ->view({n_soft, cfg_.hidden_size});
        h = cast_if_needed(runtime, h, cfg_.dtype);
    }

    // HF rounds each pooled patch before rescaling and standardization.
    h = cast_if_needed(runtime, h, pool_weights_->dtype());
    h = gpu_mul_scalar(runtime, h, root_hidden_size_);
    if (cfg_.standardize) {
        const auto bias = cast_if_needed(runtime, neg_std_bias_, h->dtype());
        const auto scale = cast_if_needed(runtime, std_scale_.tensor(), h->dtype());
        auto shifted = gpu_add(runtime, h, bias->view({1, cfg_.hidden_size}));
        h = gpu_mul(runtime, shifted, scale->view({1, cfg_.hidden_size}));
    }
    return cast_if_needed(runtime, h, cfg_.dtype);
}

} // namespace infinilm::models::gemma4
