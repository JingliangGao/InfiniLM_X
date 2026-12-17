#include "gemma4_vision.hpp"

#include "../../execution/submit.hpp"
#include "../../utils.hpp"
#include "../models_registry.hpp"
#include "gemma4_gated_activation.hpp"
#include "runtime/custom_types.h"
#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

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

infinilm::runtime::Tensor gpu_relu(infinilm::runtime::Runtime &runtime,
                                   const infinilm::runtime::Tensor &a) {
    auto out = infinilm::runtime::Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Relu>(
        runtime, infini::ops::Relu::DefaultConfig(runtime.device().type()),
        a, out);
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
                                   const std::vector<size_t> &out_shape,
                                   infinilm::runtime::Tensor out = {}) {
    if (!out) {
        out = infinilm::runtime::Tensor::empty(runtime, out_shape, a->dtype());
    }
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

double read_scalar_d2h(infinilm::runtime::Runtime &runtime,
                       const infinilm::runtime::Tensor &t) {
    if (!t || t->numel() != 1) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const auto dt = t->dtype();
    if (dt == infinilm::runtime::DataType::kFloat32) {
        float val = 0.0f;
        if (t->device().type() == infinilm::runtime::Device::Type::kCpu) {
            std::memcpy(&val, t->data(), sizeof(val));
        } else {
            runtime.memcpyD2H(&val, t->data(), sizeof(val));
        }
        return static_cast<double>(val);
    }
    if (dt == infinilm::runtime::DataType::kBFloat16) {
        uint16_t bits = 0;
        if (t->device().type() == infinilm::runtime::Device::Type::kCpu) {
            std::memcpy(&bits, t->data(), sizeof(bits));
        } else {
            runtime.memcpyD2H(&bits, t->data(), sizeof(bits));
        }
        return static_cast<double>(bf16_to_f32(bits));
    }
    if (dt == infinilm::runtime::DataType::kFloat16) {
        uint16_t bits = 0;
        if (t->device().type() == infinilm::runtime::Device::Type::kCpu) {
            std::memcpy(&bits, t->data(), sizeof(bits));
        } else {
            runtime.memcpyD2H(&bits, t->data(), sizeof(bits));
        }
        return static_cast<double>(f16_to_f32(bits));
    }
    return std::numeric_limits<double>::quiet_NaN();
}

/// Exact in-range residual clamp on GPU: clamp(x, lo, hi) = x - relu(x - hi) + relu(lo - x).
/// Keeping both relu terms zero inside [lo, hi] preserves full BF16 precision around 0.
infinilm::runtime::Tensor gpu_clamp_residual(infinilm::runtime::Runtime &runtime,
                                             const infinilm::runtime::Tensor &x,
                                             bool has_min,
                                             const infinilm::runtime::Tensor &min_t,
                                             bool has_max,
                                             const infinilm::runtime::Tensor &neg_max_t) {
    auto cur = x;
    if (has_max) {
        auto over = gpu_relu(runtime, gpu_add_broadcast(runtime, cur, neg_max_t));
        cur = gpu_add(runtime, cur, gpu_mul_scalar(runtime, over, -1.0));
    }
    if (has_min) {
        auto under = gpu_relu(runtime, gpu_add_broadcast(runtime, gpu_mul_scalar(runtime, cur, -1.0), min_t));
        cur = gpu_add(runtime, cur, under);
    }
    return cur;
}

} // namespace

Gemma4ClippableLinear::Gemma4ClippableLinear(infinilm::runtime::Runtime &runtime,
                                             size_t in_features,
                                             size_t out_features,
                                             bool use_clipped_linears,
                                             infinilm::runtime::DataType dtype)
    : use_clipped_linears_(use_clipped_linears), dtype_(dtype) {
    linear_ = this->bind_child(
        "linear",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, in_features, out_features, false, dtype));
    if (use_clipped_linears_) {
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

void Gemma4ClippableLinear::process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool) {
    if (!use_clipped_linears_) {
        return;
    }
    runtime.syncStream();
    auto prepare_min = [&](const infinilm::weights::Weight &w, bool &has_flag, infinilm::runtime::Tensor &dst) {
        const auto t = w.tensor();
        const double val = read_scalar_d2h(runtime, t);
        has_flag = std::isfinite(val);
        if (has_flag) {
            dst = t->view({1});
        }
    };
    auto prepare_neg_max = [&](const infinilm::weights::Weight &w, bool &has_flag, infinilm::runtime::Tensor &dst) {
        const auto t = w.tensor();
        const double val = read_scalar_d2h(runtime, t);
        has_flag = std::isfinite(val);
        if (has_flag) {
            dst = gpu_mul_scalar(runtime, t->view({1}), -1.0);
        }
    };
    prepare_min(input_min_, has_in_min_, in_min_t_);
    prepare_neg_max(input_max_, has_in_max_, neg_in_max_t_);
    prepare_min(output_min_, has_out_min_, out_min_t_);
    prepare_neg_max(output_max_, has_out_max_, neg_out_max_t_);
}

infinilm::runtime::Tensor Gemma4ClippableLinear::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
    auto x = hidden_states;
    if (use_clipped_linears_ && (has_in_min_ || has_in_max_)) {
        x = gpu_clamp_residual(runtime, x, has_in_min_, in_min_t_, has_in_max_, neg_in_max_t_);
    }
    auto out = linear_->forward(runtime, x);
    if (use_clipped_linears_ && (has_out_min_ || has_out_max_)) {
        out = gpu_clamp_residual(runtime, out, has_out_min_, out_min_t_, has_out_max_, neg_out_max_t_);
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
    auto apply_dim = [&](const infinilm::runtime::Tensor &pos, int64_t dim_offset) {
        infinilm::execution::submit<infini::ops::RotaryEmbedding>(
            runtime,
            infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::RotaryEmbedding::DefaultConfig(runtime.device().type()),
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
    if (cfg.use_clipped_linears) {
        // The three learned input ranges can differ, even for a shared input.
        auto projection = [&](const char *name, size_t heads) {
            return this->bind_child(name, std::make_shared<Gemma4ClippableLinear>(
                                              runtime, hidden_size_, heads * head_dim_, true, dt));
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
    const infinilm::runtime::Tensor &pos_y) const {
    const size_t n = hidden_states->size(0);
    // RMSNorm reads strided heads and writes dense [heads, tokens, dim].
    // RoPE can use transposed views, leaving all three GEMM inputs in place.
    auto heads_first = [&](const infinilm::runtime::Tensor &x, size_t heads) {
        return x->view({n, heads, head_dim_})->permute({1, 0, 2});
    };
    infinilm::runtime::Tensor q_heads, k_heads, V;
    if (qkv_proj_) {
        auto input = hidden_states->view({1, n, hidden_size_});
        auto [q_raw, k_raw, v_raw] = qkv_proj_->forward_split(runtime, input);
        q_heads = q_norm_->forward(runtime, heads_first(q_raw, num_heads_));
        k_heads = k_norm_->forward(runtime, heads_first(k_raw, num_kv_heads_));
        V = gpu_rmsnorm_unscaled(runtime, heads_first(v_raw, num_kv_heads_), v_norm_ones_, rms_norm_eps_);
    } else {
        q_heads = q_norm_->forward(runtime, heads_first(q_proj_->forward(runtime, hidden_states), num_heads_));
        k_heads = k_norm_->forward(runtime, heads_first(k_proj_->forward(runtime, hidden_states), num_kv_heads_));
        V = gpu_rmsnorm_unscaled(runtime, heads_first(v_proj_->forward(runtime, hidden_states), num_kv_heads_),
                                 v_norm_ones_, rms_norm_eps_);
    }
    auto q = q_heads->permute({1, 0, 2});
    auto k = k_heads->permute({1, 0, 2});
    rope_cache.apply_2d_inplace(runtime, q, k, pos_x, pos_y);

    const size_t ngroup = num_heads_ / num_kv_heads_;
    auto Q = q_heads->view({num_kv_heads_, ngroup * n, head_dim_});
    auto K_T = k_heads->permute({0, 2, 1});

    // Bidirectional attention with scaling = 1.0 (because Q and K are RMSNorm'd).
    auto attn_weights = gpu_gemm(runtime, Q, K_T, {num_kv_heads_, ngroup * n, n});
    auto attn_probs = attn_weights->view({num_heads_ * n, n});
    infinilm::execution::submit<infini::ops::Softmax>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Softmax::DefaultConfig(runtime.device().type()),
        attn_probs, int64_t{-1}, std::optional<infini::ops::DataType>{}, attn_probs);
    INFINILM_TRACE_OP(CausalSoftmax, attn_probs);

    // Write the head batches into interleaved token rows. Each head has a
    // distinct column range and the next token starts one hidden width later.
    if (ngroup == 1 && head_dim_ == 72 && num_heads_ == 16 && runtime.device().type() == infinilm::runtime::Device::Type::kMetax && Q->dtype() == infinilm::runtime::DataType::kBFloat16) {
        auto out = infinilm::runtime::Tensor::empty(runtime, {n, num_heads_, head_dim_}, V->dtype());
        auto heads = out->permute({1, 0, 2});
        gpu_gemm(runtime, attn_weights, V, heads->shape(), heads);
        auto flat = out->view({n, num_heads_ * head_dim_});
        return o_proj_->forward(runtime, flat);
    }
    auto attn_out = gpu_gemm(runtime, attn_weights, V, {num_kv_heads_, ngroup * n, head_dim_});
    auto out_flat = attn_out->view({num_heads_, n, head_dim_})
                        ->permute({1, 0, 2})
                        ->contiguous(runtime)
                        ->view({n, num_heads_ * head_dim_});
    return o_proj_->forward(runtime, out_flat);
}

Gemma4VisionMLP::Gemma4VisionMLP(infinilm::runtime::Runtime &runtime,
                                 const Gemma4VisionConfigData &cfg) {
    const auto dt = cfg.dtype;
    if (cfg.use_clipped_linears || !can_fuse_gate_up(runtime, dt)) {
        gate_proj_ = this->bind_child("gate_proj", std::make_shared<Gemma4ClippableLinear>(
                                                       runtime, cfg.hidden_size, cfg.intermediate_size, cfg.use_clipped_linears, dt));
        up_proj_ = this->bind_child("up_proj", std::make_shared<Gemma4ClippableLinear>(
                                                   runtime, cfg.hidden_size, cfg.intermediate_size, cfg.use_clipped_linears, dt));
    } else {
        gate_up_proj_ = std::make_shared<infinilm::layers::linear::GateUpParallelLinear>(
            runtime, cfg.hidden_size, cfg.intermediate_size, "gate_proj.linear", "up_proj.linear",
            [this](const std::string &name, infinilm::weights::Weight w) {
                this->bind_weight(name, std::move(w));
            },
            nullptr, false, dt, infinilm::engine::distributed::RankInfo(runtime.device()));
    }
    down_proj_ = this->bind_child(
        "down_proj",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, cfg.intermediate_size, cfg.hidden_size, cfg.use_clipped_linears, dt));
}

infinilm::runtime::Tensor Gemma4VisionMLP::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
#if defined(INFINILM_HAS_GELU_TANH_AND_MUL)
    if (gate_up_proj_) {
        auto x = hidden_states->unsqueeze(0);
        auto packed = gate_up_proj_->forward(runtime, x);
        return down_proj_->forward(runtime, fused_gate_activation(runtime, packed)->squeeze(0));
    }
#endif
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
    const infinilm::runtime::Tensor &pos_y) const {
    auto h = input_layernorm_->forward(runtime, hidden_states);
    h = self_attn_->forward(runtime, h, rope_cache, pos_x, pos_y);
    h = post_attention_layernorm_->forward(runtime, h);
    // Norm outputs are private. Reuse them for residual sums without
    // overwriting the encoder input, which can be shared by the caller.
    const bool reuse = runtime.device().type() == infinilm::runtime::Device::Type::kMetax
                    && h->dtype() == infinilm::runtime::DataType::kBFloat16;
    auto add_residual = [&](const auto &input, const auto &branch) {
        if (!reuse) {
            return gpu_add(runtime, input, branch);
        }
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
            input, branch, branch);
        INFINILM_TRACE_OP(Add, branch);
        return branch;
    };
    auto hidden = add_residual(hidden_states, h);

    auto f = pre_feedforward_layernorm_->forward(runtime, hidden);
    f = mlp_->forward(runtime, f);
    f = post_feedforward_layernorm_->forward(runtime, f);
    return add_residual(hidden, f);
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
    const infinilm::runtime::Tensor &pos_y) const {
    auto h = inputs_embeds;
    for (const auto &layer : layers_) {
        h = layer->forward(runtime, h, *rotary_emb_, pos_x, pos_y);
    }
    return h;
}

Gemma4VisionModel::Gemma4VisionModel(infinilm::runtime::Runtime &runtime,
                                     const Gemma4VisionConfigData &cfg)
    : cfg_(cfg), root_hidden_size_(std::sqrt(static_cast<double>(cfg.hidden_size))) {
    patch_embedder_ = this->bind_child("patch_embedder", std::make_shared<Gemma4VisionPatchEmbedder>(runtime, cfg_));
    encoder_ = this->bind_child("encoder", std::make_shared<Gemma4VisionEncoder>(runtime, cfg_));

    const size_t k2 = cfg_.pooling_kernel_size * cfg_.pooling_kernel_size;
    pool_weights_ = gpu_fill_shape(runtime, {k2, 1}, 1.0 / static_cast<double>(k2), cfg_.dtype);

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
    size_t patch_w) const {
    const size_t k = cfg_.pooling_kernel_size;
    if (patch_h == 0 || patch_w == 0 || patch_h % k != 0 || patch_w % k != 0) {
        throw std::invalid_argument("Gemma4VisionModel requires patch_h and patch_w divisible by pooling_kernel_size");
    }
    if (patch_h > 1024 || patch_w > 1024) {
        throw std::invalid_argument("Gemma4VisionModel patch dimensions exceed max rotary cache (1024)");
    }
    const size_t n_patches = patch_h * patch_w;
    ASSERT_EQ(pixel_values->size(0), n_patches);
    ASSERT_EQ(image_position_ids->size(0), n_patches);
    ASSERT_EQ(image_position_ids->size(1), 2);

    auto pos_x = image_position_ids->narrow({{1, 0, 1}})->squeeze(1)->contiguous(runtime);
    auto pos_y = image_position_ids->narrow({{1, 1, 1}})->squeeze(1)->contiguous(runtime);

    auto h = patch_embedder_->forward(runtime, pixel_values, pos_x, pos_y);
    h = encoder_->forward(runtime, h, pos_x, pos_y);

    if (k > 1) {
        const size_t h_out = patch_h / k;
        const size_t w_out = patch_w / k;
        const size_t n_soft = h_out * w_out;
        auto grouped = h->view({h_out, k, w_out, k, cfg_.hidden_size})
                           ->permute({0, 2, 4, 1, 3})
                           ->contiguous(runtime)
                           ->view({n_soft * cfg_.hidden_size, k * k});
        h = gpu_gemm(runtime, grouped, pool_weights_, {n_soft * cfg_.hidden_size, 1})
                ->view({n_soft, cfg_.hidden_size});
    }

    h = gpu_mul_scalar(runtime, h, root_hidden_size_);
    if (cfg_.standardize) {
        auto shifted = gpu_add(runtime, h, neg_std_bias_->view({1, cfg_.hidden_size}));
        h = gpu_mul(runtime, shifted, std_scale_.tensor()->view({1, cfg_.hidden_size}));
    }
    return h;
}

} // namespace infinilm::models::gemma4
