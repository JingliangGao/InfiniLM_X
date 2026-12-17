#include "gemma4_text.hpp"

#include "../../execution/submit.hpp"
#include "../../layers/linear/dense.hpp"
#include "../../utils.hpp"
#include "gemma4_gated_activation.hpp"
#include "runtime/runtime.hpp"
#if __has_include("base/residual_add_scale.h")
#include "base/residual_add_scale.h"
#define INFINILM_HAS_RESIDUAL_ADD_SCALE 1
#endif
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infinilm::models::gemma4 {
namespace {

infinilm::runtime::Tensor gpu_add(infinilm::runtime::Runtime &runtime,
                                  const infinilm::runtime::Tensor &a,
                                  const infinilm::runtime::Tensor &b) {
    auto out = infinilm::runtime::Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
        a, b, out);
    INFINILM_TRACE_OP(Add, out);
    return out;
}

void gpu_add_inplace(infinilm::runtime::Runtime &runtime,
                     infinilm::runtime::Tensor &a,
                     const infinilm::runtime::Tensor &b) {
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
        a, b, a);
    INFINILM_TRACE_OP(Add, a);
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

void gpu_mul_scalar_inplace(infinilm::runtime::Runtime &runtime,
                            infinilm::runtime::Tensor &a,
                            double alpha) {
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        a, alpha, a);
}

void gpu_mul_inplace(infinilm::runtime::Runtime &runtime,
                     infinilm::runtime::Tensor &a,
                     const infinilm::runtime::Tensor &b) {
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        a, b, a);
}

void gpu_gelu_tanh_inplace(infinilm::runtime::Runtime &runtime,
                           infinilm::runtime::Tensor &a) {
    infinilm::execution::submit<infini::ops::Gelu>(
        runtime, infini::ops::Gelu::DefaultConfig(runtime.device().type()),
        a, std::string("tanh"), a);
}

double round_to_dtype(double value, infinilm::runtime::DataType dtype) {
    if (dtype == infinilm::runtime::DataType::kBFloat16) {
        return static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(value))));
    }
    if (dtype == infinilm::runtime::DataType::kFloat16) {
        return static_cast<double>(f16_to_f32(f32_to_f16(static_cast<float>(value))));
    }
    return value;
}

} // namespace

Gemma4MLP::Gemma4MLP(infinilm::runtime::Runtime &runtime,
                     const Gemma4TextConfigData &cfg,
                     size_t layer_idx,
                     const infinilm::engine::distributed::RankInfo &rank_info) {
    const size_t intermediate = cfg.layer_intermediate_size(layer_idx);
    if (rank_info.tp_size <= 0 || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)
        || intermediate % static_cast<size_t>(rank_info.tp_size) != 0) {
        throw std::invalid_argument("Gemma4MLP invalid tensor parallel configuration");
    }
    auto register_fn = [this](const std::string &name, infinilm::weights::Weight param) {
        this->bind_weight(name, std::move(param));
    };
    gate_up_proj_ = std::make_shared<infinilm::layers::linear::GateUpParallelLinear>(
        runtime, cfg.hidden_size, intermediate, "gate_proj", "up_proj",
        register_fn, nullptr, false, cfg.dtype, rank_info);
    down_proj_ = this->bind_child(
        "down_proj",
        std::make_shared<infinilm::layers::linear::RowParallelLinear>(
            runtime, intermediate, cfg.hidden_size, false, cfg.dtype,
            rank_info.tp_rank, rank_info.tp_size, rank_info.comm));
}

#if defined(INFINILM_HAS_GELU_TANH_AND_MUL) && __has_include("base/routed_experts.h")
void Gemma4MLP::project_local_into(infinilm::runtime::Runtime &runtime,
                                   infinilm::runtime::Tensor input, infinilm::runtime::Tensor output) const {
    auto activated = fused_gate_activation(runtime, gate_up_proj_->forward(runtime, input));
    auto weight = down_proj_->weight();
    // The 26B TP2 down projection has distinct local and hidden widths.
    const bool packed = weight->size(0) == activated->shape().back();
    infinilm::layers::linear::dense_projection(runtime, activated, weight, std::nullopt,
                                               1.0F, std::nullopt, packed, output);
}
#endif

infinilm::runtime::Tensor Gemma4MLP::forward(infinilm::runtime::Runtime &runtime,
                                             const infinilm::runtime::Tensor &hidden_states) const {
    auto x = hidden_states;
#if defined(INFINILM_HAS_GELU_TANH_AND_MUL)
    if (can_fuse_gate_up(runtime, x->dtype())) {
        auto activated = fused_gate_activation(runtime, gate_up_proj_->forward(runtime, x));
        return down_proj_->forward(runtime, activated);
    }
#endif
    infinilm::runtime::Tensor gate;
    infinilm::runtime::Tensor up;
    if (x->ndim() == 3 && x->size(0) == 1 && x->size(1) == 1) {
        auto gate_up = gate_up_proj_->forward(runtime, x);
        const size_t half = gate_up->size(2) / 2;
        auto gu2 = gate_up->view({2, half});
        gate = gu2->narrow({{0, 0, 1}})->view({1, 1, half});
        up = gu2->narrow({{0, 1, 1}})->view({1, 1, half});
    } else {
        auto [gate_raw, up_raw] = gate_up_proj_->forward_split(runtime, x);
        gate = gate_raw->is_contiguous() ? gate_raw : gate_raw->contiguous(runtime);
        up = up_raw->is_contiguous() ? up_raw : up_raw->contiguous(runtime);
    }
    gpu_gelu_tanh_inplace(runtime, gate);
    gpu_mul_inplace(runtime, gate, up);
    return down_proj_->forward(runtime, gate);
}

Gemma4DecoderLayer::Gemma4DecoderLayer(infinilm::runtime::Runtime &runtime,
                                       const Gemma4TextConfigData &cfg,
                                       size_t layer_idx,
                                       const infinilm::engine::distributed::RankInfo &rank_info,
                                       infinilm::backends::AttentionBackend attention_backend, const infinilm::layers::moe::EPConfig &ep)
    : layer_idx_(layer_idx),
      hidden_size_(cfg.hidden_size),
      ple_dim_(cfg.hidden_size_per_layer_input),
      enable_moe_block_(cfg.enable_moe_block) {
#if defined(INFINILM_HAS_GELU_TANH_AND_MUL) && __has_include("base/routed_experts.h")
    pair_decode_reductions_ = enable_moe_block_ && rank_info.tp_size == 2 && hidden_size_ == 2816
                           && cfg.layer_intermediate_size(layer_idx) == 2112
                           && cfg.moe_intermediate_size == 704 && cfg.num_experts == 128
                           && runtime.device().type() == infinilm::runtime::Device::Type::kMetax
                           && can_fuse_gate_up(runtime, cfg.dtype);
#endif
    self_attn_ = this->bind_child(
        "self_attn",
        std::make_shared<Gemma4Attention>(runtime, cfg, layer_idx, rank_info, attention_backend));
    mlp_ = this->bind_child(
        "mlp",
        std::make_shared<Gemma4MLP>(runtime, cfg, layer_idx, rank_info));

    input_layernorm_ = this->bind_child(
        "input_layernorm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype));
    post_attention_layernorm_ = this->bind_child(
        "post_attention_layernorm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype));
    pre_feedforward_layernorm_ = this->bind_child(
        "pre_feedforward_layernorm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype));
    post_feedforward_layernorm_ = this->bind_child(
        "post_feedforward_layernorm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype));

    layer_scalar_ = infinilm::weights::Weight(runtime, {1}, cfg.dtype);
    this->bind_weight("layer_scalar", layer_scalar_);

    if (enable_moe_block_) {
        router_ = this->bind_child("router", std::make_shared<Gemma4TextRouter>(runtime, cfg));
        experts_ = this->bind_child("experts", std::make_shared<Gemma4TextExperts>(runtime, cfg, rank_info, ep));
        post_feedforward_layernorm_1_ = this->bind_child(
            "post_feedforward_layernorm_1",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype));
        pre_feedforward_layernorm_2_ = this->bind_child(
            "pre_feedforward_layernorm_2",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype));
        post_feedforward_layernorm_2_ = this->bind_child(
            "post_feedforward_layernorm_2",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype));
    }

    if (ple_dim_ > 0) {
        per_layer_input_gate_ = this->bind_child(
            "per_layer_input_gate",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, cfg.hidden_size, ple_dim_, false, cfg.dtype));
        per_layer_projection_ = this->bind_child(
            "per_layer_projection",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, ple_dim_, cfg.hidden_size, false, cfg.dtype));
        post_per_layer_input_norm_ = this->bind_child(
            "post_per_layer_input_norm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype));
    }
}

void Gemma4DecoderLayer::process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool) {
    const auto t = layer_scalar_.tensor();
    fuse_residual_scale_ = false;
    if (!t || t->numel() != 1) {
        return;
    }
#if defined(INFINILM_HAS_RESIDUAL_ADD_SCALE)
    // PLE inserts an additional residual update between the add and scale.
    const auto device = runtime.device().type();
    if (enable_moe_block_ && ple_dim_ == 0 && device == infinilm::runtime::Device::Type::kMetax
        && t->dtype() == infinilm::runtime::DataType::kBFloat16
        && !infini::ops::ResidualAddScale::active_implementation_indices(device).empty()) {
        fuse_residual_scale_ = true;
        return;
    }
#endif
    runtime.syncStream();
    const auto dt = t->dtype();
    if (dt == infinilm::runtime::DataType::kFloat32) {
        float val = 1.0f;
        if (t->device().type() == infinilm::runtime::Device::Type::kCpu) {
            std::memcpy(&val, t->data(), sizeof(val));
        } else {
            runtime.memcpyD2H(&val, t->data(), sizeof(val));
        }
        layer_scalar_val_ = static_cast<double>(val);
    } else if (dt == infinilm::runtime::DataType::kBFloat16) {
        uint16_t bits = 0;
        if (t->device().type() == infinilm::runtime::Device::Type::kCpu) {
            std::memcpy(&bits, t->data(), sizeof(bits));
        } else {
            runtime.memcpyD2H(&bits, t->data(), sizeof(bits));
        }
        layer_scalar_val_ = static_cast<double>(bf16_to_f32(bits));
    } else if (dt == infinilm::runtime::DataType::kFloat16) {
        uint16_t bits = 0;
        if (t->device().type() == infinilm::runtime::Device::Type::kCpu) {
            std::memcpy(&bits, t->data(), sizeof(bits));
        } else {
            runtime.memcpyD2H(&bits, t->data(), sizeof(bits));
        }
        layer_scalar_val_ = static_cast<double>(f16_to_f32(bits));
    }
}

infinilm::runtime::Tensor Gemma4DecoderLayer::forward(
    const infinilm::runtime::Tensor &position_ids,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &per_layer_input,
    const Gemma4RotaryCache &rope_cache,
    infinilm::global_state::ForwardContext &forward_context,
    const std::vector<std::pair<size_t, size_t>> &vision_spans) const {
    auto h = hidden_states;
    infinilm::runtime::Tensor residual;
    forward_with_residual(position_ids, h, residual, per_layer_input, rope_cache, forward_context, vision_spans);
    if (residual) {
        auto &runtime = forward_context.require_runtime();
        gpu_add_inplace(runtime, residual, h);
        return residual;
    }
    return h;
}

void Gemma4DecoderLayer::forward_with_residual(
    const infinilm::runtime::Tensor &position_ids,
    infinilm::runtime::Tensor &hidden_states,
    infinilm::runtime::Tensor &residual,
    const infinilm::runtime::Tensor &per_layer_input,
    const Gemma4RotaryCache &rope_cache,
    infinilm::global_state::ForwardContext &forward_context,
    const std::vector<std::pair<size_t, size_t>> &vision_spans) const {
    auto &runtime = forward_context.require_runtime();

    // 1. Attention block (fuses previous layer's residual add + input_layernorm when residual is live)
    input_layernorm_->forward_inplace(runtime, hidden_states, residual);
    auto h = self_attn_->forward(position_ids, hidden_states, rope_cache, forward_context, vision_spans);
    h = post_attention_layernorm_->forward(runtime, h);

    // 2. Feed-forward block (fuse residual + h into residual, and pre_feedforward_layernorm into h)
    pre_feedforward_layernorm_->forward_inplace(runtime, h, residual);
    infinilm::runtime::Tensor pair;
#if defined(INFINILM_HAS_GELU_TANH_AND_MUL) && __has_include("base/routed_experts.h")
    // Only combine latency-bound, single-token reductions. Each projection
    // writes a different row, and both RMSNorms still see the global sum.
    if (pair_decode_reductions_ && h->numel() == hidden_size_) {
        pair = infinilm::runtime::Tensor::empty(runtime, {2, hidden_size_}, h->dtype());
        auto shared = pair->narrow({{0, 0, 1}})->view(h->shape());
        mlp_->project_local_into(runtime, h, shared);
        h = shared;
    }
#endif
    if (!pair) {
        h = mlp_->forward(runtime, h);
    }
    if (enable_moe_block_) {
        infinilm::runtime::Tensor h1;
        if (!pair) {
            h1 = post_feedforward_layernorm_1_->forward(runtime, h);
        }
        const size_t ntokens = residual->numel() / hidden_size_;
        auto flat_residual = residual->contiguous(runtime)->view({ntokens, hidden_size_});
        auto routing = router_->forward(runtime, flat_residual);
        auto h2_in = pre_feedforward_layernorm_2_->forward(runtime, flat_residual);
        infinilm::runtime::Tensor h2;
        if (pair) {
            experts_->reduce_pair(runtime, h2_in, routing, pair);
            h1 = post_feedforward_layernorm_1_->forward(runtime, h);
            h2 = pair->narrow({{0, 1, 1}})->view(residual->shape());
        } else {
            h2 = experts_->forward(runtime, h2_in, routing)->view(residual->shape());
        }
        h2 = post_feedforward_layernorm_2_->forward(runtime, h2);
        gpu_add_inplace(runtime, h1, h2);
        h = h1;
    }
    h = post_feedforward_layernorm_->forward(runtime, h);

#if defined(INFINILM_HAS_RESIDUAL_ADD_SCALE)
    if (fuse_residual_scale_) {
        // Keep the BF16 scalar on device and preserve the Add rounding point.
        auto input = h->contiguous(runtime);
        residual = residual->contiguous(runtime);
        infinilm::execution::submit<infini::ops::ResidualAddScale>(
            runtime, infini::ops::ResidualAddScale::DefaultConfig(runtime.device().type()),
            input, layer_scalar_.tensor(), residual);
        INFINILM_TRACE_OP(ResidualAddScale, residual);
        hidden_states = residual;
        residual.reset();
        return;
    }
#endif
    // If neither PLE nor non-unit layer_scalar applies, defer residual+h to the next layer's input_layernorm (FusedAddRmsNorm).
    const bool has_unit_scalar = std::abs(layer_scalar_val_ - 1.0) <= 1e-7;
    if (ple_dim_ == 0 && has_unit_scalar) {
        hidden_states = h;
        return;
    }

    gpu_add_inplace(runtime, residual, h);

    // 3. Per-layer embedding (PLE) residual gating
    if (ple_dim_ > 0) {
        auto gate = per_layer_input_gate_->forward(runtime, residual);
        gpu_gelu_tanh_inplace(runtime, gate);
        gpu_mul_inplace(runtime, gate, per_layer_input);
        auto proj = per_layer_projection_->forward(runtime, gate);
        proj = post_per_layer_input_norm_->forward(runtime, proj);
        gpu_add_inplace(runtime, residual, proj);
    }

    // 4. Layer scalar
    if (!has_unit_scalar) {
        gpu_mul_scalar_inplace(runtime, residual, layer_scalar_val_);
    }
    hidden_states = residual;
    residual.reset();
}

Gemma4TextModel::Gemma4TextModel(infinilm::runtime::Runtime &runtime,
                                 const Gemma4TextConfigData &cfg,
                                 const infinilm::engine::distributed::RankInfo &rank_info,
                                 infinilm::backends::AttentionBackend attention_backend, const infinilm::layers::moe::EPConfig &ep)
    : cfg_(cfg) {
    if (rank_info.pp_size != 1 || rank_info.tp_size <= 0
        || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)) {
        throw std::invalid_argument("Gemma4TextModel invalid distributed rank configuration");
    }
    if (cfg_.enable_moe_block && cfg_.moe_intermediate_size % static_cast<size_t>(rank_info.tp_size) != 0) {
        throw std::invalid_argument("Gemma4 moe_intermediate_size must be divisible by tp_size");
    }
    embed_scale_ = round_to_dtype(std::sqrt(static_cast<double>(cfg_.hidden_size)), cfg_.dtype);
    if (cfg_.hidden_size_per_layer_input > 0) {
        ple_embed_scale_ = round_to_dtype(
            std::sqrt(static_cast<double>(cfg_.hidden_size_per_layer_input)), cfg_.dtype);
        ple_model_proj_scale_ = 1.0 / std::sqrt(static_cast<double>(cfg_.hidden_size));
        ple_input_scale_ = 1.0 / std::sqrt(2.0);
    }

    embed_tokens_ = this->bind_child(
        "embed_tokens",
        std::make_shared<infinilm::layers::Embedding>(
            runtime, cfg_.vocab_size, cfg_.hidden_size, cfg_.pad_token_id, cfg_.dtype));

    layers_.reserve(cfg_.num_hidden_layers);
    for (size_t i = 0; i < cfg_.num_hidden_layers; ++i) {
        layers_.push_back(this->bind_child(
            "layers." + std::to_string(i),
            std::make_shared<Gemma4DecoderLayer>(runtime, cfg_, i, rank_info, attention_backend, ep)));
    }

    norm_ = this->bind_child(
        "norm",
        std::make_shared<infinilm::layers::RMSNorm>(
            runtime, cfg_.hidden_size, cfg_.rms_norm_eps, cfg_.dtype));

    if (cfg_.hidden_size_per_layer_input > 0) {
        const size_t ple_total_dim = cfg_.num_hidden_layers * cfg_.hidden_size_per_layer_input;
        embed_tokens_per_layer_ = this->bind_child(
            "embed_tokens_per_layer",
            std::make_shared<infinilm::layers::Embedding>(
                runtime, cfg_.vocab_size_per_layer_input, ple_total_dim, cfg_.pad_token_id, cfg_.dtype));
        per_layer_model_projection_ = this->bind_child(
            "per_layer_model_projection",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, cfg_.hidden_size, ple_total_dim, false, cfg_.dtype));
        per_layer_projection_norm_ = this->bind_child(
            "per_layer_projection_norm",
            std::make_shared<infinilm::layers::RMSNorm>(
                runtime, cfg_.hidden_size_per_layer_input, cfg_.rms_norm_eps, cfg_.dtype));
    }

    rope_sliding_ = std::make_shared<Gemma4RotaryCache>(
        runtime, cfg_.head_dim, cfg_.max_position_embeddings,
        cfg_.sliding_rope.theta, cfg_.sliding_rope.rope_type,
        cfg_.sliding_rope.partial_rotary_factor, cfg_.sliding_rope.factor, cfg_.dtype);
    rope_full_ = std::make_shared<Gemma4RotaryCache>(
        runtime, cfg_.global_head_dim, cfg_.max_position_embeddings,
        cfg_.full_rope.theta, cfg_.full_rope.rope_type,
        cfg_.full_rope.partial_rotary_factor, cfg_.full_rope.factor, cfg_.dtype);
}

infinilm::runtime::Tensor Gemma4TextModel::embed_tokens_unscaled(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input_ids) const {
    return embed_tokens_->forward(runtime, input_ids);
}

infinilm::runtime::Tensor Gemma4TextModel::scale_inputs_embeds(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &unscaled_embeds) const {
    return gpu_mul_scalar(runtime, unscaled_embeds, embed_scale_);
}

infinilm::runtime::Tensor Gemma4TextModel::compute_per_layer_inputs(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input_ids,
    const infinilm::runtime::Tensor &ple_proj_source) const {
    if (cfg_.hidden_size_per_layer_input == 0) {
        return infinilm::runtime::Tensor{};
    }
    const auto id_shape = input_ids->shape();
    const size_t batch_size = id_shape[0];
    const size_t seq_len = id_shape[1];

    auto ple_tok = embed_tokens_per_layer_->forward(runtime, input_ids);
    gpu_mul_scalar_inplace(runtime, ple_tok, ple_embed_scale_);
    ple_tok = ple_tok->view({batch_size, seq_len, cfg_.num_hidden_layers, cfg_.hidden_size_per_layer_input});

    auto ple_src = ple_proj_source;
    auto ple_proj = per_layer_model_projection_->forward(runtime, ple_src);
    gpu_mul_scalar_inplace(runtime, ple_proj, ple_model_proj_scale_);
    ple_proj = ple_proj->view({batch_size * seq_len, cfg_.num_hidden_layers, cfg_.hidden_size_per_layer_input});
    ple_proj = per_layer_projection_norm_->forward(runtime, ple_proj);
    ple_proj = ple_proj->view({batch_size, seq_len, cfg_.num_hidden_layers, cfg_.hidden_size_per_layer_input});

    gpu_add_inplace(runtime, ple_proj, ple_tok);
    gpu_mul_scalar_inplace(runtime, ple_proj, ple_input_scale_);
    return ple_proj;
}

infinilm::runtime::Tensor Gemma4TextModel::forward_from_embeds(
    const infinilm::runtime::Tensor &position_ids,
    const infinilm::runtime::Tensor &inputs_embeds,
    const infinilm::runtime::Tensor &per_layer_inputs,
    infinilm::global_state::ForwardContext &forward_context,
    const std::vector<std::pair<size_t, size_t>> &vision_spans) const {
    auto &runtime = forward_context.require_runtime();
    const auto emb_shape = inputs_embeds->shape();
    const size_t batch_size = emb_shape[0];
    const size_t seq_len = emb_shape[1];

    infinilm::runtime::Tensor pos_2d = position_ids;
    const auto pos_shape = position_ids->shape();
    if (pos_shape.size() == 2) {
        pos_2d = position_ids->is_contiguous() ? position_ids : position_ids->contiguous(runtime);
    } else if (pos_shape.size() == 1) {
        auto pos_contig = position_ids->is_contiguous() ? position_ids : position_ids->contiguous(runtime);
        pos_2d = pos_contig->view({1, pos_shape[0]});
    } else {
        throw std::runtime_error("Gemma4TextModel: Unexpected position_ids shape");
    }

    auto hidden_states = inputs_embeds;
    infinilm::runtime::Tensor residual;
    const bool single_token_ple = cfg_.hidden_size_per_layer_input > 0
                               && batch_size == 1
                               && seq_len == 1;
    infinilm::runtime::Tensor ple_layers;
    if (single_token_ple) {
        ple_layers = per_layer_inputs->view({cfg_.num_hidden_layers, 1, cfg_.hidden_size_per_layer_input});
    }
    for (size_t i = 0; i < cfg_.num_hidden_layers; ++i) {
        infinilm::runtime::Tensor ple_i;
        if (cfg_.hidden_size_per_layer_input > 0) {
            ple_i = single_token_ple
                      ? ple_layers->narrow({{0, i, 1}})
                      : per_layer_inputs->narrow({{2, i, 1}})->squeeze(2)->contiguous(runtime);
        }
        const auto &rope = cfg_.is_sliding(i) ? *rope_sliding_ : *rope_full_;
        layers_[i]->forward_with_residual(pos_2d, hidden_states, residual, ple_i, rope, forward_context, vision_spans);
    }
    norm_->forward_inplace(runtime, hidden_states, residual);
    return hidden_states;
}

infinilm::runtime::Tensor Gemma4TextModel::forward(
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    const auto input_ids = input.input_ids.value();
    const auto positions = input.position_ids.value();

    auto inputs_embeds = scale_inputs_embeds(runtime, embed_tokens_unscaled(runtime, input_ids));
    auto per_layer_inputs = compute_per_layer_inputs(runtime, input_ids, inputs_embeds);
    return forward_from_embeds(positions, inputs_embeds, per_layer_inputs, forward_context);
}

} // namespace infinilm::models::gemma4
