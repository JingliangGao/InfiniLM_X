#include "gemma4_text.hpp"

#include "../../execution/submit.hpp"
#include "../../utils.hpp"
#include "runtime/runtime.hpp"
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
    if (rank_info.tp_size != 1) {
        throw std::invalid_argument("Gemma4MLP currently requires tp_size == 1");
    }
    const size_t intermediate = cfg.layer_intermediate_size(layer_idx);
    gate_proj_ = this->bind_child(
        "gate_proj",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, cfg.hidden_size, intermediate, false, cfg.dtype));
    up_proj_ = this->bind_child(
        "up_proj",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, cfg.hidden_size, intermediate, false, cfg.dtype));
    down_proj_ = this->bind_child(
        "down_proj",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, intermediate, cfg.hidden_size, false, cfg.dtype));
}

infinilm::runtime::Tensor Gemma4MLP::forward(infinilm::runtime::Runtime &runtime,
                                             const infinilm::runtime::Tensor &hidden_states) const {
    auto x = hidden_states;
    auto gate = gate_proj_->forward(runtime, x);
    auto up = up_proj_->forward(runtime, x);
    auto gate_act = gpu_gelu_tanh(runtime, gate);
    auto gated = gpu_mul(runtime, gate_act, up);
    return down_proj_->forward(runtime, gated);
}

Gemma4DecoderLayer::Gemma4DecoderLayer(infinilm::runtime::Runtime &runtime,
                                       const Gemma4TextConfigData &cfg,
                                       size_t layer_idx,
                                       const infinilm::engine::distributed::RankInfo &rank_info,
                                       infinilm::backends::AttentionBackend attention_backend)
    : layer_idx_(layer_idx),
      hidden_size_(cfg.hidden_size),
      ple_dim_(cfg.hidden_size_per_layer_input),
      enable_moe_block_(cfg.enable_moe_block) {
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
        experts_ = this->bind_child("experts", std::make_shared<Gemma4TextExperts>(runtime, cfg));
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
    if (!t || t->numel() != 1) {
        return;
    }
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
    auto &runtime = forward_context.require_runtime();

    // 1. Attention block
    auto residual = hidden_states;
    auto h = input_layernorm_->forward(runtime, hidden_states);
    h = self_attn_->forward(position_ids, h, rope_cache, forward_context, vision_spans);
    h = post_attention_layernorm_->forward(runtime, h);
    auto hidden = gpu_add(runtime, residual, h);

    // 2. Feed-forward block (optionally combined with sparse MoE branch)
    residual = hidden;
    h = pre_feedforward_layernorm_->forward(runtime, hidden);
    h = mlp_->forward(runtime, h);
    if (enable_moe_block_) {
        auto h1 = post_feedforward_layernorm_1_->forward(runtime, h);
        const size_t ntokens = residual->numel() / hidden_size_;
        auto flat_residual = residual->contiguous(runtime)->view({ntokens, hidden_size_});
        auto routing = router_->forward(runtime, flat_residual);
        auto h2_in = pre_feedforward_layernorm_2_->forward(runtime, flat_residual);
        auto h2 = experts_->forward(runtime, h2_in, routing)->view(residual->shape());
        h2 = post_feedforward_layernorm_2_->forward(runtime, h2);
        h = gpu_add(runtime, h1, h2);
    }
    h = post_feedforward_layernorm_->forward(runtime, h);
    hidden = gpu_add(runtime, residual, h);

    // 3. Per-layer embedding (PLE) residual gating
    if (ple_dim_ > 0) {
        residual = hidden;
        auto gate = per_layer_input_gate_->forward(runtime, hidden);
        auto gate_act = gpu_gelu_tanh(runtime, gate);
        auto gated = gpu_mul(runtime, gate_act, per_layer_input);
        auto proj = per_layer_projection_->forward(runtime, gated);
        proj = post_per_layer_input_norm_->forward(runtime, proj);
        hidden = gpu_add(runtime, residual, proj);
    }

    // 4. Layer scalar
    if (std::abs(layer_scalar_val_ - 1.0) > 1e-7) {
        hidden = gpu_mul_scalar(runtime, hidden, layer_scalar_val_);
    }
    return hidden;
}

Gemma4TextModel::Gemma4TextModel(infinilm::runtime::Runtime &runtime,
                                 const Gemma4TextConfigData &cfg,
                                 const infinilm::engine::distributed::RankInfo &rank_info,
                                 infinilm::backends::AttentionBackend attention_backend)
    : cfg_(cfg) {
    if (rank_info.tp_size != 1 || rank_info.pp_size != 1) {
        throw std::invalid_argument("Gemma4TextModel currently requires tp_size == 1 and pp_size == 1");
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
            std::make_shared<Gemma4DecoderLayer>(runtime, cfg_, i, rank_info, attention_backend)));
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
    ple_tok = gpu_mul_scalar(runtime, ple_tok, ple_embed_scale_);
    ple_tok = ple_tok->view({batch_size, seq_len, cfg_.num_hidden_layers, cfg_.hidden_size_per_layer_input});

    auto ple_src = ple_proj_source;
    auto ple_proj = per_layer_model_projection_->forward(runtime, ple_src);
    ple_proj = gpu_mul_scalar(runtime, ple_proj, ple_model_proj_scale_);
    ple_proj = ple_proj->view({batch_size * seq_len, cfg_.num_hidden_layers, cfg_.hidden_size_per_layer_input});
    ple_proj = per_layer_projection_norm_->forward(runtime, ple_proj);
    ple_proj = ple_proj->view({batch_size, seq_len, cfg_.num_hidden_layers, cfg_.hidden_size_per_layer_input});

    auto ple_sum = gpu_add(runtime, ple_proj, ple_tok);
    return gpu_mul_scalar(runtime, ple_sum, ple_input_scale_);
}

infinilm::runtime::Tensor Gemma4TextModel::forward_from_embeds(
    const infinilm::runtime::Tensor &position_ids,
    const infinilm::runtime::Tensor &inputs_embeds,
    const infinilm::runtime::Tensor &per_layer_inputs,
    infinilm::global_state::ForwardContext &forward_context,
    const std::vector<std::pair<size_t, size_t>> &vision_spans) const {
    auto &runtime = forward_context.require_runtime();
    auto hidden_states = inputs_embeds;
    for (size_t i = 0; i < cfg_.num_hidden_layers; ++i) {
        infinilm::runtime::Tensor ple_i;
        if (cfg_.hidden_size_per_layer_input > 0) {
            ple_i = per_layer_inputs->narrow({{2, i, 1}})->squeeze(2)->contiguous(runtime);
        }
        const auto &rope = cfg_.is_sliding(i) ? *rope_sliding_ : *rope_full_;
        hidden_states = layers_[i]->forward(position_ids, hidden_states, ple_i, rope, forward_context, vision_spans);
    }
    return norm_->forward(runtime, hidden_states);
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
