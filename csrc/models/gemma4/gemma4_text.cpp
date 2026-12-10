#include "gemma4_text.hpp"

#include "../../utils.hpp"
#include "../models_registry.hpp"
#include "execution/submit.hpp"
#include "gemma4_utils.hpp"
#include "runtime/custom_types.h"
#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4 {

namespace {

using detail::add_tensors;
using detail::mul_scalar;
using detail::run_labeled;
using infinilm::runtime::DataType;
using infinilm::runtime::Device;
using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

std::vector<Gemma4LayerGeometry> build_geometries(const config::ModelConfig &config) {
    const size_t layers = config.get<size_t>("num_hidden_layers");
    const size_t sliding_dim = config.get<size_t>("head_dim");
    const size_t full_dim = config.get_or<size_t>({"global_head_dim"}, sliding_dim);
    const size_t kv_heads = config.get<size_t>("num_key_value_heads");
    const size_t intermediate = config.get<size_t>("intermediate_size");
    const size_t shared_layers = config.get_or<size_t>({"num_kv_shared_layers"}, 0);
    const bool double_wide = config.get_or<bool>({"use_double_wide_mlp"}, false);
    const auto layer_types = config.get<std::vector<std::string>>("layer_types");
    if (layer_types.size() != layers) {
        throw std::invalid_argument("Gemma4 layer_types must describe every layer");
    }
    const size_t first_shared = shared_layers >= layers ? 0 : layers - shared_layers;

    std::vector<Gemma4LayerGeometry> geometries(layers);
    size_t last_sliding = std::numeric_limits<size_t>::max();
    size_t last_full = std::numeric_limits<size_t>::max();
    for (size_t i = 0; i < layers; ++i) {
        const bool full = layer_types[i] == "full_attention";
        if (layer_types[i] != "full_attention" && layer_types[i] != "sliding_attention") {
            throw std::invalid_argument(
                "Gemma4 layer type must be full_attention or sliding_attention");
        }
        auto &geometry = geometries[i];
        geometry.full_attention = full;
        geometry.head_dim = full ? full_dim : sliding_dim;
        geometry.kv_heads = kv_heads;
        geometry.kv_shared = shared_layers > 0 && i >= first_shared;
        geometry.intermediate_size = intermediate * (double_wide && geometry.kv_shared ? 2 : 1);
        if (!geometry.kv_shared) {
            if (full) {
                last_full = i;
            } else {
                last_sliding = i;
            }
        }
    }
    for (size_t i = 0; i < layers; ++i) {
        auto &geometry = geometries[i];
        if (!geometry.kv_shared) {
            geometry.kv_source = i;
            continue;
        }
        const size_t source = geometry.full_attention ? last_full : last_sliding;
        if (source == std::numeric_limits<size_t>::max()) {
            throw std::invalid_argument(
                "Gemma4 KV sharing requires a non-shared source layer per type");
        }
        geometry.kv_source = source;
    }
    return geometries;
}

} // namespace

Gemma4MLP::Gemma4MLP(Runtime &runtime, const std::shared_ptr<config::ModelConfig> &config,
                     size_t intermediate_size, const engine::distributed::RankInfo &rank_info) {
    const auto &dtype = config->get_dtype();
    const size_t hidden_size = config->get<size_t>("hidden_size");
    auto quantization_method = config->get_quantization_method();
    try {
        gate_up_proj_ = std::make_shared<infinilm::layers::linear::GateUpParallelLinear>(
            runtime, hidden_size, intermediate_size, "gate_proj", "up_proj",
            [this](const std::string &name, infinilm::weights::Weight weight) {
                this->bind_weight(name, std::move(weight));
            },
            quantization_method, false, dtype, rank_info);
        down_proj_ = std::make_shared<infinilm::layers::linear::RowParallelLinear>(
            runtime, intermediate_size, hidden_size, quantization_method, false, dtype,
            rank_info.tp_rank, rank_info.tp_size, rank_info.comm);
        this->bind_child("down_proj", down_proj_);
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

Tensor Gemma4MLP::forward(Runtime &runtime, const Tensor &hidden_states) const {
    return run_labeled("mlp", [&]() {
        auto input = hidden_states;
        auto [gate, up] = gate_up_proj_->forward_split(runtime, input);
        auto activated = Tensor::empty(runtime, gate->shape(), gate->dtype());
        infinilm::execution::submit<infini::ops::Gelu>(
            runtime, infini::ops::Gelu::DefaultConfig(runtime.device().type()), gate,
            std::string{"tanh"}, activated);
        INFINILM_TRACE_OP(Gelu, activated);
        auto gated = Tensor::empty(runtime, activated->shape(), activated->dtype());
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()), activated, up,
            gated);
        INFINILM_TRACE_OP(Mul, gated);
        return down_proj_->forward(runtime, gated);
    });
}

Gemma4DecoderLayer::Gemma4DecoderLayer(Runtime &runtime,
                                       const std::shared_ptr<config::ModelConfig> &config,
                                       size_t layer_idx,
                                       const engine::distributed::RankInfo &rank_info,
                                       backends::AttentionBackend attention_backend,
                                       std::shared_ptr<Gemma4RotaryCache> rope,
                                       const Gemma4LayerGeometry &geometry)
    : layer_idx_(layer_idx), geometry_(geometry) {
    const auto &dtype = config->get_dtype();
    const size_t hidden_size = config->get<size_t>("hidden_size");
    const size_t ple_dim = config->get_or<size_t>({"hidden_size_per_layer_input"}, 0);
    const double rms_norm_eps = config->get<double>("rms_norm_eps");

    try {
        input_layernorm_ = std::make_shared<infinilm::layers::RMSNorm>(
            runtime, hidden_size, rms_norm_eps, dtype);
        this->bind_child("input_layernorm", input_layernorm_);
        self_attn_ = std::make_shared<Gemma4Attention>(runtime, config, layer_idx, rank_info,
                                                       attention_backend, std::move(rope), geometry);
        this->bind_child("self_attn", self_attn_);
        post_attention_layernorm_ = std::make_shared<infinilm::layers::RMSNorm>(
            runtime, hidden_size, rms_norm_eps, dtype);
        this->bind_child("post_attention_layernorm", post_attention_layernorm_);
        pre_feedforward_layernorm_ = std::make_shared<infinilm::layers::RMSNorm>(
            runtime, hidden_size, rms_norm_eps, dtype);
        this->bind_child("pre_feedforward_layernorm", pre_feedforward_layernorm_);
        mlp_ = std::make_shared<Gemma4MLP>(runtime, config, geometry.intermediate_size, rank_info);
        this->bind_child("mlp", mlp_);
        post_feedforward_layernorm_ = std::make_shared<infinilm::layers::RMSNorm>(
            runtime, hidden_size, rms_norm_eps, dtype);
        this->bind_child("post_feedforward_layernorm", post_feedforward_layernorm_);

        if (ple_dim > 0) {
            per_layer_input_gate_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, hidden_size, ple_dim, false, dtype);
            this->bind_child("per_layer_input_gate", per_layer_input_gate_);
            per_layer_projection_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, ple_dim, hidden_size, false, dtype);
            this->bind_child("per_layer_projection", per_layer_projection_);
            post_per_layer_input_norm_ = std::make_shared<infinilm::layers::RMSNorm>(
                runtime, hidden_size, rms_norm_eps, dtype);
            this->bind_child("post_per_layer_input_norm", post_per_layer_input_norm_);
        }

        layer_scalar_ = infinilm::weights::Weight(runtime, {1}, dtype);
        this->bind_weight("layer_scalar", layer_scalar_);
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

void Gemma4DecoderLayer::process_weights_after_loading(Runtime &runtime, bool /*pre_transpose*/) {
    if (!layer_scalar_) {
        return;
    }
    auto value = layer_scalar_.tensor();
    if (!value) {
        throw std::runtime_error("Gemma4 layer_scalar is missing");
    }
    auto contiguous = value->contiguous(runtime);
    switch (contiguous->dtype()) {
    case DataType::kFloat32: {
        float raw = 0.0f;
        runtime.memcpyD2H(&raw, contiguous->data(), sizeof(float));
        layer_scalar_value_ = static_cast<double>(raw);
        break;
    }
    case DataType::kBFloat16: {
        uint16_t raw = 0;
        runtime.memcpyD2H(&raw, contiguous->data(), sizeof(uint16_t));
        uint32_t bits = static_cast<uint32_t>(raw) << 16;
        float widened = 0.0f;
        std::memcpy(&widened, &bits, sizeof(widened));
        layer_scalar_value_ = static_cast<double>(widened);
        break;
    }
    case DataType::kFloat16: {
        fp16_t raw{};
        runtime.memcpyD2H(&raw, contiguous->data(), sizeof(fp16_t));
        layer_scalar_value_ = static_cast<double>(::utils::cast<float, fp16_t>(raw));
        break;
    }
    default:
        throw std::runtime_error("Gemma4 layer_scalar dtype is unsupported");
    }
}

Gemma4Attention::Result Gemma4DecoderLayer::forward(
    const Tensor &positions, const Tensor &hidden_states, const Tensor &per_layer_input,
    global_state::ForwardContext &forward_context,
    const Gemma4Attention::Result *shared_kv) const {
    auto &runtime = forward_context.require_runtime();
    const auto hidden = input_layernorm_->forward(runtime, hidden_states);
    auto attention = self_attn_->forward(positions, hidden, forward_context, shared_kv);
    const auto attn_normed = post_attention_layernorm_->forward(runtime, attention.output);
    auto residual = add_tensors(runtime, hidden_states, attn_normed);

    const auto ff_in = pre_feedforward_layernorm_->forward(runtime, residual);
    const auto ff_out = mlp_->forward(runtime, ff_in);
    const auto ff_normed = post_feedforward_layernorm_->forward(runtime, ff_out);
    auto output = add_tensors(runtime, residual, ff_normed);

    if (per_layer_input && per_layer_projection_) {
        const auto gate = per_layer_input_gate_->forward(runtime, output);
        auto activated = Tensor::empty(runtime, gate->shape(), gate->dtype());
        infinilm::execution::submit<infini::ops::Gelu>(
            runtime, infini::ops::Gelu::DefaultConfig(runtime.device().type()), gate,
            std::string{"tanh"}, activated);
        INFINILM_TRACE_OP(Gelu, activated);
        auto gated = Tensor::empty(runtime, activated->shape(), activated->dtype());
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()), activated,
            per_layer_input, gated);
        INFINILM_TRACE_OP(Mul, gated);
        const auto projected = per_layer_projection_->forward(runtime, gated);
        const auto projected_normed = post_per_layer_input_norm_->forward(runtime, projected);
        output = add_tensors(runtime, output, projected_normed);
    }

    if (layer_scalar_value_ != 1.0) {
        output = mul_scalar(runtime, output, layer_scalar_value_);
    }
    return {output, attention.key, attention.value};
}

Gemma4Model::Gemma4Model(Runtime &runtime, std::shared_ptr<config::ModelConfig> config,
                         const engine::distributed::RankInfo &rank_info,
                         backends::AttentionBackend attention_backend,
                         const layers::moe::EPConfig &ep_config) {
    (void)ep_config; // The MoE block is disabled for this checkpoint.
    models::validate_runtime_construction(config, runtime, rank_info);
    const auto &dtype = config->get_dtype();
    hidden_size_ = config->get<size_t>("hidden_size");
    const size_t vocab_size = config->get<size_t>("vocab_size");
    const size_t ple_dim = config->get_or<size_t>({"hidden_size_per_layer_input"}, 0);
    const size_t ple_vocab = config->get_or<size_t>({"vocab_size_per_layer_input"}, vocab_size);
    const double rms_norm_eps = config->get<double>("rms_norm_eps");
    const size_t max_positions = config->get<size_t>("max_position_embeddings");
    ple_dim_ = ple_dim;
    num_layers_ = config->get<size_t>("num_hidden_layers");
    geometries_ = build_geometries(*config);

    const auto full_dim = config->get_or<size_t>({"global_head_dim"}, config->get<size_t>("head_dim"));
    const double sliding_theta = config->get_or<double>({"gemma4_sliding_rope_theta"}, 10000.0);
    const double full_theta = config->get_or<double>({"gemma4_full_rope_theta"}, 1000000.0);
    const double full_partial = config->get_or<double>({"gemma4_full_partial_rotary_factor"}, 0.25);
    if (!std::isfinite(full_partial) || full_partial <= 0 || full_partial > 1) {
        throw std::invalid_argument("Gemma4 full_attention partial_rotary_factor is invalid");
    }
    const size_t sliding_dim = config->get<size_t>("head_dim");
    try {
        sliding_rope_ = std::make_shared<Gemma4RotaryCache>(
            runtime, sliding_dim, sliding_dim / 2, sliding_theta, max_positions, dtype);
        if (full_dim != sliding_dim) {
            const size_t rotated = static_cast<size_t>(full_partial * static_cast<double>(full_dim) / 2.0);
            full_rope_ = std::make_shared<Gemma4RotaryCache>(
                runtime, full_dim, rotated == 0 ? 1 : rotated, full_theta, max_positions, dtype);
        } else {
            full_rope_ = sliding_rope_;
        }

        embed_tokens_ = std::make_shared<infinilm::layers::Embedding>(
            runtime, vocab_size, hidden_size_, std::nullopt, dtype);
        this->bind_child("embed_tokens", embed_tokens_);
        if (ple_dim_ > 0) {
            embed_tokens_per_layer_ = std::make_shared<infinilm::layers::Embedding>(
                runtime, ple_vocab, num_layers_ * ple_dim_, std::nullopt, dtype);
            this->bind_child("embed_tokens_per_layer", embed_tokens_per_layer_);
            per_layer_model_projection_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, hidden_size_, num_layers_ * ple_dim_, false, dtype);
            this->bind_child("per_layer_model_projection", per_layer_model_projection_);
            per_layer_projection_norm_ = std::make_shared<infinilm::layers::RMSNorm>(
                runtime, ple_dim_, rms_norm_eps, dtype);
            this->bind_child("per_layer_projection_norm", per_layer_projection_norm_);
        }

        layers_.reserve(num_layers_);
        for (size_t i = 0; i < num_layers_; ++i) {
            auto rope = geometries_[i].full_attention ? full_rope_ : sliding_rope_;
            layers_.push_back(std::make_shared<Gemma4DecoderLayer>(
                runtime, config, i, rank_info, attention_backend, rope, geometries_[i]));
            this->bind_child("layers." + std::to_string(i), layers_.back());
        }

        norm_ = std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden_size_, rms_norm_eps,
                                                            dtype);
        this->bind_child("norm", norm_);
        if (runtime.device().type() != Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        if (runtime.device().type() != Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
        }
        throw;
    }
}

Tensor Gemma4Model::forward(const InfinilmModel::Input &input,
                            global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    auto input_ids = input.input_ids.value();
    auto positions = input.position_ids.value();
    auto ids_shape = input_ids->shape();
    const size_t batch = ids_shape.size() >= 2 ? ids_shape[0] : 1;
    const size_t seq = ids_shape.back();

    // Token embeddings are scaled by sqrt(hidden_size) (Gemma convention).
    auto hidden_states = run_labeled("embed", [&]() {
        auto embeds = embed_tokens_->forward(runtime, input_ids);
        return mul_scalar(runtime, embeds, std::sqrt(static_cast<double>(hidden_size_)));
    });

    Tensor per_layer_inputs;
    if (ple_dim_ > 0) {
        per_layer_inputs = run_labeled("ple", [&]() {
            auto tokens = embed_tokens_per_layer_->forward(runtime, input_ids);
            tokens = mul_scalar(runtime, tokens, std::sqrt(static_cast<double>(ple_dim_)));
            auto projected = per_layer_model_projection_->forward(runtime, hidden_states);
            projected = mul_scalar(runtime, projected,
                                   1.0 / std::sqrt(static_cast<double>(hidden_size_)));
            // Row RMSNorm kernels take 2D/3D inputs; fold (seq, layers).
            auto projected_flat = projected->view({batch, seq * num_layers_, ple_dim_});
            auto normed = per_layer_projection_norm_->forward(runtime, projected_flat);
            auto normed_4d = normed->view({batch, seq, num_layers_, ple_dim_});
            auto tokens_4d = tokens->view({batch, seq, num_layers_, ple_dim_});
            auto combined = add_tensors(runtime, normed_4d, tokens_4d);
            return mul_scalar(runtime, combined, std::sqrt(0.5));
        });
    }

    std::optional<Gemma4Attention::Result> shared_sliding;
    std::optional<Gemma4Attention::Result> shared_full;
    for (size_t i = 0; i < layers_.size(); ++i) {
        const auto &geometry = geometries_[i];
        try {
            Tensor per_layer_input;
            if (per_layer_inputs) {
                per_layer_input = per_layer_inputs->narrow({{2, i, 1}})
                                      ->contiguous(runtime)
                                      ->view({batch, seq, ple_dim_});
            }
            const Gemma4Attention::Result *shared = nullptr;
            if (geometry.kv_shared) {
                const auto &source = geometry.full_attention ? shared_full : shared_sliding;
                if (!source.has_value()) {
                    throw std::runtime_error("KV-sharing source layer did not run");
                }
                shared = &source.value();
            }
            auto result = layers_[i]->forward(positions, hidden_states, per_layer_input,
                                              forward_context, shared);
            hidden_states = result.output;
            if (!geometry.kv_shared) {
                if (geometry.full_attention) {
                    shared_full = std::move(result);
                } else {
                    shared_sliding = std::move(result);
                }
            }
        } catch (const std::exception &error) {
            throw std::runtime_error("gemma4 layer " + std::to_string(i) + ": " + error.what());
        }
    }

    return run_labeled("final_norm", [&]() { return norm_->forward(runtime, hidden_states); });
}

} // namespace infinilm::models::gemma4
