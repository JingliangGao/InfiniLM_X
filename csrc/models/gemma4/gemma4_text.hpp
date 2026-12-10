#pragma once

#include "../../layers/common_modules.hpp"
#include "../../layers/embedding/embedding.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_attention.hpp"
#include <memory>
#include <vector>

namespace infinilm::models::gemma4 {

// down_proj(gelu_tanh(gate_proj(x)) * up_proj(x)).
class Gemma4MLP : public infinilm::weights::ModelWeights {
public:
    Gemma4MLP(infinilm::runtime::Runtime &runtime,
              const std::shared_ptr<infinilm::config::ModelConfig> &config, size_t intermediate_size,
              const engine::distributed::RankInfo &rank_info);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states) const;

private:
    std::shared_ptr<infinilm::layers::linear::GateUpParallelLinear> gate_up_proj_;
    std::shared_ptr<infinilm::layers::linear::RowParallelLinear> down_proj_;
};

// One hybrid sliding/full decoder layer, with optional per-layer embedding (PLE).
class Gemma4DecoderLayer : public infinilm::weights::ModelWeights {
public:
    Gemma4DecoderLayer(infinilm::runtime::Runtime &runtime,
                       const std::shared_ptr<infinilm::config::ModelConfig> &config, size_t layer_idx,
                       const engine::distributed::RankInfo &rank_info,
                       backends::AttentionBackend attention_backend,
                       std::shared_ptr<Gemma4RotaryCache> rope,
                       const Gemma4LayerGeometry &geometry);

    // The per-layer scalar is a checkpoint buffer; read it once after loading so
    // the forward path can use a scalar multiply.
    void process_weights_after_loading(infinilm::runtime::Runtime &runtime,
                                       bool pre_transpose) override;

    Gemma4Attention::Result forward(const infinilm::runtime::Tensor &positions,
                                    const infinilm::runtime::Tensor &hidden_states,
                                    const infinilm::runtime::Tensor &per_layer_input,
                                    infinilm::global_state::ForwardContext &forward_context,
                                    const Gemma4Attention::Result *shared_kv) const;

private:
    size_t layer_idx_;
    Gemma4LayerGeometry geometry_;
    std::shared_ptr<infinilm::layers::RMSNorm> input_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_attention_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_feedforward_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_;
    std::shared_ptr<Gemma4Attention> self_attn_;
    std::shared_ptr<Gemma4MLP> mlp_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> per_layer_input_gate_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> per_layer_projection_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_per_layer_input_norm_;
    infinilm::weights::Weight layer_scalar_;
    double layer_scalar_value_{1.0};
};

// Decoder stack: token embeddings, per-layer embeddings (PLE), hybrid
// sliding/full layers with KV sharing, final RMSNorm.
class Gemma4Model : public infinilm::weights::ModelWeights {
public:
    Gemma4Model(infinilm::runtime::Runtime &runtime,
                std::shared_ptr<infinilm::config::ModelConfig> config,
                const engine::distributed::RankInfo &rank_info,
                backends::AttentionBackend attention_backend,
                const layers::moe::EPConfig &ep_config);

    infinilm::runtime::Tensor forward(const InfinilmModel::Input &input,
                                      infinilm::global_state::ForwardContext &forward_context) const;

    const std::vector<Gemma4LayerGeometry> &geometries() const { return geometries_; }

private:
    size_t hidden_size_{0};
    size_t ple_dim_{0};
    size_t num_layers_{0};
    std::vector<Gemma4LayerGeometry> geometries_;
    std::shared_ptr<Gemma4RotaryCache> sliding_rope_;
    std::shared_ptr<Gemma4RotaryCache> full_rope_;
    std::shared_ptr<infinilm::layers::Embedding> embed_tokens_;
    std::shared_ptr<infinilm::layers::Embedding> embed_tokens_per_layer_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> per_layer_model_projection_;
    std::shared_ptr<infinilm::layers::RMSNorm> per_layer_projection_norm_;
    std::vector<std::shared_ptr<Gemma4DecoderLayer>> layers_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_;
};

} // namespace infinilm::models::gemma4
