#pragma once

#include "../../backends/attention_backends.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/embedding/embedding.hpp"
#include "../../layers/linear/fused_linear.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_attention.hpp"
#include "gemma4_config.hpp"
#include "gemma4_moe.hpp"
#include "gemma4_workspace.hpp"
#include <infiniccl/infiniccl.h>
#include <memory>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4 {

class Gemma4MLP : public infinilm::weights::ModelWeights {
public:
    Gemma4MLP(infinilm::runtime::Runtime &runtime,
              const Gemma4TextConfigData &cfg,
              size_t layer_idx,
              const infinilm::engine::distributed::RankInfo &rank_info);

    std::vector<std::shared_ptr<infinilm::weights::ModelWeights>> loading_children() const override {
        auto result = ModelWeights::loading_children();
        if (gate_up_proj_) {
            result.push_back(gate_up_proj_);
        }
        return result;
    }

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      bool defer_reduction = false) const;

private:
    std::shared_ptr<infinilm::layers::linear::GateUpParallelLinear> gate_up_proj_;
    std::shared_ptr<infinilm::layers::linear::RowParallelLinear> down_proj_;

    mutable DecodeScratchBuffer gate_up_buf_;
    mutable DecodeScratchBuffer activation_buf_;
    mutable DecodeScratchBuffer down_proj_buf_;
};

class Gemma4DecoderLayer : public infinilm::weights::ModelWeights {
public:
    Gemma4DecoderLayer(infinilm::runtime::Runtime &runtime,
                       const Gemma4TextConfigData &cfg,
                       size_t layer_idx,
                       const infinilm::engine::distributed::RankInfo &rank_info,
                       infinilm::backends::AttentionBackend attention_backend,
                       const infinilm::runtime::Tensor &expert_map);

    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

    infinilm::runtime::Tensor forward(
        const infinilm::runtime::Tensor &position_ids,
        const infinilm::runtime::Tensor &hidden_states,
        const infinilm::runtime::Tensor &per_layer_input,
        const Gemma4RotaryCache &rope_cache,
        infinilm::global_state::ForwardContext &forward_context,
        const std::vector<std::pair<size_t, size_t>> &vision_spans = {}) const;

    void forward_with_residual(
        const infinilm::runtime::Tensor &position_ids,
        infinilm::runtime::Tensor &hidden_states,
        infinilm::runtime::Tensor &residual,
        const infinilm::runtime::Tensor &per_layer_input,
        const Gemma4RotaryCache &rope_cache,
        infinilm::global_state::ForwardContext &forward_context,
        Gemma4PrefillMasks &masks,
        const std::vector<std::pair<size_t, size_t>> &vision_spans = {},
        double residual_scale = 1.0,
        const infinilm::layers::RMSNorm *deferred_input_norm = nullptr,
        bool defer_dense_scale = false) const;

    double layer_scalar() const { return layer_scalar_val_; }

    const std::shared_ptr<infinilm::layers::RMSNorm> &post_per_layer_input_norm() const {
        return post_per_layer_input_norm_;
    }

private:
    size_t layer_idx_{0};
    size_t hidden_size_{0};
    size_t ple_dim_{0};
    bool enable_moe_block_{false};
    double rms_norm_eps_{1e-6};
    double layer_scalar_val_{1.0};

    std::shared_ptr<Gemma4Attention> self_attn_;
    std::shared_ptr<Gemma4MLP> mlp_;
    std::shared_ptr<infinilm::layers::RMSNorm> input_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_attention_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_feedforward_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_;

    std::shared_ptr<Gemma4TextRouter> router_;
    std::shared_ptr<Gemma4TextExperts> experts_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_1_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_feedforward_layernorm_2_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_2_;

    infinilm::weights::Weight layer_scalar_;

    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> per_layer_input_gate_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> per_layer_projection_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_per_layer_input_norm_;

    mutable DecodeScratchBuffer post_attn_norm_buf_;
    mutable DecodeScratchBuffer ple_gate_buf_;
    mutable DecodeScratchBuffer ple_proj_buf_;
};

class Gemma4TextModel : public infinilm::weights::ModelWeights {
public:
    Gemma4TextModel(infinilm::runtime::Runtime &runtime,
                    const Gemma4TextConfigData &cfg,
                    const infinilm::engine::distributed::RankInfo &rank_info,
                    infinilm::backends::AttentionBackend attention_backend,
                    const infinilm::layers::moe::EPConfig &ep);

    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

    infinilm::runtime::Tensor forward(
        const infinilm::InfinilmModel::Input &input,
        infinilm::global_state::ForwardContext &forward_context) const;

    infinilm::runtime::Tensor embed_tokens_unscaled(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &input_ids) const;

    infinilm::runtime::Tensor scale_inputs_embeds(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &unscaled_embeds) const;

    infinilm::runtime::Tensor compute_per_layer_inputs(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &input_ids,
        const infinilm::runtime::Tensor &ple_proj_source) const;

    infinilm::runtime::Tensor forward_from_embeds(
        const infinilm::runtime::Tensor &position_ids,
        const infinilm::runtime::Tensor &inputs_embeds,
        const infinilm::runtime::Tensor &per_layer_inputs,
        infinilm::global_state::ForwardContext &forward_context,
        const std::vector<std::pair<size_t, size_t>> &vision_spans = {}) const;

    infinilm::runtime::Tensor embed_tokens_weight() const { return embed_tokens_->weight(); }

    size_t local_layer_begin() const { return local_layer_begin_; }
    size_t local_layer_end() const { return local_layer_end_; }
    bool is_first_pp_stage() const { return pp_stage_ == 0; }
    bool is_last_pp_stage() const { return pp_stage_ + 1 == pp_size_; }

private:
    void send_pipeline_state(infinilm::runtime::Runtime &runtime,
                             const infinilm::runtime::Tensor &hidden_states,
                             const infinilm::runtime::Tensor &residual) const;
    std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor> recv_pipeline_state(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Shape &token_shape) const;
    infinilm::runtime::Tensor forward_pipeline(
        const infinilm::runtime::Tensor &position_ids,
        infinilm::runtime::Tensor hidden_states,
        infinilm::runtime::Tensor residual,
        infinilm::global_state::ForwardContext &forward_context) const;

    Gemma4TextConfigData cfg_;
    double embed_scale_{1.0};
    double ple_embed_scale_{1.0};
    double ple_model_proj_scale_{1.0};
    double ple_input_scale_{1.0};
    size_t pp_size_{1};
    size_t pp_stage_{0};
    size_t tp_size_{1};
    size_t tp_rank_{0};
    size_t local_layer_begin_{0};
    size_t local_layer_end_{0};
    infinicclComm_t world_comm_{nullptr};
    infinilm::runtime::Device device_{infinilm::runtime::Device::Type::kCpu, 0};
    bool has_prev_boundary_scalar_{false};
    double prev_boundary_scalar_val_{1.0};
    infinilm::weights::Weight prev_boundary_scalar_;

    std::shared_ptr<infinilm::layers::Embedding> embed_tokens_;
    std::vector<std::shared_ptr<Gemma4DecoderLayer>> layers_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_;

    std::shared_ptr<infinilm::layers::Embedding> embed_tokens_per_layer_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> per_layer_model_projection_;
    std::shared_ptr<infinilm::layers::RMSNorm> per_layer_projection_norm_;

    std::shared_ptr<Gemma4RotaryCache> rope_sliding_;
    std::shared_ptr<Gemma4RotaryCache> rope_full_;

    mutable DecodeScratchBuffer embeds_buf_;
    mutable DecodeScratchBuffer ple_tok_buf_;
    mutable DecodeScratchBuffer ple_proj_buf_;
    mutable DecodeScratchBuffer ple_norm_buf_;
};

} // namespace infinilm::models::gemma4
