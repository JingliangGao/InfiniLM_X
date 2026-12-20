#pragma once

#include "../../backends/attention_backends.hpp"
#include "../../execution/submit.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/linear/fused_linear.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_config.hpp"
#include "gemma4_workspace.hpp"
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4 {

class Gemma4RotaryCache {
public:
    Gemma4RotaryCache(infinilm::runtime::Runtime &runtime,
                      size_t head_dim,
                      size_t max_seq_len,
                      double theta,
                      const std::string &rope_type,
                      double partial_rotary_factor,
                      double factor,
                      infinilm::runtime::DataType dtype);

    void apply_inplace(infinilm::runtime::Runtime &runtime,
                       infinilm::runtime::Tensor &x,
                       const infinilm::runtime::Tensor &positions_2d) const;

    size_t head_dim() const { return head_dim_; }

    const infinilm::runtime::Tensor &cos_sin_cache() const { return cos_sin_cache_; }

private:
    size_t head_dim_{0};
    size_t max_seq_len_{0};
    infinilm::runtime::DataType dtype_{infinilm::runtime::DataType::kBFloat16};
    infinilm::runtime::Tensor cos_sin_cache_;
    std::decay_t<decltype(infini::ops::RotaryEmbedding::DefaultConfig(infinilm::runtime::Device::Type::kCpu))> rope_config_;
};

// Scoped to one model forward. Layers in each group see identical positions,
// window size and image spans, including when running a single pipeline stage.
struct Gemma4PrefillMasks {
    infinilm::runtime::Tensor full;
    infinilm::runtime::Tensor sliding;
};

class Gemma4Attention : public infinilm::weights::ModelWeights {
public:
    Gemma4Attention(infinilm::runtime::Runtime &runtime,
                    const Gemma4TextConfigData &cfg,
                    size_t layer_idx,
                    const infinilm::engine::distributed::RankInfo &rank_info,
                    infinilm::backends::AttentionBackend attention_backend);

    std::vector<std::shared_ptr<infinilm::weights::ModelWeights>> loading_children() const override {
        auto result = ModelWeights::loading_children();
        if (qkv_proj_) {
            result.push_back(qkv_proj_);
        }
        return result;
    }

    infinilm::runtime::Tensor forward(
        const infinilm::runtime::Tensor &position_ids,
        const infinilm::runtime::Tensor &hidden_states,
        const Gemma4RotaryCache &rope_cache,
        infinilm::global_state::ForwardContext &forward_context,
        Gemma4PrefillMasks &masks,
        const std::vector<std::pair<size_t, size_t>> &vision_spans = {}) const;

    size_t layer_idx() const { return layer_idx_; }
    size_t head_dim() const { return head_dim_; }
    size_t num_kv_heads() const { return num_kv_heads_; }
    bool is_kv_shared() const { return is_kv_shared_; }

private:
    size_t layer_idx_{0};
    size_t kv_source_layer_idx_{0};
    size_t hidden_size_{0};
    size_t head_dim_{0};
    size_t num_heads_{0};
    size_t num_kv_heads_{0};
    size_t sliding_window_{0};
    double rms_norm_eps_{1e-6};
    bool is_sliding_{false};
    bool is_kv_shared_{false};
    bool use_k_eq_v_{false};
    infinilm::backends::AttentionBackend attention_backend_;

    std::shared_ptr<infinilm::layers::linear::QKVParallelLinear> qkv_proj_;
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> q_proj_;
    std::shared_ptr<infinilm::nn::BaseLinear> k_proj_;
    std::shared_ptr<infinilm::layers::linear::RowParallelLinear> o_proj_;
    std::shared_ptr<infinilm::layers::RMSNorm> q_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> k_norm_;
    infinilm::runtime::Tensor v_norm_ones_;
    infini::ops::GemmConfig gemm_config_{infini::ops::GemmConfig::Fp32Precision::DefaultFast};
    std::decay_t<decltype(infini::ops::RmsNorm::DefaultConfig(infinilm::runtime::Device::Type::kCpu))> rmsnorm_config_;
    std::decay_t<decltype(infini::ops::Copy::DefaultConfig(infinilm::runtime::Device::Type::kCpu))> copy_config_;
    std::decay_t<decltype(infini::ops::Softmax::DefaultConfig(infinilm::runtime::Device::Type::kCpu))> softmax_config_;

    // Decode-phase reusable scratch tensors (per layer, persistent across steps).
    mutable DecodeScratchBuffer qkv_buf_;
    mutable DecodeScratchBuffer q_out_buf_;
    mutable DecodeScratchBuffer attn_weight_buf_;
    mutable DecodeScratchBuffer attn_out_buf_;
    mutable DecodeScratchBuffer o_proj_buf_;
};

} // namespace infinilm::models::gemma4
