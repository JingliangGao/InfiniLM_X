#pragma once

#include "../../global_state/forward_context.hpp"
#include "../../layers/attention/attention.hpp"
#include "../../layers/common_modules.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include <memory>

namespace infinilm::models::gemma4 {

// Per-layer geometry of the Gemma4 text tower. `full_attention` layers use the
// wider 512-dim heads and the "proportional" rotary table; all other layers use
// 256-dim heads with standard RoPE.
struct Gemma4LayerGeometry {
    bool full_attention{false};
    size_t head_dim{0};
    size_t kv_heads{1};
    size_t intermediate_size{0};
    bool kv_shared{false};
    size_t kv_source{0};
};

// Rotary table shared by every layer of one type.
//
// Gemma4 uses two schemes:
//  * sliding layers: standard RoPE, theta=1e4, all 256 dims rotated;
//  * full layers: "proportional" RoPE, theta=1e6, where only the first quarter
//    of the inverse frequencies is nonzero and the rest are exact zeros (so the
//    trailing dimensions are rotated by an identity angle).
// Both are stored as a [max_seq, head_dim] table laid out as
// [cos(head_dim/2) | sin(head_dim/2)] and applied with NEOX half-split pairing
// (i, i + head_dim/2). That is exactly what the reference implementation does
// with `rotate_half` over a doubled frequency vector.
class Gemma4RotaryCache {
public:
    Gemma4RotaryCache(infinilm::runtime::Runtime &runtime, size_t head_dim, size_t rotated_pairs,
                      double theta, size_t max_seq_len, const infinilm::runtime::DataType &dtype);

    size_t head_dim() const { return head_dim_; }

    // `x` is [batch, seq, heads * head_dim]; `positions` is [batch, seq] or [seq].
    infinilm::runtime::Tensor apply(infinilm::runtime::Runtime &runtime,
                                    const infinilm::runtime::Tensor &x,
                                    const infinilm::runtime::Tensor &positions) const;

private:
    void upload(infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor &destination,
                std::vector<float> &values, const infinilm::runtime::Device &cpu_device,
                const infinilm::runtime::DataType &dtype, size_t rows, size_t cols);

    size_t head_dim_;
    infinilm::runtime::Device device_;
    infinilm::runtime::Tensor cos_sin_cache_;
    infinilm::runtime::Tensor sin_cache_;
    infinilm::runtime::Tensor cos_cache_;
};

// q/k RMSNorm -> RoPE -> cached attention -> o_proj.
class Gemma4Attention : public infinilm::weights::ModelWeights {
public:
    struct Result {
        infinilm::runtime::Tensor output;
        infinilm::runtime::Tensor key;
        infinilm::runtime::Tensor value;
    };

    Gemma4Attention(infinilm::runtime::Runtime &runtime,
                    const std::shared_ptr<infinilm::config::ModelConfig> &config, size_t layer_idx,
                    const engine::distributed::RankInfo &rank_info,
                    backends::AttentionBackend attention_backend,
                    std::shared_ptr<Gemma4RotaryCache> rope,
                    const Gemma4LayerGeometry &geometry);

    // `shared` carries the source layer's post-RoPE K/V for KV-sharing layers.
    Result forward(const infinilm::runtime::Tensor &positions,
                   const infinilm::runtime::Tensor &hidden_states,
                   infinilm::global_state::ForwardContext &forward_context,
                   const Result *shared) const;

private:
    size_t layer_idx_;
    Gemma4LayerGeometry geometry_;
    std::shared_ptr<Gemma4RotaryCache> rope_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> q_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> k_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> v_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> o_proj_;
    std::shared_ptr<infinilm::layers::RMSNorm> q_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> k_norm_;
    infinilm::runtime::Tensor v_norm_ones_;
    std::shared_ptr<infinilm::layers::attention::AttentionLayer> attn_;
    infinilm::weights::Weight kv_cache_k_scale_;
    infinilm::weights::Weight kv_cache_v_scale_;
    size_t num_heads_{0};
    double rms_norm_eps_{1e-6};
};

} // namespace infinilm::models::gemma4
