#pragma once

#include "../../global_state/forward_context.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_config.hpp"
#include <cstddef>
#include <memory>
#include <vector>

namespace infinilm::models::gemma4 {

/// Linear projection with optional learned activation clipping bounds
/// (`transformers.models.gemma4.modeling_gemma4.Gemma4ClippableLinear`), executed
/// entirely on the target device via native Add/Mul/Relu ops.
class Gemma4ClippableLinear : public infinilm::weights::ModelWeights {
public:
    Gemma4ClippableLinear(infinilm::runtime::Runtime &runtime,
                          size_t in_features,
                          size_t out_features,
                          bool use_clipped_linears,
                          infinilm::runtime::DataType dtype);

    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states) const;

private:
    bool use_clipped_linears_{false};
    infinilm::runtime::DataType dtype_{infinilm::runtime::DataType::kBFloat16};
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> linear_;

    infinilm::weights::Weight input_min_;
    infinilm::weights::Weight input_max_;
    infinilm::weights::Weight output_min_;
    infinilm::weights::Weight output_max_;

    bool has_in_min_{false};
    bool has_in_max_{false};
    bool has_out_min_{false};
    bool has_out_max_{false};
    infinilm::runtime::Tensor in_min_t_;
    infinilm::runtime::Tensor neg_in_max_t_;
    infinilm::runtime::Tensor out_min_t_;
    infinilm::runtime::Tensor neg_out_max_t_;
};

/// Parameter-free RMSNorm followed by linear projection into text hidden space
/// (`Gemma4MultimodalEmbedder`), shared by vision and audio encoders.
class Gemma4MultimodalEmbedder : public infinilm::weights::ModelWeights {
public:
    Gemma4MultimodalEmbedder(infinilm::runtime::Runtime &runtime,
                             size_t multimodal_hidden_size,
                             size_t text_hidden_size,
                             double rms_norm_eps,
                             infinilm::runtime::DataType dtype);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &inputs_embeds) const;

private:
    double rms_norm_eps_{1e-6};
    size_t multimodal_hidden_size_{0};
    infinilm::runtime::Tensor norm_ones_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> embedding_projection_;
};

/// 2D spatial RoPE cache for Gemma 4 Vision (independent x/y halves).
class Gemma4VisionRotaryCache {
public:
    Gemma4VisionRotaryCache(infinilm::runtime::Runtime &runtime,
                            size_t head_dim,
                            size_t max_pos,
                            double rope_theta,
                            infinilm::runtime::DataType dtype);

    void apply_2d_inplace(infinilm::runtime::Runtime &runtime,
                          infinilm::runtime::Tensor &q,
                          infinilm::runtime::Tensor &k,
                          const infinilm::runtime::Tensor &pos_x,
                          const infinilm::runtime::Tensor &pos_y) const;

private:
    size_t head_dim_{0};
    size_t spatial_dim_{0};
    infinilm::runtime::Tensor cos_sin_cache_;
};

class Gemma4VisionPatchEmbedder : public infinilm::weights::ModelWeights {
public:
    Gemma4VisionPatchEmbedder(infinilm::runtime::Runtime &runtime, const Gemma4VisionConfigData &cfg);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &pixel_values,
                                      const infinilm::runtime::Tensor &pos_x,
                                      const infinilm::runtime::Tensor &pos_y) const;

private:
    size_t hidden_size_{0};
    size_t position_embedding_size_{0};
    infinilm::runtime::Tensor neg_one_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> input_proj_;
    infinilm::weights::Weight position_embedding_table_;
};

class Gemma4VisionAttention : public infinilm::weights::ModelWeights {
public:
    Gemma4VisionAttention(infinilm::runtime::Runtime &runtime, const Gemma4VisionConfigData &cfg);

    std::vector<std::shared_ptr<infinilm::weights::ModelWeights>> loading_children() const override {
        auto result = ModelWeights::loading_children();
        if (qkv_proj_) {
            result.push_back(qkv_proj_);
        }
        return result;
    }

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      const Gemma4VisionRotaryCache &rope_cache,
                                      const infinilm::runtime::Tensor &pos_x,
                                      const infinilm::runtime::Tensor &pos_y) const;

private:
    size_t hidden_size_{0};
    size_t head_dim_{0};
    size_t num_heads_{0};
    size_t num_kv_heads_{0};
    double rms_norm_eps_{1e-6};

    std::shared_ptr<infinilm::layers::linear::QKVParallelLinear> qkv_proj_;
    std::shared_ptr<Gemma4ClippableLinear> q_proj_;
    std::shared_ptr<Gemma4ClippableLinear> k_proj_;
    std::shared_ptr<Gemma4ClippableLinear> v_proj_;
    std::shared_ptr<Gemma4ClippableLinear> o_proj_;
    std::shared_ptr<infinilm::layers::RMSNorm> q_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> k_norm_;
    infinilm::runtime::Tensor v_norm_ones_;
};

class Gemma4VisionMLP : public infinilm::weights::ModelWeights {
public:
    Gemma4VisionMLP(infinilm::runtime::Runtime &runtime, const Gemma4VisionConfigData &cfg);

    std::vector<std::shared_ptr<infinilm::weights::ModelWeights>> loading_children() const override {
        auto result = ModelWeights::loading_children();
        if (gate_up_proj_) {
            result.push_back(gate_up_proj_);
        }
        return result;
    }

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states) const;

private:
    std::shared_ptr<infinilm::layers::linear::GateUpParallelLinear> gate_up_proj_;
    std::shared_ptr<Gemma4ClippableLinear> gate_proj_;
    std::shared_ptr<Gemma4ClippableLinear> up_proj_;
    std::shared_ptr<Gemma4ClippableLinear> down_proj_;
};

class Gemma4VisionEncoderLayer : public infinilm::weights::ModelWeights {
public:
    Gemma4VisionEncoderLayer(infinilm::runtime::Runtime &runtime, const Gemma4VisionConfigData &cfg);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      const Gemma4VisionRotaryCache &rope_cache,
                                      const infinilm::runtime::Tensor &pos_x,
                                      const infinilm::runtime::Tensor &pos_y) const;

private:
    std::shared_ptr<Gemma4VisionAttention> self_attn_;
    std::shared_ptr<Gemma4VisionMLP> mlp_;
    std::shared_ptr<infinilm::layers::RMSNorm> input_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_attention_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_feedforward_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_;
};

class Gemma4VisionEncoder : public infinilm::weights::ModelWeights {
public:
    Gemma4VisionEncoder(infinilm::runtime::Runtime &runtime, const Gemma4VisionConfigData &cfg);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &inputs_embeds,
                                      const infinilm::runtime::Tensor &pos_x,
                                      const infinilm::runtime::Tensor &pos_y) const;

private:
    std::vector<std::shared_ptr<Gemma4VisionEncoderLayer>> layers_;
    std::shared_ptr<Gemma4VisionRotaryCache> rotary_emb_;
};

/// Config-driven Gemma 4 Vision Encoder (`Gemma4VisionModel`), supporting
/// variable image resolutions and optional post-pool standardization.
class Gemma4VisionModel : public infinilm::weights::ModelWeights {
public:
    Gemma4VisionModel(infinilm::runtime::Runtime &runtime, const Gemma4VisionConfigData &cfg);

    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &pixel_values,
                                      const infinilm::runtime::Tensor &image_position_ids,
                                      size_t patch_h,
                                      size_t patch_w) const;

private:
    Gemma4VisionConfigData cfg_;
    double root_hidden_size_{1.0};
    std::shared_ptr<Gemma4VisionPatchEmbedder> patch_embedder_;
    std::shared_ptr<Gemma4VisionEncoder> encoder_;
    infinilm::runtime::Tensor pool_weights_;

    infinilm::weights::Weight std_bias_;
    infinilm::weights::Weight std_scale_;
    infinilm::runtime::Tensor neg_std_bias_;
};

} // namespace infinilm::models::gemma4
