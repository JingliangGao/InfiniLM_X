#pragma once

#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_config.hpp"
#include "gemma4_vision.hpp"
#include <cstddef>
#include <memory>
#include <vector>

namespace infinilm::models::gemma4 {

class Gemma4AudioSubSampleLayer : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioSubSampleLayer(infinilm::runtime::Runtime &runtime,
                              size_t in_channels,
                              size_t out_channels,
                              double norm_eps,
                              infinilm::runtime::DataType dtype);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      size_t &valid_t) const;

private:
    size_t out_channels_{0};
    double norm_eps_{1e-6};
    infinilm::weights::Weight conv_weight_;
    infinilm::weights::Weight norm_weight_;
};

class Gemma4AudioSubSampleConvProjection : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioSubSampleConvProjection(infinilm::runtime::Runtime &runtime,
                                       const Gemma4AudioConfigData &cfg);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &input_features,
                                      size_t &valid_t) const;

private:
    std::shared_ptr<Gemma4AudioSubSampleLayer> layer0_;
    std::shared_ptr<Gemma4AudioSubSampleLayer> layer1_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> input_proj_linear_;
};

class Gemma4AudioFeedForward : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioFeedForward(infinilm::runtime::Runtime &runtime, const Gemma4AudioConfigData &cfg);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states) const;

private:
    double residual_weight_{0.5};
    std::shared_ptr<Gemma4ClippableLinear> ffw_layer_1_;
    std::shared_ptr<Gemma4ClippableLinear> ffw_layer_2_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_layer_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_layer_norm_;
};

class Gemma4AudioAttention : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioAttention(infinilm::runtime::Runtime &runtime, const Gemma4AudioConfigData &cfg);

    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      const infinilm::runtime::Tensor &rel_pos_enc,
                                      const infinilm::runtime::Tensor &blocked_mask) const;

private:
    size_t hidden_size_{0};
    size_t num_heads_{0};
    size_t head_dim_{0};
    size_t chunk_size_{12};
    size_t max_past_horizon_{12};
    size_t max_future_horizon_{0};
    size_t context_size_{24};
    double q_scale_{1.0};
    double k_scale_{1.0};
    double softcap_{50.0};
    infinilm::runtime::DataType dtype_{infinilm::runtime::DataType::kBFloat16};

    std::shared_ptr<Gemma4ClippableLinear> q_proj_;
    std::shared_ptr<Gemma4ClippableLinear> k_proj_;
    std::shared_ptr<Gemma4ClippableLinear> v_proj_;
    std::shared_ptr<Gemma4ClippableLinear> post_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> relative_k_proj_;
    infinilm::weights::Weight per_dim_scale_;

    infinilm::runtime::Tensor q_dim_mult_;
    infinilm::runtime::Tensor neg_softcap_;
};

class Gemma4AudioLightConv1d : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioLightConv1d(infinilm::runtime::Runtime &runtime, const Gemma4AudioConfigData &cfg);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states) const;

private:
    size_t hidden_size_{0};
    size_t conv_kernel_size_{5};
    std::shared_ptr<infinilm::layers::RMSNorm> pre_layer_norm_;
    std::shared_ptr<Gemma4ClippableLinear> linear_start_;
    infinilm::weights::Weight depthwise_conv1d_weight_;
    std::shared_ptr<infinilm::layers::RMSNorm> conv_norm_;
    std::shared_ptr<Gemma4ClippableLinear> linear_end_;
};

class Gemma4AudioLayer : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioLayer(infinilm::runtime::Runtime &runtime, const Gemma4AudioConfigData &cfg);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      const infinilm::runtime::Tensor &rel_pos_enc,
                                      const infinilm::runtime::Tensor &blocked_mask) const;

private:
    std::shared_ptr<Gemma4AudioFeedForward> feed_forward1_;
    std::shared_ptr<Gemma4AudioFeedForward> feed_forward2_;
    std::shared_ptr<Gemma4AudioAttention> self_attn_;
    std::shared_ptr<Gemma4AudioLightConv1d> lconv1d_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_pre_attn_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_post_attn_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_out_;
};

/// Config-driven Gemma 4 Conformer Audio Encoder (`Gemma4AudioModel`), executing
/// entirely on the selected GPU via native Convolution, LayerNorm, Silu, Sigmoid, Gemm, Softmax ops.
class Gemma4AudioModel : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioModel(infinilm::runtime::Runtime &runtime, const Gemma4AudioConfigData &cfg);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &input_features,
                                      size_t valid_mel_frames) const;

private:
    infinilm::runtime::Tensor build_blocked_mask(infinilm::runtime::Runtime &runtime,
                                                 size_t seq_len,
                                                 size_t valid_len) const;

    Gemma4AudioConfigData cfg_;
    std::shared_ptr<Gemma4AudioSubSampleConvProjection> subsample_conv_projection_;
    infinilm::runtime::Tensor rel_pos_enc_;
    std::vector<std::shared_ptr<Gemma4AudioLayer>> layers_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> output_proj_;
};

} // namespace infinilm::models::gemma4
