#include "gemma4_audio.hpp"

#include "../../execution/submit.hpp"
#include "../../utils.hpp"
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
    auto out = infinilm::runtime::Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
        a, b, out);
    INFINILM_TRACE_OP(Add, out);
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

infinilm::runtime::Tensor gpu_mul_scalar(infinilm::runtime::Runtime &runtime,
                                         const infinilm::runtime::Tensor &a,
                                         double alpha) {
    auto out = infinilm::runtime::Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        a, alpha, out);
    return out;
}

infinilm::runtime::Tensor gpu_silu(infinilm::runtime::Runtime &runtime,
                                   const infinilm::runtime::Tensor &a) {
    auto out = infinilm::runtime::Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Silu>(
        runtime, infini::ops::Silu::DefaultConfig(runtime.device().type()),
        a, out);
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

infinilm::runtime::Tensor gpu_sigmoid(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &a) {
    auto out = infinilm::runtime::Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Sigmoid>(
        runtime, infini::ops::Sigmoid::DefaultConfig(runtime.device().type()),
        a, out);
    return out;
}

infinilm::runtime::Tensor gpu_gemm(infinilm::runtime::Runtime &runtime,
                                   const infinilm::runtime::Tensor &a,
                                   const infinilm::runtime::Tensor &b,
                                   const std::vector<size_t> &out_shape) {
    auto out = infinilm::runtime::Tensor::empty(runtime, out_shape, a->dtype());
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

infinilm::runtime::Tensor upload_f32_vector_as_dtype(
    infinilm::runtime::Runtime &runtime,
    const std::vector<float> &vals,
    const std::vector<size_t> &shape,
    infinilm::runtime::DataType dtype,
    bool is_parameter = true) {
    auto cpu_dev = infinilm::runtime::Device(infinilm::runtime::Device::Type::kCpu, 0);
    auto out = is_parameter ? infinilm::runtime::Tensor::empty_parameter(runtime, shape, dtype)
                            : infinilm::runtime::Tensor::empty(runtime, shape, dtype);
    auto copy_cast = [&](auto dummy_tag) {
        using ElemT = decltype(dummy_tag);
        std::vector<ElemT> buf(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) {
            if constexpr (std::is_same_v<ElemT, float>) {
                buf[i] = vals[i];
            } else {
                buf[i] = ::utils::cast<ElemT, float>(vals[i]);
            }
        }
        auto host = infinilm::runtime::Tensor::from_blob(buf.data(), shape, dtype, cpu_dev);
        out->copy_from(runtime, host);
        runtime.syncStream();
    };
    if (dtype == infinilm::runtime::DataType::kFloat32) {
        copy_cast(float{});
    } else if (dtype == infinilm::runtime::DataType::kBFloat16) {
        copy_cast(bf16_t{});
    } else if (dtype == infinilm::runtime::DataType::kFloat16) {
        copy_cast(fp16_t{});
    } else {
        throw std::invalid_argument("Unsupported dtype in Gemma4 audio helper");
    }
    return out;
}

std::vector<float> download_to_f32(infinilm::runtime::Runtime &runtime,
                                   const infinilm::runtime::Tensor &t) {
    runtime.syncStream();
    auto c = t->contiguous(runtime);
    const size_t n = c->numel();
    std::vector<float> out(n);
    if (c->dtype() == infinilm::runtime::DataType::kFloat32) {
        if (c->device().type() == infinilm::runtime::Device::Type::kCpu) {
            std::memcpy(out.data(), c->data(), n * sizeof(float));
        } else {
            runtime.memcpyD2H(out.data(), c->data(), n * sizeof(float));
        }
        return out;
    }
    std::vector<uint16_t> raw(n);
    if (c->device().type() == infinilm::runtime::Device::Type::kCpu) {
        std::memcpy(raw.data(), c->data(), n * sizeof(uint16_t));
    } else {
        runtime.memcpyD2H(raw.data(), c->data(), n * sizeof(uint16_t));
    }
    for (size_t i = 0; i < n; ++i) {
        out[i] = (c->dtype() == infinilm::runtime::DataType::kBFloat16)
                   ? bf16_to_f32(raw[i])
                   : f16_to_f32(raw[i]);
    }
    return out;
}

} // namespace

Gemma4AudioSubSampleLayer::Gemma4AudioSubSampleLayer(
    infinilm::runtime::Runtime &runtime,
    size_t in_channels,
    size_t out_channels,
    double norm_eps,
    infinilm::runtime::DataType dtype)
    : out_channels_(out_channels), norm_eps_(norm_eps) {
    conv_weight_ = infinilm::weights::Weight(runtime, {out_channels, in_channels, 3, 3}, dtype);
    norm_weight_ = infinilm::weights::Weight(runtime, {out_channels}, dtype);
    this->bind_weight("conv.weight", conv_weight_);
    this->bind_weight("norm.weight", norm_weight_);
}

infinilm::runtime::Tensor Gemma4AudioSubSampleLayer::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    size_t &valid_t) const {
    const auto in_shape = hidden_states->shape(); // [1, C_in, T_in, W_in]
    const size_t t_in = in_shape[2];
    const size_t w_in = in_shape[3];

    auto masked = hidden_states;
    if (valid_t < t_in) {
        masked = gpu_fill_shape(runtime, in_shape, 0.0, hidden_states->dtype());
        if (valid_t > 0) {
            auto src = hidden_states->narrow({{2, 0, valid_t}});
            auto dst = masked->narrow({{2, 0, valid_t}});
            infinilm::execution::submit<infini::ops::Copy>(
                runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
                src, false, dst);
        }
    }

    const size_t t_out = (t_in + 2 - 3) / 2 + 1;
    const size_t w_out = (w_in + 2 - 3) / 2 + 1;
    auto conv_out = infinilm::runtime::Tensor::empty(
        runtime, {in_shape[0], out_channels_, t_out, w_out}, hidden_states->dtype());
    infinilm::execution::submit<infini::ops::Convolution>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Convolution::DefaultConfig(runtime.device().type()),
        masked, conv_weight_.tensor(), std::optional<infinilm::runtime::Tensor>{},
        std::vector<int64_t>{2, 2}, std::vector<int64_t>{1, 1}, std::vector<int64_t>{1, 1},
        false, std::vector<int64_t>{0, 0}, int64_t{1}, conv_out);
    INFINILM_TRACE_OP(Convolution, conv_out);

    auto nhwc = conv_out->permute({0, 2, 3, 1})->contiguous(runtime);
    auto normed = infinilm::runtime::Tensor::empty(runtime, nhwc->shape(), nhwc->dtype());
    infinilm::execution::submit<infini::ops::LayerNorm>(
        runtime, infini::ops::LayerNorm::DefaultConfig(runtime.device().type()),
        nhwc, norm_weight_.tensor(), std::optional<infinilm::runtime::Tensor>{},
        static_cast<float>(norm_eps_), normed);
    INFINILM_TRACE_OP(LayerNorm, normed);

    auto act = gpu_relu(runtime, normed);
    valid_t = (valid_t + 1) / 2;
    return act->permute({0, 3, 1, 2})->contiguous(runtime);
}

Gemma4AudioSubSampleConvProjection::Gemma4AudioSubSampleConvProjection(
    infinilm::runtime::Runtime &runtime,
    const Gemma4AudioConfigData &cfg) {
    const size_t c0 = cfg.subsampling_conv_channels[0];
    const size_t c1 = cfg.subsampling_conv_channels[1];
    layer0_ = this->bind_child(
        "layer0",
        std::make_shared<Gemma4AudioSubSampleLayer>(runtime, 1, c0, cfg.rms_norm_eps, cfg.dtype));
    layer1_ = this->bind_child(
        "layer1",
        std::make_shared<Gemma4AudioSubSampleLayer>(runtime, c0, c1, cfg.rms_norm_eps, cfg.dtype));
    const size_t w1 = (cfg.input_feat_size + 2 - 3) / 2 + 1;
    const size_t w2 = (w1 + 2 - 3) / 2 + 1;
    const size_t proj_in_dim = w2 * c1;
    input_proj_linear_ = this->bind_child(
        "input_proj_linear",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, proj_in_dim, cfg.hidden_size, false, cfg.dtype));
}

infinilm::runtime::Tensor Gemma4AudioSubSampleConvProjection::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input_features,
    size_t &valid_t) const {
    const size_t t_mel = input_features->size(0);
    const size_t n_mels = input_features->size(1);
    auto h = input_features->contiguous(runtime)->view({1, 1, t_mel, n_mels});
    h = layer0_->forward(runtime, h, valid_t);
    h = layer1_->forward(runtime, h, valid_t);
    const auto shape = h->shape(); // [1, c1, t2, w2]
    auto flat = h->permute({0, 2, 3, 1})
                    ->contiguous(runtime)
                    ->view({shape[2], shape[3] * shape[1]});
    return input_proj_linear_->forward(runtime, flat);
}

Gemma4AudioFeedForward::Gemma4AudioFeedForward(infinilm::runtime::Runtime &runtime,
                                               const Gemma4AudioConfigData &cfg)
    : residual_weight_(cfg.residual_weight) {
    const size_t ffn_dim = cfg.hidden_size * 4;
    ffw_layer_1_ = this->bind_child(
        "ffw_layer_1",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, cfg.hidden_size, ffn_dim, cfg.use_clipped_linears, cfg.dtype));
    ffw_layer_2_ = this->bind_child(
        "ffw_layer_2",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, ffn_dim, cfg.hidden_size, cfg.use_clipped_linears, cfg.dtype));
    pre_layer_norm_ = this->bind_child(
        "pre_layer_norm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype));
    post_layer_norm_ = this->bind_child(
        "post_layer_norm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype));
}

infinilm::runtime::Tensor Gemma4AudioFeedForward::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
    auto h = pre_layer_norm_->forward(runtime, hidden_states);
    h = ffw_layer_1_->forward(runtime, h);
    h = gpu_silu(runtime, h);
    h = ffw_layer_2_->forward(runtime, h);
    h = post_layer_norm_->forward(runtime, h);
    h = gpu_mul_scalar(runtime, h, residual_weight_);
    return gpu_add(runtime, hidden_states, h);
}

Gemma4AudioAttention::Gemma4AudioAttention(infinilm::runtime::Runtime &runtime,
                                           const Gemma4AudioConfigData &cfg)
    : hidden_size_(cfg.hidden_size),
      num_heads_(cfg.num_attention_heads),
      head_dim_(cfg.hidden_size / cfg.num_attention_heads),
      chunk_size_(cfg.attention_chunk_size),
      max_past_horizon_(cfg.attention_context_left - 1),
      max_future_horizon_(cfg.attention_context_right),
      context_size_(cfg.attention_chunk_size + cfg.attention_context_left - 1 + cfg.attention_context_right),
      q_scale_(std::pow(static_cast<double>(cfg.hidden_size / cfg.num_attention_heads), -0.5) / std::log(2.0)),
      k_scale_(std::log(1.0 + std::exp(1.0)) / std::log(2.0)),
      softcap_(cfg.attention_logit_cap),
      dtype_(cfg.dtype) {
    q_proj_ = this->bind_child(
        "q_proj",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, hidden_size_, num_heads_ * head_dim_, cfg.use_clipped_linears, dtype_));
    k_proj_ = this->bind_child(
        "k_proj",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, hidden_size_, num_heads_ * head_dim_, cfg.use_clipped_linears, dtype_));
    v_proj_ = this->bind_child(
        "v_proj",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, hidden_size_, num_heads_ * head_dim_, cfg.use_clipped_linears, dtype_));
    post_ = this->bind_child(
        "post",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, hidden_size_, hidden_size_, cfg.use_clipped_linears, dtype_));
    relative_k_proj_ = this->bind_child(
        "relative_k_proj",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, hidden_size_, num_heads_ * head_dim_, false, dtype_));
    per_dim_scale_ = infinilm::weights::Weight(runtime, {head_dim_}, dtype_);
    this->bind_weight("per_dim_scale", per_dim_scale_);

    neg_softcap_ = gpu_fill_scalar(runtime, -softcap_, dtype_);
}

void Gemma4AudioAttention::process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool) {
    const auto w = download_to_f32(runtime, per_dim_scale_.tensor());
    std::vector<float> tiled(hidden_size_);
    for (size_t h = 0; h < num_heads_; ++h) {
        for (size_t d = 0; d < head_dim_; ++d) {
            const float softp = std::log1p(std::exp(w[d]));
            tiled[h * head_dim_ + d] = static_cast<float>(q_scale_) * softp;
        }
    }
    q_dim_mult_ = upload_f32_vector_as_dtype(runtime, tiled, {1, hidden_size_}, dtype_);
}

infinilm::runtime::Tensor Gemma4AudioAttention::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &rel_pos_enc,
    const infinilm::runtime::Tensor &blocked_mask) const {
    const size_t t = hidden_states->size(0);
    const size_t num_blocks = (t + chunk_size_ - 1) / chunk_size_;
    const size_t padded_t = num_blocks * chunk_size_;

    auto q_scaled = gpu_mul(runtime, q_proj_->forward(runtime, hidden_states), q_dim_mult_);
    auto k_scaled = gpu_mul_scalar(runtime, k_proj_->forward(runtime, hidden_states), k_scale_);
    auto v_proj_out = v_proj_->forward(runtime, hidden_states);

    // Write the padded layout in head order directly. With a single block
    // the padded K/V tensor is already the entire attention window.
    auto pad_heads = [&](const infinilm::runtime::Tensor &x, size_t length, size_t offset) {
        auto padded = gpu_fill_shape(runtime, {num_heads_, length, head_dim_}, 0.0, dtype_);
        auto dst = padded->narrow({{1, offset, t}});
        auto src = x->view({t, num_heads_, head_dim_})->permute({1, 0, 2});
        infinilm::execution::submit<infini::ops::Copy>(
            runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()), src, false, dst);
        return padded;
    };
    auto queries = padded_t == t
                     ? q_scaled->view({t, num_heads_, head_dim_})->permute({1, 0, 2})->contiguous(runtime)
                     : pad_heads(q_scaled, padded_t, 0);

    auto extract_context = [&](const infinilm::runtime::Tensor &x_2d) {
        if (num_blocks == 1) {
            return pad_heads(x_2d, context_size_, max_past_horizon_);
        }
        const size_t ctx_buf_len = max_past_horizon_ + padded_t + max_future_horizon_;
        auto x_pad = gpu_fill_shape(runtime, {ctx_buf_len, num_heads_, head_dim_}, 0.0, dtype_);
        auto x_dst = x_pad->narrow({{0, max_past_horizon_, t}});
        infinilm::execution::submit<infini::ops::Copy>(
            runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
            x_2d->view({t, num_heads_, head_dim_}), false, x_dst);

        // Adjacent windows overlap. Read them directly in head-major order,
        // materializing only the packed tensor consumed by the batched GEMM.
        const auto &stride = x_pad->strides();
        return x_pad->as_strided(
                        {num_heads_, num_blocks, context_size_, head_dim_},
                        {stride[1], static_cast<infinilm::runtime::Stride>(chunk_size_) * stride[0],
                         stride[0], stride[2]})
            ->contiguous(runtime);
    };

    auto k_ctx = extract_context(k_scaled);
    auto v_ctx = extract_context(v_proj_out);

    auto q_ac = queries->view({num_heads_ * num_blocks, chunk_size_, head_dim_});
    auto k_ac_t = k_ctx->view({num_heads_ * num_blocks, context_size_, head_dim_})->permute({0, 2, 1});
    auto matrix_ac = gpu_gemm(runtime, q_ac, k_ac_t, {num_heads_ * num_blocks, chunk_size_, context_size_})
                         ->view({num_heads_, num_blocks, chunk_size_, context_size_});

    const size_t pos_len = rel_pos_enc->size(0);
    auto rel_pos_mut = rel_pos_enc;
    auto rel_k = relative_k_proj_->forward(runtime, rel_pos_mut)
                     ->view({pos_len, num_heads_, head_dim_})
                     ->permute({1, 2, 0}); // [H, D, pos_len]
    auto q_bd = queries->view({num_heads_, num_blocks * chunk_size_, head_dim_});
    auto bd_raw = gpu_gemm(runtime, q_bd, rel_k, {num_heads_, num_blocks * chunk_size_, pos_len})
                      ->view({num_heads_ * num_blocks * chunk_size_, pos_len});

    // _rel_shift: pad rightmost dim from pos_len to context_size + 1, then flatten chunk*(ctx+1) and slice chunk*ctx.
    auto bd_pad = gpu_fill_shape(
        runtime, {num_heads_ * num_blocks * chunk_size_, context_size_ + 1}, 0.0, dtype_);
    auto bd_dst = bd_pad->narrow({{1, 0, pos_len}});
    infinilm::execution::submit<infini::ops::Copy>(
        runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
        bd_raw, false, bd_dst);
    auto matrix_bd = bd_pad->view({num_heads_ * num_blocks, chunk_size_ * (context_size_ + 1)})
                         ->narrow({{1, 0, chunk_size_ * context_size_}})
                         ->contiguous(runtime)
                         ->view({num_heads_, num_blocks, chunk_size_, context_size_});

    auto attn_logits = gpu_add(runtime, matrix_ac, matrix_bd);
    if (softcap_ > 0.0) {
        auto s = gpu_mul_scalar(runtime, attn_logits, 2.0 / softcap_);
        auto sig = gpu_sigmoid(runtime, s);
        auto scaled = gpu_mul_scalar(runtime, sig, 2.0 * softcap_);
        attn_logits = gpu_add(runtime, scaled, neg_softcap_->view({1, 1, 1, 1}));
    }

    auto masked = gpu_add(runtime, attn_logits, blocked_mask);
    auto probs = masked->view({num_heads_ * num_blocks * chunk_size_, context_size_});
    infinilm::execution::submit<infini::ops::Softmax>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Softmax::DefaultConfig(runtime.device().type()),
        probs, int64_t{-1}, std::optional<infini::ops::DataType>{}, probs);
    INFINILM_TRACE_OP(CausalSoftmax, probs);

    auto probs_bmm = masked->view({num_heads_ * num_blocks, chunk_size_, context_size_});
    auto v_bmm = v_ctx->view({num_heads_ * num_blocks, context_size_, head_dim_});
    auto attn_out = gpu_gemm(runtime, probs_bmm, v_bmm, {num_heads_ * num_blocks, chunk_size_, head_dim_});

    auto out_t = attn_out->view({num_heads_, padded_t, head_dim_})
                     ->permute({1, 0, 2})
                     ->contiguous(runtime)
                     ->narrow({{0, 0, t}})
                     ->contiguous(runtime)
                     ->view({t, hidden_size_});
    return post_->forward(runtime, out_t);
}

Gemma4AudioLightConv1d::Gemma4AudioLightConv1d(infinilm::runtime::Runtime &runtime,
                                               const Gemma4AudioConfigData &cfg)
    : hidden_size_(cfg.hidden_size), conv_kernel_size_(cfg.conv_kernel_size) {
    pre_layer_norm_ = this->bind_child(
        "pre_layer_norm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden_size_, cfg.rms_norm_eps, cfg.dtype));
    linear_start_ = this->bind_child(
        "linear_start",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, hidden_size_, hidden_size_ * 2, cfg.use_clipped_linears, cfg.dtype));
    depthwise_conv1d_weight_ = infinilm::weights::Weight(
        runtime, {hidden_size_, 1, conv_kernel_size_}, cfg.dtype);
    this->bind_weight("depthwise_conv1d.weight", depthwise_conv1d_weight_);
    conv_norm_ = this->bind_child(
        "conv_norm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden_size_, cfg.rms_norm_eps, cfg.dtype));
    linear_end_ = this->bind_child(
        "linear_end",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, hidden_size_, hidden_size_, cfg.use_clipped_linears, cfg.dtype));
}

infinilm::runtime::Tensor Gemma4AudioLightConv1d::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
    const size_t t = hidden_states->size(0);
    auto h = pre_layer_norm_->forward(runtime, hidden_states);
    h = linear_start_->forward(runtime, h); // [T, 2*H]

    auto a = h->narrow({{1, 0, hidden_size_}})->contiguous(runtime);
    auto b = h->narrow({{1, hidden_size_, hidden_size_}})->contiguous(runtime);
    auto glu = gpu_mul(runtime, a, gpu_sigmoid(runtime, b));

    auto glu_t = glu->view({1, t, hidden_size_})->permute({0, 2, 1})->contiguous(runtime); // [1, H, T]
    const size_t left_pad = conv_kernel_size_ - 1;
    auto padded = gpu_fill_shape(runtime, {1, hidden_size_, t + left_pad}, 0.0, hidden_states->dtype());
    auto pad_dst = padded->narrow({{2, left_pad, t}});
    infinilm::execution::submit<infini::ops::Copy>(
        runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
        glu_t, false, pad_dst);

    auto conv_out = infinilm::runtime::Tensor::empty(runtime, {1, hidden_size_, t}, hidden_states->dtype());
    infinilm::execution::submit<infini::ops::Convolution>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Convolution::DefaultConfig(runtime.device().type()),
        padded, depthwise_conv1d_weight_.tensor(), std::optional<infinilm::runtime::Tensor>{},
        std::vector<int64_t>{1}, std::vector<int64_t>{0}, std::vector<int64_t>{1},
        false, std::vector<int64_t>{0}, static_cast<int64_t>(hidden_size_), conv_out);
    INFINILM_TRACE_OP(Convolution, conv_out);

    auto x = conv_out->permute({0, 2, 1})->contiguous(runtime)->view({t, hidden_size_});
    x = conv_norm_->forward(runtime, x);
    x = gpu_silu(runtime, x);
    x = linear_end_->forward(runtime, x);
    return gpu_add(runtime, hidden_states, x);
}

Gemma4AudioLayer::Gemma4AudioLayer(infinilm::runtime::Runtime &runtime, const Gemma4AudioConfigData &cfg) {
    feed_forward1_ = this->bind_child("feed_forward1", std::make_shared<Gemma4AudioFeedForward>(runtime, cfg));
    feed_forward2_ = this->bind_child("feed_forward2", std::make_shared<Gemma4AudioFeedForward>(runtime, cfg));
    self_attn_ = this->bind_child("self_attn", std::make_shared<Gemma4AudioAttention>(runtime, cfg));
    lconv1d_ = this->bind_child("lconv1d", std::make_shared<Gemma4AudioLightConv1d>(runtime, cfg));
    norm_pre_attn_ = this->bind_child(
        "norm_pre_attn",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype));
    norm_post_attn_ = this->bind_child(
        "norm_post_attn",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype));
    norm_out_ = this->bind_child(
        "norm_out",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype));
}

infinilm::runtime::Tensor Gemma4AudioLayer::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &rel_pos_enc,
    const infinilm::runtime::Tensor &blocked_mask) const {
    auto h = feed_forward1_->forward(runtime, hidden_states);
    auto residual = h;
    h = norm_pre_attn_->forward(runtime, h);
    h = self_attn_->forward(runtime, h, rel_pos_enc, blocked_mask);
    h = norm_post_attn_->forward(runtime, h);
    h = gpu_add(runtime, residual, h);
    h = lconv1d_->forward(runtime, h);
    h = feed_forward2_->forward(runtime, h);
    return norm_out_->forward(runtime, h);
}

Gemma4AudioModel::Gemma4AudioModel(infinilm::runtime::Runtime &runtime, const Gemma4AudioConfigData &cfg)
    : cfg_(cfg) {
    subsample_conv_projection_ = this->bind_child(
        "subsample_conv_projection",
        std::make_shared<Gemma4AudioSubSampleConvProjection>(runtime, cfg_));

    const size_t max_past = cfg_.attention_context_left - 1;
    const size_t context_size = cfg_.attention_chunk_size + max_past + cfg_.attention_context_right;
    const size_t pos_len = context_size / 2 + 1;
    const size_t half_h = cfg_.hidden_size / 2;
    const double log_inc = std::log(10000.0) / static_cast<double>(std::max<size_t>(half_h - 1, 1));
    std::vector<float> inv_ts(half_h);
    for (size_t k = 0; k < half_h; ++k) {
        inv_ts[k] = std::exp(static_cast<double>(k) * -log_inc);
    }
    std::vector<float> pos_buf(pos_len * cfg_.hidden_size);
    for (size_t i = 0; i < pos_len; ++i) {
        const float pos = static_cast<float>(static_cast<int64_t>(context_size / 2) - static_cast<int64_t>(i));
        for (size_t k = 0; k < half_h; ++k) {
            const float angle = pos * inv_ts[k];
            pos_buf[i * cfg_.hidden_size + k] = std::sin(angle);
            pos_buf[i * cfg_.hidden_size + half_h + k] = std::cos(angle);
        }
    }
    rel_pos_enc_ = upload_f32_vector_as_dtype(runtime, pos_buf, {pos_len, cfg_.hidden_size}, cfg_.dtype);

    layers_.reserve(cfg_.num_hidden_layers);
    for (size_t i = 0; i < cfg_.num_hidden_layers; ++i) {
        layers_.push_back(this->bind_child(
            "layers." + std::to_string(i),
            std::make_shared<Gemma4AudioLayer>(runtime, cfg_)));
    }
    output_proj_ = this->bind_child(
        "output_proj",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, cfg_.hidden_size, cfg_.output_proj_dims, true, cfg_.dtype));
}

infinilm::runtime::Tensor Gemma4AudioModel::build_blocked_mask(
    infinilm::runtime::Runtime &runtime,
    size_t seq_len,
    size_t valid_len) const {
    const size_t chunk = cfg_.attention_chunk_size;
    const int64_t max_past = static_cast<int64_t>(cfg_.attention_context_left) - 1;
    const int64_t max_future = static_cast<int64_t>(cfg_.attention_context_right);
    const size_t context_size = chunk + static_cast<size_t>(max_past) + static_cast<size_t>(max_future);
    const size_t num_blocks = (seq_len + chunk - 1) / chunk;
    const float invalid_val = static_cast<float>(cfg_.attention_invalid_logits_value);

    const size_t per_head = num_blocks * chunk * context_size;
    std::vector<float> mask_buf(per_head, invalid_val);
    for (size_t b = 0; b < num_blocks; ++b) {
        for (size_t r = 0; r < chunk; ++r) {
            const int64_t q_idx = static_cast<int64_t>(b * chunk + r);
            if (q_idx >= static_cast<int64_t>(valid_len)) {
                continue;
            }
            for (size_t c = 0; c < context_size; ++c) {
                const int64_t kv_idx = static_cast<int64_t>(b * chunk) + static_cast<int64_t>(c) - max_past;
                if (kv_idx < 0 || kv_idx >= static_cast<int64_t>(valid_len)) {
                    continue;
                }
                const int64_t dist = q_idx - kv_idx;
                // Transformers uses exclusive window limits on both sides.
                const bool ok = (dist >= 0 && dist < max_past) || (dist < 0 && -dist < max_future);
                if (ok) {
                    mask_buf[(b * chunk + r) * context_size + c] = 0.0f;
                }
            }
        }
    }
    return upload_f32_vector_as_dtype(
        runtime, mask_buf, {1, num_blocks, chunk, context_size}, cfg_.dtype, /*is_parameter=*/false);
}

infinilm::runtime::Tensor Gemma4AudioModel::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input_features,
    size_t valid_mel_frames) const {
    size_t valid_t = valid_mel_frames;
    auto h = subsample_conv_projection_->forward(runtime, input_features, valid_t);
    const size_t seq_len = h->size(0);
    auto blocked_mask = build_blocked_mask(runtime, seq_len, valid_t);
    for (const auto &layer : layers_) {
        h = layer->forward(runtime, h, rel_pos_enc_, blocked_mask);
    }
    h = output_proj_->forward(runtime, h);
    if (valid_t < seq_len) {
        h = h->narrow({{0, 0, valid_t}})->contiguous(runtime);
    }
    return h;
}

} // namespace infinilm::models::gemma4
