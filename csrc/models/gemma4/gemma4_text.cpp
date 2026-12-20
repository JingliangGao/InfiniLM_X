#include "gemma4_text.hpp"

#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/optional_fusion.hpp"
#include "../../execution/submit.hpp"
#include "../../utils.hpp"
#include "gemma4_expert_map.hpp"
#include "gemma4_ops.hpp"
#include "runtime/runtime.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace infinilm::models::gemma4 {
namespace {

// Both single-token activation kernels stage a float per input element.
[[maybe_unused]] constexpr size_t kGemvMaxInputElements = 48 * 1024 / sizeof(float);

std::pair<size_t, size_t> gemma4_pipeline_layer_range(size_t num_layers, size_t pp_size, size_t pp_stage) {
    if (pp_size == 0 || pp_stage >= pp_size) {
        throw std::invalid_argument("Gemma4 invalid pipeline parallel rank");
    }
    if (pp_size == 1) {
        return {0, num_layers};
    }
    std::vector<size_t> counts(pp_size, num_layers / pp_size);
    for (size_t i = 0; i < num_layers % pp_size; ++i) {
        ++counts[i];
    }
    // Stage 0 holds embedding (+vision/audio) on the largest card and the last
    // stage holds embedding for the tied LM head on a smaller card; shift two
    // layers from the last stage to stage 0 to balance device memory.
    if (counts.back() > 3) {
        counts.front() += 2;
        counts.back() -= 2;
    }
    size_t begin = 0;
    for (size_t stage = 0; stage < pp_stage; ++stage) {
        begin += counts[stage];
    }
    return {begin, begin + counts[pp_stage]};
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

void gelu_tanh_mul_inplace(infinilm::runtime::Runtime &runtime,
                           infinilm::runtime::Tensor &gate,
                           const infinilm::runtime::Tensor &up) {
#if defined(INFINI_OPS_BASE_GELU_TANH_MUL_H_)
    const auto dev_type = runtime.device().type();
    if (infinilm::execution::has_cpu_or_cuda_fusion<infini::ops::GeluTanhMul>(dev_type)) {
        infinilm::execution::submit<infini::ops::GeluTanhMul>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::GeluTanhMul::DefaultConfig(dev_type),
            gate, up, gate);
        INFINILM_TRACE_OP(GeluTanhMul, gate);
        return;
    }
#endif
    gpu_gelu_tanh_inplace(runtime, gate);
    gpu_mul_inplace(runtime, gate, up);
}

// Computes:
//   norm1 = rms_norm(input, weight1, eps1)
//   residual = scale * (residual + norm1)
//   out = rms_norm(residual, weight2, eps2)
// `out` may alias `input`.
void rmsnorm_add_rmsnorm(infinilm::runtime::Runtime &runtime,
                         const infinilm::runtime::Tensor &input,
                         infinilm::runtime::Tensor &residual,
                         const infinilm::runtime::Tensor &weight1,
                         double eps1,
                         const infinilm::runtime::Tensor &weight2,
                         double eps2,
                         double scale,
                         const infinilm::runtime::Tensor &out) {
    const auto dev_type = runtime.device().type();
#if defined(INFINI_OPS_BASE_FUSED_RMS_NORM_ADD_RMS_NORM_H_)
    if (infinilm::execution::has_cpu_or_cuda_fusion<infini::ops::FusedRmsNormAddRmsNorm>(dev_type)) {
        infinilm::execution::submit<infini::ops::FusedRmsNormAddRmsNorm>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::FusedRmsNormAddRmsNorm::DefaultConfig(dev_type),
            input, residual, weight1, weight2,
            static_cast<float>(eps1), static_cast<float>(eps2),
            static_cast<float>(scale), out);
        INFINILM_TRACE_OP(FusedRmsNormAddRmsNorm, out);
        return;
    }
#endif
    auto norm1 = infinilm::runtime::Tensor::empty(runtime, input->shape(), input->dtype());
    infinilm::execution::submit<infini::ops::RmsNorm>(
        runtime, infini::ops::RmsNorm::DefaultConfig(dev_type),
        input, weight1, static_cast<float>(eps1), norm1);
    INFINILM_TRACE_OP(RMSNorm, norm1);
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(dev_type),
        norm1, residual, residual);
    INFINILM_TRACE_OP(Add, residual);
    if (scale != 1.0) {
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infini::ops::Mul::DefaultConfig(dev_type),
            residual, scale, residual);
        INFINILM_TRACE_OP(Mul, residual);
    }
    infinilm::execution::submit<infini::ops::RmsNorm>(
        runtime, infini::ops::RmsNorm::DefaultConfig(dev_type),
        residual, weight2, static_cast<float>(eps2), out);
    INFINILM_TRACE_OP(RMSNorm, out);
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

infinilm::runtime::Tensor Gemma4MLP::forward(infinilm::runtime::Runtime &runtime,
                                             const infinilm::runtime::Tensor &hidden_states,
                                             bool defer_reduction) const {
    auto x = hidden_states;
    const bool decode_single = (x->ndim() == 3 && x->size(0) == 1 && x->size(1) == 1);
#if defined(INFINI_OPS_BASE_GEMV_GATE_UP_GELU_TANH_MUL_H_)
    if (decode_single) {
        const auto dev_type = runtime.device().type();
        const bool gemv_fused_device = infinilm::execution::has_cpu_or_cuda_fusion<infini::ops::GemvGateUpGeluTanhMul>(dev_type);
        if (gemv_fused_device && !gate_up_proj_->bias()) {
            auto weight = gate_up_proj_->weight();
            if (weight && weight->ndim() == 2 && weight->stride(1) == 1
                && weight->size(0) > 0 && weight->size(0) % 2 == 0
                && weight->size(1) == x->numel() && x->numel() <= kGemvMaxInputElements
                && weight->dtype() == x->dtype()
                && x->is_contiguous()) {
                const size_t inter = weight->size(0) / 2;
                auto w_gate = weight->narrow({{0, 0, inter}});
                auto w_up = weight->narrow({{0, inter, inter}});
                auto activation_shape = x->shape();
                activation_shape.back() = inter;
                auto activation = activation_buf_.view(runtime, activation_shape, x->dtype());
                auto x_flat = x->view({x->numel()});
                auto out_flat = activation->view({inter});
                infinilm::execution::submit<infini::ops::GemvGateUpGeluTanhMul>(
                    runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
                    infini::ops::GemvGateUpGeluTanhMul::DefaultConfig(dev_type),
                    x_flat, w_gate, w_up, out_flat);
                INFINILM_TRACE_OP(GemvGateUpGeluTanhMul, activation);
                return linear_forward_reuse(*down_proj_, runtime, activation, down_proj_buf_, true);
            }
        }
    }
#endif
    infinilm::runtime::Tensor gate_up;
    if (decode_single) {
        gate_up = linear_forward_reuse(*gate_up_proj_, runtime, x, gate_up_buf_, true);
    } else {
        gate_up = gate_up_proj_->forward(runtime, x);
    }

    auto activation_shape = gate_up->shape();
    if (activation_shape.empty() || activation_shape.back() % 2 != 0) {
        throw std::runtime_error("GeluTanhAndMul input last dim must be even.");
    }
    activation_shape.back() /= 2;
    infinilm::runtime::Tensor activation;
#if defined(INFINI_OPS_BASE_GELU_TANH_AND_MUL_H_)
    const auto dev_type = runtime.device().type();
    if (infinilm::execution::has_cpu_or_cuda_fusion<infini::ops::GeluTanhAndMul>(dev_type)) {
        activation = decode_single ? activation_buf_.view(runtime, activation_shape, gate_up->dtype())
                                   : infinilm::runtime::Tensor::empty(runtime, activation_shape, gate_up->dtype());
        infinilm::execution::submit<infini::ops::GeluTanhAndMul>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::GeluTanhAndMul::DefaultConfig(dev_type),
            gate_up, activation);
        INFINILM_TRACE_OP(GeluTanhAndMul, activation);
    } else
#endif
    {
        const size_t last = gate_up->ndim() - 1;
        const size_t half = activation_shape.back();
        auto gate = gate_up->narrow({{last, 0, half}})->contiguous(runtime);
        auto up = gate_up->narrow({{last, half, half}})->contiguous(runtime);
        gpu_gelu_tanh_inplace(runtime, gate);
        gpu_mul_inplace(runtime, gate, up);
        activation = gate;
    }

    if (defer_reduction) {
        // Only the MoE decode caller can defer this sum. BaseLinear returns
        // the local projection without RowParallelLinear's collective.
        return down_proj_->BaseLinear::forward(runtime, activation);
    }
    if (decode_single) {
        return linear_forward_reuse(*down_proj_, runtime, activation, down_proj_buf_, true);
    }
    return down_proj_->forward(runtime, activation);
}

Gemma4DecoderLayer::Gemma4DecoderLayer(infinilm::runtime::Runtime &runtime,
                                       const Gemma4TextConfigData &cfg,
                                       size_t layer_idx,
                                       const infinilm::engine::distributed::RankInfo &rank_info,
                                       infinilm::backends::AttentionBackend attention_backend,
                                       const infinilm::runtime::Tensor &expert_map)
    : layer_idx_(layer_idx),
      hidden_size_(cfg.hidden_size),
      ple_dim_(cfg.hidden_size_per_layer_input),
      enable_moe_block_(cfg.enable_moe_block),
      rms_norm_eps_(cfg.rms_norm_eps) {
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
        experts_ = this->bind_child("experts", std::make_shared<Gemma4TextExperts>(runtime, cfg, rank_info, expert_map));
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
    auto h = hidden_states;
    infinilm::runtime::Tensor residual;
    Gemma4PrefillMasks masks;
    forward_with_residual(position_ids, h, residual, per_layer_input, rope_cache, forward_context, masks, vision_spans);
    if (residual) {
        auto &runtime = forward_context.require_runtime();
        if (ple_dim_ > 0) {
            h = post_per_layer_input_norm_->forward(runtime, h);
        }
        gpu_add_inplace(runtime, residual, h);
        if (ple_dim_ > 0 && std::abs(layer_scalar_val_ - 1.0) > 1e-7) {
            gpu_mul_scalar_inplace(runtime, residual, layer_scalar_val_);
        }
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
    Gemma4PrefillMasks &masks,
    const std::vector<std::pair<size_t, size_t>> &vision_spans,
    double residual_scale,
    const infinilm::layers::RMSNorm *deferred_input_norm,
    bool defer_dense_scale) const {
    auto &runtime = forward_context.require_runtime();
    const bool decode_single = hidden_states->ndim() == 3
                            && hidden_states->size(0) == 1
                            && hidden_states->size(1) == 1;

    // 1. Attention block: previous layer's residual add (+ deferred
    // layer_scalar) is fused into this layer's input_layernorm. When the
    // previous layer deferred its PLE post norm, fuse that norm into the same
    // kernel: norm(hidden) -> residual add(+scale) -> input_layernorm.
    if (residual && deferred_input_norm != nullptr) {
        rmsnorm_add_rmsnorm(runtime, hidden_states, residual,
                            deferred_input_norm->weight(), rms_norm_eps_,
                            input_layernorm_->weight(), rms_norm_eps_,
                            residual_scale, hidden_states);
    } else {
        input_layernorm_->forward_inplace(runtime, hidden_states, residual, residual_scale);
    }
    auto attn_out = self_attn_->forward(position_ids, hidden_states, rope_cache, forward_context, masks, vision_spans);
    infinilm::runtime::Tensor h;
    if (residual) {
        if (decode_single) {
            h = post_attn_norm_buf_.view(runtime, attn_out->shape(), attn_out->dtype());
        } else {
            h = infinilm::runtime::Tensor::empty(runtime, attn_out->shape(), attn_out->dtype());
        }
        // Fused post_attention_layernorm -> residual add -> pre_feedforward_layernorm.
        rmsnorm_add_rmsnorm(runtime, attn_out, residual,
                            post_attention_layernorm_->weight(), rms_norm_eps_,
                            pre_feedforward_layernorm_->weight(), rms_norm_eps_,
                            1.0, h);
    } else {
        h = post_attention_layernorm_->forward(runtime, attn_out);
        pre_feedforward_layernorm_->forward_inplace(runtime, h, residual);
    }

    // 2. Feed-forward block (pre_feedforward_layernorm is fused above).
    const bool paired = enable_moe_block_ && experts_->can_pair_decode(runtime, h);
    h = mlp_->forward(runtime, h, paired);
    if (enable_moe_block_) {
        const size_t ntokens = residual->numel() / hidden_size_;
        auto flat_residual = residual->contiguous(runtime)->view({ntokens, hidden_size_});
        infinilm::runtime::Tensor h2_in;
        auto routing = router_->forward(runtime, flat_residual, pre_feedforward_layernorm_2_->weight(), h2_in);
        if (!h2_in) {
            h2_in = pre_feedforward_layernorm_2_->forward(runtime, flat_residual);
        }
        auto h2 = experts_->forward(runtime, h2_in, routing, paired ? &h : nullptr)->view(residual->shape());
        // Both normalizations must see global sums, even when the two
        // independent projections shared one collective.
        auto h1 = post_feedforward_layernorm_1_->forward(runtime, h);
        h2 = post_feedforward_layernorm_2_->forward(runtime, h2);
        gpu_add_inplace(runtime, h1, h2);
        h = h1;
        h = post_feedforward_layernorm_->forward(runtime, h);
        gpu_add_inplace(runtime, residual, h);
        if (ple_dim_ > 0) {
            auto gate = per_layer_input_gate_->forward(runtime, residual);
            gelu_tanh_mul_inplace(runtime, gate, per_layer_input);
            auto proj = per_layer_projection_->forward(runtime, gate);
            proj = post_per_layer_input_norm_->forward(runtime, proj);
            gpu_add_inplace(runtime, residual, proj);
        }
        if (std::abs(layer_scalar_val_ - 1.0) > 1e-7) {
            gpu_mul_scalar_inplace(runtime, residual, layer_scalar_val_);
        }
        hidden_states = residual;
        residual.reset();
        return;
    }

    const bool has_unit_scalar = std::abs(layer_scalar_val_ - 1.0) <= 1e-7;
    if (ple_dim_ > 0) {
        // Fuse post_feedforward_layernorm + residual add into a single kernel.
        post_feedforward_layernorm_->forward_norm_add(runtime, h, residual);

        // 3. Per-layer embedding (PLE) residual gating. The post PLE norm and
        // the final residual add / layer_scalar multiply are deferred into the
        // next layer's FusedRmsNormAddRmsNorm chain (or the final model norm).
        if (decode_single) {
#if defined(INFINI_OPS_BASE_GEMV_GELU_TANH_MUL_H_)
            const auto dev_type = runtime.device().type();
            const bool gemv_fused_device = infinilm::execution::has_cpu_or_cuda_fusion<infini::ops::GemvGeluTanhMul>(dev_type);
            auto gate_weight = per_layer_input_gate_->weight();
            const bool can_fuse_gate = gemv_fused_device && gate_weight && gate_weight->ndim() == 2
                                    && gate_weight->stride(1) == 1
                                    && gate_weight->size(0) == ple_dim_
                                    && gate_weight->size(1) == hidden_size_ && hidden_size_ <= kGemvMaxInputElements
                                    && gate_weight->dtype() == residual->dtype()
                                    && !per_layer_input_gate_->bias()
                                    && residual->is_contiguous()
                                    && per_layer_input && per_layer_input->is_contiguous()
                                    && per_layer_input->numel() == ple_dim_
                                    && per_layer_input->dtype() == residual->dtype()
                                    && residual->numel() == hidden_size_;
            if (can_fuse_gate) {
                auto gate = ple_gate_buf_.view(runtime, per_layer_input->shape(), residual->dtype());
                auto x_flat = residual->view({hidden_size_});
                auto up_flat = per_layer_input->view({ple_dim_});
                auto gate_flat = gate->view({ple_dim_});
                infinilm::execution::submit<infini::ops::GemvGeluTanhMul>(
                    runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
                    infini::ops::GemvGeluTanhMul::DefaultConfig(dev_type),
                    x_flat, gate_weight, up_flat, gate_flat);
                INFINILM_TRACE_OP(GemvGeluTanhMul, gate);
                hidden_states = linear_forward_reuse(*per_layer_projection_, runtime, gate, ple_proj_buf_, true);
                return;
            }
#endif
            auto gate = linear_forward_reuse(*per_layer_input_gate_, runtime, residual, ple_gate_buf_, true);
            gelu_tanh_mul_inplace(runtime, gate, per_layer_input);
            hidden_states = linear_forward_reuse(*per_layer_projection_, runtime, gate, ple_proj_buf_, true);
        } else {
            auto gate = per_layer_input_gate_->forward(runtime, residual);
            gelu_tanh_mul_inplace(runtime, gate, per_layer_input);
            hidden_states = per_layer_projection_->forward(runtime, gate);
        }
        return;
    }

    // Only defer a non-unit scale if the caller carries it to the next
    // normalization. Pipeline boundaries send just the two tensors.
    if (has_unit_scalar || defer_dense_scale) {
        if (decode_single) {
            auto buf = post_attn_norm_buf_.view(runtime, h->shape(), h->dtype());
            h = post_feedforward_layernorm_->forward_into(runtime, h, buf);
        } else {
            h = post_feedforward_layernorm_->forward(runtime, h);
        }
        hidden_states = h;
        return;
    }

    auto h_norm = post_feedforward_layernorm_->forward(runtime, h);
    gpu_add_inplace(runtime, residual, h_norm);
    gpu_mul_scalar_inplace(runtime, residual, layer_scalar_val_);
    hidden_states = residual;
    residual.reset();
}

Gemma4TextModel::Gemma4TextModel(infinilm::runtime::Runtime &runtime,
                                 const Gemma4TextConfigData &cfg,
                                 const infinilm::engine::distributed::RankInfo &rank_info,
                                 infinilm::backends::AttentionBackend attention_backend,
                                 const infinilm::layers::moe::EPConfig &ep)
    : cfg_(cfg) {
    if (rank_info.pp_size <= 0 || rank_info.pp_stage < 0
        || rank_info.pp_stage >= rank_info.pp_size
        || rank_info.tp_size <= 0
        || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)
        || (rank_info.pp_size > 1 && !rank_info.world_comm)) {
        throw std::invalid_argument("Gemma4TextModel invalid distributed rank configuration");
    }
    pp_size_ = static_cast<size_t>(rank_info.pp_size);
    pp_stage_ = static_cast<size_t>(rank_info.pp_stage);
    tp_size_ = static_cast<size_t>(rank_info.tp_size);
    tp_rank_ = static_cast<size_t>(rank_info.tp_rank);
    world_comm_ = rank_info.world_comm;
    device_ = runtime.device();
    if (pp_size_ > 1 && (tp_size_ != 1 || cfg_.hidden_size_per_layer_input > 0 || cfg_.num_kv_shared_layers > 0 || cfg_.enable_moe_block)) {
        throw std::invalid_argument(
            "Gemma4 pipeline parallel requires tp_size == 1, no PLE, no KV sharing and no MoE block");
    }
    infinilm::runtime::Tensor expert_map;
    if (ep.backend != infinilm::layers::moe::EPBackend::Disabled) {
        using Type = infinilm::runtime::Device::Type;
        if (!cfg_.enable_moe_block || pp_size_ != 1 || cfg_.dtype != infinilm::runtime::DataType::kBFloat16
            || (device_.type() != Type::kMars && device_.type() != Type::kMetax)) {
            throw std::invalid_argument("Gemma4 EP requires a BF16 Mars or MetaX MoE model without pipeline parallelism.");
        }
        if (!has_expert_map<infini::ops::RoutedExperts>()) {
            throw std::runtime_error("Gemma4 EP requires an InfiniOps build with the `expert_map` input.");
        }
        require_provider<infini::ops::RoutedExperts>(runtime, "RoutedExperts");
        const auto rows = gemma4_expert_map(ep, cfg_.num_experts, cfg_.top_k_experts, tp_size_, tp_rank_);
        expert_map = infinilm::runtime::Tensor::empty_parameter(
            runtime, {rows.size()}, infinilm::runtime::DataType::kInt32);
        runtime.memcpyH2D(expert_map->data(), rows.data(), rows.size() * sizeof(int32_t), false);
    } else if (cfg_.enable_moe_block && tp_size_ != 1) {
        using Type = infinilm::runtime::Device::Type;
        if (cfg_.dtype != infinilm::runtime::DataType::kBFloat16
            || (device_.type() != Type::kMars && device_.type() != Type::kMetax)
            || cfg_.moe_intermediate_size == 0 || cfg_.moe_intermediate_size % tp_size_ != 0) {
            throw std::invalid_argument("Gemma4 expert tensor parallelism requires BF16 Mars or MetaX and evenly split expert widths.");
        }
        require_provider<infini::ops::RoutedExperts>(runtime, "RoutedExperts");
    }
    const auto layer_range = gemma4_pipeline_layer_range(
        cfg_.num_hidden_layers, pp_size_, pp_stage_);
    local_layer_begin_ = layer_range.first;
    local_layer_end_ = layer_range.second;

    embed_scale_ = round_to_dtype(std::sqrt(static_cast<double>(cfg_.hidden_size)), cfg_.dtype);
    if (cfg_.hidden_size_per_layer_input > 0) {
        ple_embed_scale_ = round_to_dtype(
            std::sqrt(static_cast<double>(cfg_.hidden_size_per_layer_input)), cfg_.dtype);
        ple_model_proj_scale_ = 1.0 / std::sqrt(static_cast<double>(cfg_.hidden_size));
        ple_input_scale_ = 1.0 / std::sqrt(2.0);
    }

    if (is_first_pp_stage() || (is_last_pp_stage() && cfg_.tie_word_embeddings)) {
        embed_tokens_ = this->bind_child(
            "embed_tokens",
            std::make_shared<infinilm::layers::Embedding>(
                runtime, cfg_.vocab_size, cfg_.hidden_size, cfg_.pad_token_id, cfg_.dtype));
    }

    layers_.reserve(local_layer_end_ - local_layer_begin_);
    for (size_t i = local_layer_begin_; i < local_layer_end_; ++i) {
        layers_.push_back(this->bind_child(
            "layers." + std::to_string(i),
            std::make_shared<Gemma4DecoderLayer>(runtime, cfg_, i, rank_info, attention_backend, expert_map)));
    }

    if (is_last_pp_stage()) {
        norm_ = this->bind_child(
            "norm",
            std::make_shared<infinilm::layers::RMSNorm>(
                runtime, cfg_.hidden_size, cfg_.rms_norm_eps, cfg_.dtype));
    }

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

    bool needs_sliding_rope = false;
    bool needs_full_rope = false;
    for (size_t i = local_layer_begin_; i < local_layer_end_; ++i) {
        if (cfg_.is_sliding(i)) {
            needs_sliding_rope = true;
        } else {
            needs_full_rope = true;
        }
    }
    if (needs_sliding_rope) {
        rope_sliding_ = std::make_shared<Gemma4RotaryCache>(
            runtime, cfg_.head_dim, cfg_.max_position_embeddings,
            cfg_.sliding_rope.theta, cfg_.sliding_rope.rope_type,
            cfg_.sliding_rope.partial_rotary_factor, cfg_.sliding_rope.factor, cfg_.dtype);
    }
    if (needs_full_rope) {
        rope_full_ = std::make_shared<Gemma4RotaryCache>(
            runtime, cfg_.global_head_dim, cfg_.max_position_embeddings,
            cfg_.full_rope.theta, cfg_.full_rope.rope_type,
            cfg_.full_rope.partial_rotary_factor, cfg_.full_rope.factor, cfg_.dtype);
    }

    if (pp_size_ > 1 && !is_first_pp_stage() && local_layer_begin_ > 0) {
        has_prev_boundary_scalar_ = true;
        prev_boundary_scalar_ = infinilm::weights::Weight(runtime, {1}, cfg_.dtype);
        this->bind_weight("layers." + std::to_string(local_layer_begin_ - 1) + ".layer_scalar",
                          prev_boundary_scalar_);
    }
}

void Gemma4TextModel::process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool) {
    if (!has_prev_boundary_scalar_) {
        return;
    }
    const auto t = prev_boundary_scalar_.tensor();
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
        prev_boundary_scalar_val_ = static_cast<double>(val);
    } else if (dt == infinilm::runtime::DataType::kBFloat16) {
        uint16_t bits = 0;
        if (t->device().type() == infinilm::runtime::Device::Type::kCpu) {
            std::memcpy(&bits, t->data(), sizeof(bits));
        } else {
            runtime.memcpyD2H(&bits, t->data(), sizeof(bits));
        }
        prev_boundary_scalar_val_ = static_cast<double>(bf16_to_f32(bits));
    } else if (dt == infinilm::runtime::DataType::kFloat16) {
        uint16_t bits = 0;
        if (t->device().type() == infinilm::runtime::Device::Type::kCpu) {
            std::memcpy(&bits, t->data(), sizeof(bits));
        } else {
            runtime.memcpyD2H(&bits, t->data(), sizeof(bits));
        }
        prev_boundary_scalar_val_ = static_cast<double>(f16_to_f32(bits));
    }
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
    const bool decode_single = (batch_size == 1 && seq_len == 1);
    const size_t ple_total_dim = cfg_.num_hidden_layers * cfg_.hidden_size_per_layer_input;

    infinilm::runtime::Tensor ple_tok;
    if (decode_single) {
        auto shape = id_shape;
        shape.push_back(ple_total_dim);
        auto buf = ple_tok_buf_.view(runtime, shape, cfg_.dtype);
        ple_tok = embed_tokens_per_layer_->forward_into(runtime, input_ids, buf);
    } else {
        ple_tok = embed_tokens_per_layer_->forward(runtime, input_ids);
    }
    gpu_mul_scalar_inplace(runtime, ple_tok, ple_embed_scale_);
    ple_tok = ple_tok->view({batch_size, seq_len, cfg_.num_hidden_layers, cfg_.hidden_size_per_layer_input});

    auto ple_src = ple_proj_source;
    infinilm::runtime::Tensor ple_proj;
    if (decode_single) {
        ple_proj = linear_forward_reuse(*per_layer_model_projection_, runtime, ple_src, ple_proj_buf_, true);
    } else {
        ple_proj = per_layer_model_projection_->forward(runtime, ple_src);
    }
    gpu_mul_scalar_inplace(runtime, ple_proj, ple_model_proj_scale_);
    ple_proj = ple_proj->view({batch_size * seq_len, cfg_.num_hidden_layers, cfg_.hidden_size_per_layer_input});
    if (decode_single) {
        auto buf = ple_norm_buf_.view(runtime, ple_proj->shape(), ple_proj->dtype());
        ple_proj = per_layer_projection_norm_->forward_into(runtime, ple_proj, buf);
    } else {
        ple_proj = per_layer_projection_norm_->forward(runtime, ple_proj);
    }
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
    Gemma4PrefillMasks masks;
    double pending_scale = 1.0;
    const bool can_defer_ple_norm = cfg_.hidden_size_per_layer_input > 0 && !cfg_.enable_moe_block;
#if defined(INFINI_OPS_BASE_FUSED_ADD_RMS_NORM_SCALE_H_)
    const bool defer_dense_scale = cfg_.hidden_size_per_layer_input == 0
                                && !cfg_.enable_moe_block && pp_size_ == 1
                                && infinilm::execution::has_cpu_or_cuda_fusion<infini::ops::FusedAddRmsNormScale>(runtime.device().type());
#else
    constexpr bool defer_dense_scale = false;
#endif
    for (size_t i = 0; i < cfg_.num_hidden_layers; ++i) {
        infinilm::runtime::Tensor ple_i;
        if (cfg_.hidden_size_per_layer_input > 0) {
            ple_i = single_token_ple
                      ? ple_layers->narrow({{0, i, 1}})
                      : per_layer_inputs->narrow({{2, i, 1}})->squeeze(2)->contiguous(runtime);
        }
        const auto &rope = cfg_.is_sliding(i) ? *rope_sliding_ : *rope_full_;
        const infinilm::layers::RMSNorm *deferred_input_norm = nullptr;
        if (can_defer_ple_norm && i > 0) {
            deferred_input_norm = layers_[i - 1]->post_per_layer_input_norm().get();
        }
        layers_[i]->forward_with_residual(pos_2d, hidden_states, residual, ple_i, rope,
                                          forward_context, masks, vision_spans, pending_scale,
                                          deferred_input_norm, defer_dense_scale);
        pending_scale = (can_defer_ple_norm || defer_dense_scale) ? layers_[i]->layer_scalar() : 1.0;
    }
    if (can_defer_ple_norm && !layers_.empty()) {
        auto last_norm = layers_.back()->post_per_layer_input_norm();
        rmsnorm_add_rmsnorm(runtime, hidden_states, residual,
                            last_norm->weight(), cfg_.rms_norm_eps,
                            norm_->weight(), cfg_.rms_norm_eps,
                            pending_scale, hidden_states);
    } else {
        norm_->forward_inplace(runtime, hidden_states, residual, pending_scale);
    }
    return hidden_states;
}

void Gemma4TextModel::send_pipeline_state(infinilm::runtime::Runtime &runtime,
                                          const infinilm::runtime::Tensor &hidden_states,
                                          const infinilm::runtime::Tensor &residual) const {
    const auto shape = hidden_states->shape();
    if (shape.size() != 3 || shape[2] != cfg_.hidden_size) {
        throw std::runtime_error("Gemma4TextModel: invalid pipeline hidden shape");
    }
    const size_t tokens = shape[0] * shape[1];
    auto pack = infinilm::runtime::Tensor::empty(
        runtime, {2 * tokens, cfg_.hidden_size}, cfg_.dtype);
    auto hidden = hidden_states->is_contiguous()
                    ? hidden_states
                    : hidden_states->contiguous(runtime);
    pack->narrow({{0, 0, tokens}})->copy_from(runtime, hidden->view({tokens, cfg_.hidden_size}));
    auto res_dst = pack->narrow({{0, tokens, tokens}});
    if (residual) {
        auto res = residual->is_contiguous() ? residual : residual->contiguous(runtime);
        res_dst->copy_from(runtime, res->view({tokens, cfg_.hidden_size}));
    } else {
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infini::ops::Fill::DefaultConfig(device_.type()),
            res_dst, 0.0, res_dst);
    }
    const int peer = static_cast<int>((pp_stage_ + 1) * tp_size_ + tp_rank_);
    infinilm::engine::distributed::send(runtime, pack, peer, world_comm_);
}

std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor>
Gemma4TextModel::recv_pipeline_state(infinilm::runtime::Runtime &runtime,
                                     const infinilm::runtime::Shape &token_shape) const {
    if (token_shape.size() < 2) {
        throw std::runtime_error("Gemma4TextModel: invalid pipeline token shape");
    }
    const size_t tokens = token_shape[0] * token_shape[1];
    auto pack = infinilm::runtime::Tensor::empty(
        runtime, {2 * tokens, cfg_.hidden_size}, cfg_.dtype);
    const int peer = static_cast<int>((pp_stage_ - 1) * tp_size_ + tp_rank_);
    infinilm::engine::distributed::recv_(runtime, pack, peer, world_comm_);
    auto hidden = pack->narrow({{0, 0, tokens}})
                      ->view({token_shape[0], token_shape[1], cfg_.hidden_size});
    auto residual = pack->narrow({{0, tokens, tokens}})
                        ->view({token_shape[0], token_shape[1], cfg_.hidden_size});
    return {hidden, residual};
}

infinilm::runtime::Tensor Gemma4TextModel::forward_pipeline(
    const infinilm::runtime::Tensor &position_ids,
    infinilm::runtime::Tensor hidden_states,
    infinilm::runtime::Tensor residual,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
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

    Gemma4PrefillMasks masks;
    for (size_t local = 0; local < layers_.size(); ++local) {
        const size_t global = local_layer_begin_ + local;
        const auto &rope = cfg_.is_sliding(global) ? *rope_sliding_ : *rope_full_;
        layers_[local]->forward_with_residual(
            pos_2d, hidden_states, residual, infinilm::runtime::Tensor{},
            rope, forward_context, masks, {}, 1.0, nullptr);
    }
    if (!is_last_pp_stage()) {
        send_pipeline_state(runtime, hidden_states, residual);
        return hidden_states;
    }
    norm_->forward_inplace(runtime, hidden_states, residual, 1.0);
    return hidden_states;
}

infinilm::runtime::Tensor Gemma4TextModel::forward(
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    const auto input_ids = input.input_ids.value();
    const auto positions = input.position_ids.value();

    if (pp_size_ > 1) {
        const auto id_shape = input_ids->shape();
        if (id_shape.size() != 2) {
            throw std::runtime_error("Gemma4TextModel pipeline requires 2D input_ids");
        }
        if (is_first_pp_stage()) {
            const bool decode_single = id_shape[0] == 1 && id_shape[1] == 1;
            infinilm::runtime::Tensor inputs_embeds;
            if (decode_single) {
                auto shape = id_shape;
                shape.push_back(cfg_.hidden_size);
                auto buf = embeds_buf_.view(runtime, shape, cfg_.dtype);
                inputs_embeds = embed_tokens_->forward_into(runtime, input_ids, buf);
            } else {
                inputs_embeds = embed_tokens_->forward(runtime, input_ids);
            }
            gpu_mul_scalar_inplace(runtime, inputs_embeds, embed_scale_);
            return forward_pipeline(positions, inputs_embeds, infinilm::runtime::Tensor{}, forward_context);
        }
        auto state = recv_pipeline_state(
            runtime, infinilm::runtime::Shape{id_shape[0], id_shape[1]});
        infinilm::runtime::Tensor residual = state.second;
        if (has_prev_boundary_scalar_ && std::abs(prev_boundary_scalar_val_ - 1.0) > 1e-7) {
            residual = infinilm::runtime::Tensor{};
        }
        return forward_pipeline(positions, state.first, residual, forward_context);
    }

    const bool decode_single = input_ids->ndim() == 2
                            && input_ids->size(0) == 1
                            && input_ids->size(1) == 1;
    infinilm::runtime::Tensor inputs_embeds;
    if (decode_single) {
        auto shape = input_ids->shape();
        shape.push_back(cfg_.hidden_size);
        auto buf = embeds_buf_.view(runtime, shape, cfg_.dtype);
        inputs_embeds = embed_tokens_->forward_into(runtime, input_ids, buf);
    } else {
        inputs_embeds = embed_tokens_->forward(runtime, input_ids);
    }
    gpu_mul_scalar_inplace(runtime, inputs_embeds, embed_scale_);
    auto per_layer_inputs = compute_per_layer_inputs(runtime, input_ids, inputs_embeds);
    return forward_from_embeds(positions, inputs_embeds, per_layer_inputs, forward_context);
}

} // namespace infinilm::models::gemma4
