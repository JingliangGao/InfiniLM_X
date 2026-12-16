#include "gemma4_moe.hpp"

#include "../../utils.hpp"
#include "gemma4_ops.hpp"
#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinilm::models::gemma4 {
namespace {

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

infinilm::runtime::Tensor gpu_mul_scalar(infinilm::runtime::Runtime &runtime,
                                         const infinilm::runtime::Tensor &a,
                                         double alpha) {
    auto out = infinilm::runtime::Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        a, alpha, out);
    return out;
}

void gpu_mul_inplace(infinilm::runtime::Runtime &runtime,
                     infinilm::runtime::Tensor &a,
                     const infinilm::runtime::Tensor &b) {
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        a, b, a);
}

infinilm::runtime::Tensor gpu_rmsnorm_unscaled(infinilm::runtime::Runtime &runtime,
                                               const infinilm::runtime::Tensor &x,
                                               const infinilm::runtime::Tensor &ones,
                                               double eps) {
    auto out = infinilm::runtime::Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::RmsNorm>(
        runtime, infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
        x, ones, static_cast<float>(eps), out);
    INFINILM_TRACE_OP(RMSNorm, out);
    return out;
}

} // namespace

Gemma4TextRouter::Gemma4TextRouter(infinilm::runtime::Runtime &runtime,
                                   const Gemma4TextConfigData &cfg)
    : hidden_size_(cfg.hidden_size),
      num_experts_(cfg.num_experts),
      top_k_experts_(cfg.top_k_experts),
      rms_norm_eps_(cfg.rms_norm_eps),
      scalar_root_size_(1.0 / std::sqrt(static_cast<double>(cfg.hidden_size))),
      dtype_(cfg.dtype) {
    const auto backend = runtime.device().type();
    if ((backend != infinilm::runtime::Device::Type::kMetax && backend != infinilm::runtime::Device::Type::kMars) || dtype_ != infinilm::runtime::DataType::kBFloat16) {
        throw std::runtime_error("Gemma 4 MoE requires BF16 on MetaX or Mars.");
    }
    require_provider<infini::ops::RoutedExperts>(runtime, "RoutedExperts");
    require_provider<infini::ops::Cast>(runtime, "Cast");
    proj_ = this->bind_child(
        "proj",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, hidden_size_, num_experts_, false, dtype_));
    scale_ = infinilm::weights::Weight(runtime, {hidden_size_}, dtype_);
    per_expert_scale_ = infinilm::weights::Weight(runtime, {num_experts_}, dtype_);
    this->bind_weight("scale", scale_);
    this->bind_weight("per_expert_scale", per_expert_scale_);

    norm_ones_ = gpu_fill_shape(runtime, {hidden_size_}, 1.0, dtype_);
}

void Gemma4TextRouter::process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool) {
    if (scale_.tensor()) {
        scaled_scale_ = gpu_mul_scalar(runtime, scale_.tensor(), scalar_root_size_);
    }
    if (per_expert_scale_.tensor()) {
        const auto weights = per_expert_scale_.tensor();
        auto fp32 = infinilm::runtime::Tensor::empty_parameter(runtime, weights->shape(), infinilm::runtime::DataType::kFloat32);
        infinilm::execution::submit<infini::ops::Cast>(
            runtime, infini::ops::Cast::DefaultConfig(runtime.device().type()), weights, fp32);
        per_expert_scale_f32_ = fp32->view({num_experts_, 1});
    }
}

Gemma4RouterOutput Gemma4TextRouter::forward(infinilm::runtime::Runtime &runtime,
                                             const infinilm::runtime::Tensor &hidden_states_2d) const {
    ASSERT(hidden_states_2d->ndim() == 2);
    const size_t ntokens = hidden_states_2d->size(0);
    if (ntokens == 0) {
        return {};
    }

    auto h = gpu_rmsnorm_unscaled(runtime, hidden_states_2d, norm_ones_, rms_norm_eps_);
    if (scaled_scale_) {
        gpu_mul_inplace(runtime, h, scaled_scale_->view({1, hidden_size_}));
    } else {
        if (scale_.tensor()) {
            gpu_mul_inplace(runtime, h, scale_.tensor()->view({1, hidden_size_}));
        }
        h = gpu_mul_scalar(runtime, h, scalar_root_size_);
    }
    auto logits = proj_->forward(runtime, h);

    auto scores = infinilm::runtime::Tensor::empty(runtime, {ntokens, top_k_experts_}, infinilm::runtime::DataType::kFloat32);
    auto indices = infinilm::runtime::Tensor::empty(runtime, {ntokens, top_k_experts_}, infinilm::runtime::DataType::kInt32);
    auto scratch = infinilm::runtime::Tensor::empty(runtime, {ntokens, top_k_experts_}, infinilm::runtime::DataType::kInt32);

    infini::ops::TopkSoftmaxConfig topk_config{0.0f, 0.0f};
    topk_config.set_implementation_index(
        infini::ops::TopkSoftmax::DefaultConfig(runtime.device().type()).implementation_index());
    infinilm::execution::submit<infini::ops::TopkSoftmax>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay, topk_config,
        logits, std::optional<infinilm::runtime::Tensor>{},
        std::optional<infinilm::runtime::Tensor>{}, /*renormalize=*/true,
        scores, indices, scratch);
    INFINILM_TRACE_OP(MoeTopkSoftmax, scores);

    const size_t nk = ntokens * top_k_experts_;
    if (per_expert_scale_f32_) {
        auto gathered_scale = infinilm::runtime::Tensor::empty(
            runtime, {nk, 1}, infinilm::runtime::DataType::kFloat32);
        infinilm::execution::submit<infini::ops::Embedding>(
            runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
            indices->view({nk}), per_expert_scale_f32_, gathered_scale);
        INFINILM_TRACE_OP(Embedding, gathered_scale);
        gpu_mul_inplace(runtime, scores, gathered_scale->view({ntokens, top_k_experts_}));
    }
    return {scores, indices};
}

Gemma4TextExperts::Gemma4TextExperts(infinilm::runtime::Runtime &runtime,
                                     const Gemma4TextConfigData &cfg)
    : num_experts_(cfg.num_experts),
      hidden_size_(cfg.hidden_size),
      moe_intermediate_size_(cfg.moe_intermediate_size),
      dtype_(cfg.dtype) {
    gate_up_proj_ = infinilm::weights::Weight(
        runtime, {num_experts_, 2 * moe_intermediate_size_, hidden_size_}, dtype_);
    down_proj_ = infinilm::weights::Weight(
        runtime, {num_experts_, hidden_size_, moe_intermediate_size_}, dtype_);
    this->bind_weight("gate_up_proj", gate_up_proj_);
    this->bind_weight("down_proj", down_proj_);
}

infinilm::runtime::Tensor Gemma4TextExperts::forward(infinilm::runtime::Runtime &runtime,
                                                     const infinilm::runtime::Tensor &hidden_states_2d,
                                                     const Gemma4RouterOutput &routing) const {
    const auto n = hidden_states_2d->size(0);
    if (n == 0) {
        return hidden_states_2d;
    }
    auto output = infinilm::runtime::Tensor::empty(runtime, {n, hidden_size_}, dtype_);
    submit_required<infini::ops::RoutedExperts>(
        runtime, "RoutedExperts",
        hidden_states_2d, gate_up_proj_.tensor(), down_proj_.tensor(), routing.device_scores, routing.device_ids,
        std::string("gelu_tanh"), output);
    INFINILM_TRACE_OP(RoutedExperts, output);
    return output;
}

} // namespace infinilm::models::gemma4
