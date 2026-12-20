#include "rmsnorm.hpp"
#include "../../execution/optional_fusion.hpp"
#include "../../execution/submit.hpp"
#include "../../weights/weights.hpp"
#include "checks.hpp"
#include "runtime/runtime.hpp"
#include <cmath>
#include <exception>
#include <stdexcept>

namespace infinilm::layers {
using infinilm::runtime::DataType;
using infinilm::runtime::Device;
using infinilm::runtime::Runtime;
using infinilm::runtime::Shape;
using infinilm::runtime::Size;
using infinilm::runtime::Tensor;

RMSNorm::RMSNorm(Runtime &runtime, size_t normalized_shape, double eps, const DataType &dtype)
    : normalized_shape_(normalized_shape), eps_(eps), dtype_(dtype) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("RMSNorm construction requires eager Runtime");
    }
    if (!normalized_shape || !std::isfinite(eps) || eps <= 0) {
        throw std::invalid_argument("Invalid explicit RMSNorm construction geometry");
    }
    device_ = runtime.device();
    try {
        weight_ = infinilm::weights::Weight(runtime, {normalized_shape}, dtype_);
        this->bind_weight("weight", weight_);
    } catch (...) {
        const auto failure = std::current_exception();
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        std::rethrow_exception(failure);
    }
}

Tensor RMSNorm::forward(Runtime &runtime, const Tensor &x) const {
    Tensor out;
    return forward_into(runtime, x, out);
}

Tensor RMSNorm::forward_into(Runtime &runtime, const Tensor &x, Tensor &out) const {
    const Tensor weight = weight_.tensor();
    const float epsilon = static_cast<float>(eps_);
    if (!out || out->shape() != x->shape() || out->dtype() != x->dtype() || out->device() != runtime.device()) {
        out = Tensor::empty(runtime, x->shape(), x->dtype());
    }
    infinilm::execution::submit<infini::ops::RmsNorm>(runtime,
                                                      infini::ops::RmsNorm::DefaultConfig(runtime.device().type()), x, weight, epsilon, out);
    INFINILM_TRACE_OP(RMSNorm, out);
    return out;
}

void RMSNorm::forward_inplace(Runtime &runtime, Tensor &x, Tensor &residual, double residual_scale) const {
    if (!residual) {
        residual = x;
        x = forward(runtime, x);
        return;
    }
    const bool fused_device = device_.type() == Device::Type::kCpu
                           || device_.type() == Device::Type::kNvidia
                           || device_.type() == Device::Type::kIluvatar
                           || device_.type() == Device::Type::kMetax
                           || device_.type() == Device::Type::kMars
                           || device_.type() == Device::Type::kMoore
                           || device_.type() == Device::Type::kCambricon
                           || device_.type() == Device::Type::kHygon
                           || device_.type() == Device::Type::kAscend;
#if defined(INFINI_OPS_BASE_FUSED_ADD_RMS_NORM_SCALE_H_)
    const bool scaled_device = infinilm::execution::has_cpu_or_cuda_fusion<infini::ops::FusedAddRmsNormScale>(device_.type());
#else
    constexpr bool scaled_device = false;
#endif
    const float scale = static_cast<float>(residual_scale);
    if (fused_device && (scale == 1.0f || scaled_device)) {
        const Tensor weight = weight_.tensor();
        const float epsilon = static_cast<float>(eps_);
        infinilm::layers::check_add_rms_norm(runtime, x, residual, x, residual, weight);
        const std::optional<Tensor> ops_weight{weight};
        if (scale == 1.0f) {
            infinilm::execution::submit<infini::ops::FusedAddRmsNorm>(runtime,
                                                                      infinilm::execution::implicit_config<infini::ops::FusedAddRmsNorm>(
                                                                          runtime.device().type()),
                                                                      x, residual, ops_weight, epsilon);
            INFINILM_TRACE_OP(AddRMSNorm, x);
        }
#if defined(INFINI_OPS_BASE_FUSED_ADD_RMS_NORM_SCALE_H_)
        else {
            infinilm::execution::submit<infini::ops::FusedAddRmsNormScale>(
                runtime,
                infinilm::execution::implicit_config<infini::ops::FusedAddRmsNormScale>(
                    runtime.device().type()),
                x, residual, ops_weight, epsilon, scale);
            INFINILM_TRACE_OP(AddRMSNorm, x);
        }
#endif
    } else {
        const Tensor weight = weight_.tensor();
        const float epsilon = static_cast<float>(eps_);
        infinilm::execution::submit<infini::ops::Add>(runtime,
                                                      infini::ops::Add::DefaultConfig(runtime.device().type()), x, residual, residual);
        INFINILM_TRACE_OP(Add, residual);
        if (scale != 1.0f) {
            infinilm::execution::submit<infini::ops::Mul>(runtime,
                                                          infini::ops::Mul::DefaultConfig(runtime.device().type()), residual, residual_scale, residual);
            INFINILM_TRACE_OP(Mul, residual);
        }
        infinilm::execution::submit<infini::ops::RmsNorm>(runtime,
                                                          infini::ops::RmsNorm::DefaultConfig(runtime.device().type()), residual, weight, epsilon, x);
        INFINILM_TRACE_OP(RMSNorm, x);
    }
}

void RMSNorm::forward_norm_add(Runtime &runtime, const Tensor &x, Tensor &residual) const {
    runtime.assertOwnerThread();
    if (!x || !residual) {
        throw std::invalid_argument("FusedRmsNormAdd requires non-null input and residual tensors");
    }
    const Tensor weight = weight_.tensor();
    if (x->device() != runtime.device() || residual->device() != runtime.device() || weight->device() != runtime.device()) {
        throw std::invalid_argument("FusedRmsNormAdd runtime and tensor devices differ");
    }
    if (x->shape() != residual->shape() || x->dtype() != residual->dtype() || x->dtype() != weight->dtype()) {
        throw std::invalid_argument("FusedRmsNormAdd shapes or dtypes differ");
    }
#if defined(INFINI_OPS_BASE_FUSED_RMS_NORM_ADD_H_)
    if (infinilm::execution::has_cpu_or_cuda_fusion<infini::ops::FusedRmsNormAdd>(device_.type())) {
        const float epsilon = static_cast<float>(eps_);
        const std::optional<Tensor> ops_weight{weight};
        infinilm::execution::submit<infini::ops::FusedRmsNormAdd>(
            runtime,
            infinilm::execution::implicit_config<infini::ops::FusedRmsNormAdd>(runtime.device().type()),
            x, residual, ops_weight, epsilon);
        INFINILM_TRACE_OP(AddRMSNorm, residual);
        return;
    }
#endif
    auto normalized = forward(runtime, x);
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
        normalized, residual, residual);
    INFINILM_TRACE_OP(Add, residual);
}

std::string RMSNorm::extra_repr() const {
    return "RMSNorm(normalized_shape=" + std::to_string(normalized_shape_) + ", eps=" + std::to_string(eps_) + ", dtype=" + std::to_string(static_cast<int>(dtype_)) + ")";
}

} // namespace infinilm::layers
