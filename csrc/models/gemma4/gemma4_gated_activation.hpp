#pragma once

#include "../../execution/submit.hpp"
#include "../../utils.hpp"
#include "runtime/runtime.hpp"

#if __has_include("base/gelu_tanh_and_mul.h")
#include "base/gelu_tanh_and_mul.h"
#define INFINILM_HAS_GELU_TANH_AND_MUL 1
#endif

namespace infinilm::models::gemma4 {

inline bool can_fuse_gate_up(const infinilm::runtime::Runtime &runtime,
                             infinilm::runtime::DataType dtype) {
#if defined(INFINILM_HAS_GELU_TANH_AND_MUL)
    const auto device = runtime.device().type();
    using Type = infinilm::runtime::Device::Type;
    return dtype == infinilm::runtime::DataType::kBFloat16 && (device == Type::kMetax || device == Type::kMars);
#else
    (void)runtime;
    (void)dtype;
    return false;
#endif
}

#if defined(INFINILM_HAS_GELU_TANH_AND_MUL)
inline infinilm::runtime::Tensor fused_gate_activation(infinilm::runtime::Runtime &runtime,
                                                       const infinilm::runtime::Tensor &packed) {
    auto shape = packed->shape();
    shape.back() /= 2;
    auto out = infinilm::runtime::Tensor::empty(runtime, shape, packed->dtype());
    infinilm::execution::submit<infini::ops::GeluTanhAndMul>(
        runtime, infini::ops::GeluTanhAndMul::DefaultConfig(runtime.device().type()), packed, out);
    INFINILM_TRACE_OP(GeluTanhAndMul, out);
    return out;
}
#endif

} // namespace infinilm::models::gemma4
