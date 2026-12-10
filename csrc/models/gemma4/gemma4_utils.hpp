#pragma once

#include "../../utils.hpp"
#include "execution/submit.hpp"
#include "runtime/runtime.hpp"
#include <stdexcept>
#include <string>

namespace infinilm::models::gemma4::detail {

using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

inline Tensor mul_scalar(Runtime &runtime, const Tensor &x, double scale) {
    auto out = Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()), x, scale, out);
    INFINILM_TRACE_OP(Mul, out);
    return out;
}

inline Tensor add_tensors(Runtime &runtime, const Tensor &a, const Tensor &b) {
    auto out = Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()), a, b, out);
    INFINILM_TRACE_OP(Add, out);
    return out;
}

// Ops failures report only a generic provider message; tag the failing stage so
// the model-level error is actionable.
template <class Fn>
auto run_labeled(const char *label, Fn &&fn) -> decltype(fn()) {
    try {
        return fn();
    } catch (const std::exception &error) {
        throw std::runtime_error(std::string("gemma4[") + label + "]: " + error.what());
    }
}

} // namespace infinilm::models::gemma4::detail
