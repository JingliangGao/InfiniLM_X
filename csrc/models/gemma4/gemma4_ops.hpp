#pragma once

#include "../../execution/submit.hpp"
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

// Reduced InfiniOps profiles install all base headers but expose only selected
// operators via the generated public API in `infini/ops.h`.
namespace infini::ops {
class Cast;
class Clip;
class Softplus;
class RoutedExperts;
} // namespace infini::ops

namespace infinilm::models::gemma4 {

inline bool device_decode_fusions(infinilm::runtime::Device::Type device, size_t tokens) {
    using Type = infinilm::runtime::Device::Type;
    if (tokens != 1 || (device != Type::kMars && device != Type::kMetax)) {
        return false;
    }
    const auto *value = std::getenv("INFINILM_GEMMA4_DEVICE_DECODE");
    return value && std::strcmp(value, "1") == 0;
}

template <class Op, class = void>
inline constexpr bool has_public_op = false;

template <class Op>
inline constexpr bool has_public_op<Op, std::void_t<decltype(sizeof(Op))>> = true;

// Older SDKs only support the original single-rank signature.
template <class Op>
constexpr bool has_expert_map() {
    using T = infini::ops::Tensor;
    if constexpr (has_public_op<Op>) {
        return std::is_invocable_v<const Op &, T, T, T, T, T, std::optional<T>, std::string, T>;
    }
    return false;
}

// An older mapped SDK returns BF16. Only request FP32 if the installed
// operator explicitly accepts it as the destination for local sums.
template <class Op, class = void>
inline constexpr bool has_fp32_expert_partials = false;

template <class Op>
inline constexpr bool has_fp32_expert_partials<Op, std::void_t<decltype(Op::kFp32ExpertPartials)>> = Op::kFp32ExpertPartials;

// A mapped-only provider cannot return FP32 width-sharded outputs.
template <class Op, class = void>
inline constexpr bool has_fp32_width_partials = false;

template <class Op>
inline constexpr bool has_fp32_width_partials<Op, std::void_t<decltype(Op::kFp32WidthPartials)>> = Op::kFp32WidthPartials;

template <class Op>
void require_provider(infinilm::runtime::Runtime &runtime, const char *name) {
    if constexpr (has_public_op<Op>) {
        if (!Op::active_implementation_indices(runtime.device().type()).empty()) {
            return;
        }
    }
    throw std::runtime_error(std::string("Gemma 4 requires an InfiniOps provider for `") + name + "`.");
}

template <class Op, class... Args>
void submit_required(infinilm::runtime::Runtime &runtime, const char *name, const Args &...args) {
    if constexpr (has_public_op<Op>) {
        // DefaultConfig validates the device and first active implementation.
        // Avoid materializing an additional provider list on every decode step.
        infinilm::execution::submit<Op>(runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                                        Op::DefaultConfig(runtime.device().type()), args...);
    } else {
        require_provider<Op>(runtime, name);
    }
}

} // namespace infinilm::models::gemma4
