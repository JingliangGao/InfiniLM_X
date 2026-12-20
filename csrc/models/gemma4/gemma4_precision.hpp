#pragma once

#include "gemma4_ops.hpp"
#include "runtime/runtime.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <optional>

namespace infinilm::models::gemma4 {

// Read once before allocating the first pool weights. All ranks and every
// request in the process must use the same reduction precision.
inline bool fp32_reductions_enabled() {
    static const bool enabled = [] {
        const char *value = std::getenv("INFINILM_GEMMA4_FP32_REDUCTIONS");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

// Gemma4 eager attention normalizes in FP32 before casting the probabilities
// to the query dtype. A BF16 scratch buffer rounds exp(x) before division.
inline void attention_softmax(infinilm::runtime::Runtime &runtime,
                              const infinilm::runtime::Tensor &scores, const infini::ops::Config &config) {
    using Tensor = infinilm::runtime::Tensor;
    using DataType = infinilm::runtime::DataType;
    constexpr auto policy = infinilm::execution::RecordingPolicy::DeviceOnly;
    auto normalize = [&](const Tensor &x) {
        infinilm::execution::submit<infini::ops::Softmax>(
            runtime, policy, config, x, int64_t{-1}, std::optional<infini::ops::DataType>{}, x);
    };
    if (!fp32_reductions_enabled() || scores->dtype() != DataType::kBFloat16) {
        normalize(scores);
        return;
    }

    // Both callers own contiguous attention scores. Tile complete rows so
    // that a long prompt does not need a second full attention matrix.
    if (scores->numel() == 0) {
        return;
    }
    const auto width = scores->shape().back();
    const auto rows = scores->numel() / width;
    const auto matrix = scores->view({rows, width});
    constexpr size_t max_elements = 32 * 1024 * 1024;
    const auto block = std::min<size_t>(rows, std::max<size_t>(1, max_elements / width));
    auto buffer = Tensor::empty(runtime, {block, width}, DataType::kFloat32);
    for (size_t start = 0; start < rows; start += block) {
        const auto count = std::min<size_t>(block, rows - start);
        auto x = matrix->narrow({{0, start, count}});
        auto work = buffer->narrow({{0, 0, count}});
        submit_required<infini::ops::Cast>(runtime, "Cast", x, work);
        normalize(work);
        submit_required<infini::ops::Cast>(runtime, "Cast", work, x);
    }
}

} // namespace infinilm::models::gemma4
