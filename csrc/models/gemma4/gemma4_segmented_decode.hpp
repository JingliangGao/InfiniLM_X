#pragma once

#include "../../execution/submit.hpp"
#include "runtime/tensor.hpp"
#include <algorithm>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>

namespace infinilm::models::gemma4 {

struct DecodeWindow {
    size_t start;
    size_t length;
};

inline DecodeWindow decode_window(size_t capacity, size_t window, size_t slot) {
    // Validate before adding one, including if a negative cursor was cast to size_t.
    if (slot >= capacity) {
        throw std::invalid_argument("Gemma4 graph slot exceeds the cache capacity.");
    }
    const auto end = slot + 1;
    const auto length = window ? std::min(window, end) : end;
    return {end - length, length};
}

// Only the segmented (host-controlled) graph uses this callback. The plan
// updates the validated cursor before replay. A captured integer would reuse
// the first slot at every step. The query and output keep fixed addresses.
inline infinilm::runtime::Tensor record_segmented_decode(
    infinilm::runtime::Runtime &runtime,
    const std::shared_ptr<const size_t> &past,
    const infinilm::runtime::Tensor &query,
    const infinilm::runtime::Tensor &k_cache,
    const infinilm::runtime::Tensor &v_cache,
    const infinilm::runtime::Tensor &pending_key,
    const infinilm::runtime::Tensor &pending_value,
    size_t sliding_window,
    const infini::ops::GemmConfig &gemm) {
    using Tensor = infinilm::runtime::Tensor;
    if (!runtime.isGraphRecording() || !past || !query || !k_cache || !v_cache
        || query->ndim() != 4 || query->size(0) != 1 || query->size(1) != 1
        || k_cache->ndim() != 4 || k_cache->size(0) != 1 || k_cache->shape() != v_cache->shape()
        || k_cache->size(3) != query->size(3) || !query->size(3)
        || k_cache->dtype() != query->dtype() || v_cache->dtype() != query->dtype()
        || k_cache->device() != runtime.device() || v_cache->device() != runtime.device()
        || query->device() != runtime.device()) {
        throw std::invalid_argument("Gemma4 segmented decode needs a single query and matching K/V storage.");
    }
    const auto capacity = k_cache->size(2);
    const auto window = sliding_window ? std::min(capacity, sliding_window) : capacity;
    const auto heads = query->size(2);
    const auto kv_heads = k_cache->size(1);
    if (!window || !heads || !kv_heads || heads % kv_heads != 0
        || heads > std::numeric_limits<size_t>::max() / window) {
        throw std::invalid_argument("Gemma4 segmented decode has invalid head or window dimensions.");
    }
    // A slot-aware writer already populated both halves, or the plan must
    // write both of them here. Shared layers have no pending writes.
    const auto valid_write = [&](const Tensor &t) {
        return t && t->device() == runtime.device() && t->dtype() == query->dtype()
            && t->shape() == infinilm::runtime::Shape{1, kv_heads, 1, query->size(3)};
    };
    if ((pending_key || pending_value) && (!valid_write(pending_key) || !valid_write(pending_value))) {
        throw std::invalid_argument("Gemma4 segmented decode requires a matching pair of pending writes.");
    }
    const auto copy = infini::ops::Copy::DefaultConfig(runtime.device().type());
    const auto softmax = infini::ops::Softmax::DefaultConfig(runtime.device().type());
    const auto groups = heads / kv_heads;
    auto q = query->view({kv_heads, groups, query->size(3)});
    auto output = Tensor::empty(runtime, q->shape(), q->dtype());
    auto scores = Tensor::empty(runtime, {heads * window}, q->dtype());
    auto attend = [owner = runtime.shared_from_this(), past, q, k_cache, v_cache, pending_key, pending_value,
                   scores, output, capacity, window, heads, copy, gemm, softmax] {
        auto &rt = *owner;
        const auto slot = *past;
        const auto active = decode_window(capacity, window, slot);
        if (pending_key) {
            auto k_dst = k_cache->narrow({{2, slot, 1}});
            auto v_dst = v_cache->narrow({{2, slot, 1}});
            infinilm::execution::submit<infini::ops::Copy>(rt, copy, pending_key, false, k_dst);
            infinilm::execution::submit<infini::ops::Copy>(rt, copy, pending_value, false, v_dst);
        }

        const auto len = active.length;
        const auto start = active.start;
        auto keys = k_cache->narrow({{2, start, len}})->squeeze(0)->permute({0, 2, 1});
        auto values = v_cache->narrow({{2, start, len}})->squeeze(0);
        auto weights = scores->narrow({{0, 0, heads * len}})->view({q->size(0), q->size(1), len});
        constexpr auto policy = infinilm::execution::RecordingPolicy::DeviceOnly;
        infinilm::execution::submit<infini::ops::Gemm>(
            rt, policy, gemm, q, keys, std::optional<Tensor>{}, std::optional<float>{1.0F},
            std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, weights);
        INFINILM_TRACE_OP(Gemm, weights);
        auto probabilities = weights->view({heads, 1, len});
        infinilm::execution::submit<infini::ops::Softmax>(
            rt, policy, softmax, probabilities, int64_t{-1},
            std::optional<infini::ops::DataType>{}, probabilities);
        INFINILM_TRACE_OP(CausalSoftmax, probabilities);
        infinilm::execution::submit<infini::ops::Gemm>(
            rt, policy, gemm, weights, values, std::optional<Tensor>{}, std::optional<float>{1.0F},
            std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, output);
        INFINILM_TRACE_OP(Gemm, output);
    };
    runtime.addGraphOperator(std::make_shared<infinilm::execution::graph::RecordedCall>(
        std::move(attend), false, true));
    return output->view({1, 1, heads * query->size(3)});
}

} // namespace infinilm::models::gemma4
