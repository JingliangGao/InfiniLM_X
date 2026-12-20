#pragma once

#include "../../layers/moe/ep/ep_config.hpp"
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace infinilm::models::gemma4 {

// Only placement metadata is built on the host. Token choices stay on device.
inline std::vector<int32_t> gemma4_expert_map(
    const infinilm::layers::moe::EPConfig &ep, size_t experts, size_t top_k,
    size_t tp_size, size_t tp_rank) {
    using infinilm::layers::moe::EPBackend;
    if (ep.backend != EPBackend::LocalAllReduce || tp_size <= 1 || tp_rank >= tp_size
        || ep.ep_size != tp_size || ep.ep_rank != tp_rank || !top_k
        || experts > static_cast<size_t>(std::numeric_limits<int32_t>::max())
        || experts % tp_size || experts / tp_size < top_k) {
        throw std::invalid_argument(
            "Gemma4 EP needs matching TP ranks, local_allreduce and equal shards of at least top-k experts.");
    }
    const auto placement = infinilm::layers::moe::make_expert_placement(ep, experts);
    std::vector<int32_t> rows(experts, -1);
    for (size_t id = placement.local_expert_start; id < placement.local_expert_end; ++id) {
        rows[id] = static_cast<int32_t>(placement.global_to_local(id));
    }
    return rows;
}

} // namespace infinilm::models::gemma4
