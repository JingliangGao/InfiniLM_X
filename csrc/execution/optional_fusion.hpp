#pragma once

#include "runtime/runtime.hpp"
#include <infini/ops.h>

namespace infinilm::execution {

// The SDK's generated `ops.h` may declare an operator without registering a
// provider. The provider list is fixed at build time, so query it once per
// device type instead of allocating a vector at every decode step.
template <typename Op>
bool has_cpu_or_cuda_fusion(infinilm::runtime::Device::Type device) {
    using Type = infinilm::runtime::Device::Type;
    if (device == Type::kCpu) {
        static const bool available = !Op::active_implementation_indices(Type::kCpu).empty();
        return available;
    }
    if (device == Type::kNvidia) {
        static const bool available = !Op::active_implementation_indices(Type::kNvidia).empty();
        return available;
    }
    return false;
}

} // namespace infinilm::execution
