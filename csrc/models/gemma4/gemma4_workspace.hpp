#pragma once

#include "../../runtime/runtime.hpp"
#include <algorithm>

namespace infinilm::models::gemma4 {

/// Persistent flat scratch buffer reused across decode steps. Returning a
/// contiguous view over the cached storage avoids a fresh Tensor::empty
/// allocation on every token while keeping the caller's tensor shapes exact.
class DecodeScratchBuffer {
public:
    infinilm::runtime::Tensor view(infinilm::runtime::Runtime &runtime,
                                   const infinilm::runtime::Shape &shape,
                                   const infinilm::runtime::DataType &dtype) const {
        size_t needed = 1;
        for (const auto dim : shape) {
            needed *= dim;
        }
        // Captured addresses belong to the plan. Eager scratch may be reused
        // or grown by the next request, so keep it separate from the graph.
        if (needed == 0 || runtime.isGraphRecording()) {
            return infinilm::runtime::Tensor::empty(runtime, shape, dtype);
        }
        const bool reusable = storage_ && storage_->dtype() == dtype
                           && storage_->device() == runtime.device();
        if (!reusable || storage_->numel() < needed) {
            const size_t capacity = reusable && storage_->numel() > 0
                                      ? std::max(needed, storage_->numel() * 2)
                                      : needed;
            storage_ = infinilm::runtime::Tensor::empty(runtime, {capacity}, dtype);
        }
        return storage_->narrow({{0, 0, needed}})->view(shape);
    }

private:
    mutable infinilm::runtime::Tensor storage_;
};

/// Runs a dense linear layer into decode scratch storage when the layer can
/// advertise its local output width; otherwise falls back to allocation.
template <typename Layer>
infinilm::runtime::Tensor linear_forward_reuse(
    const Layer &layer,
    infinilm::runtime::Runtime &runtime,
    infinilm::runtime::Tensor &input,
    const DecodeScratchBuffer &scratch,
    bool decode_single) {
    if (decode_single) {
        if (const auto width = layer.local_output_features(); width.has_value()) {
            auto shape = input->shape();
            shape.back() = *width;
            auto out = scratch.view(runtime, shape, input->dtype());
            return layer.forward_into(runtime, input, out);
        }
    }
    return layer.forward(runtime, input);
}

} // namespace infinilm::models::gemma4
