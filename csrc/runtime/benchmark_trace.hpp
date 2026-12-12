#pragma once

#include "device.hpp"

#include <cstddef>

namespace infinilm::runtime::benchmark_trace {

void record(const char *event, const Device &device, size_t bytes = 0) noexcept;

// The label must remain valid for the lifetime of the scope.
class Scope {
public:
    Scope(const char *phase, const Device &device) noexcept;
    ~Scope();

    Scope(const Scope &) = delete;
    Scope &operator=(const Scope &) = delete;

private:
    const Device &device_;
    const char *previous_;
};

} // namespace infinilm::runtime::benchmark_trace
