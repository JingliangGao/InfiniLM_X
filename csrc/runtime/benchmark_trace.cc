#include "benchmark_trace.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace infinilm::runtime::benchmark_trace {
namespace {

thread_local const char *current_phase = "outside_model";

bool enabled() noexcept {
    static const bool active = [] {
        const char *value = std::getenv("INFINILM_BENCH_TRACE");
        return value && std::strcmp(value, "1") == 0;
    }();
    return active;
}

} // namespace

void record(const char *event, const Device &device, size_t bytes) noexcept {
    if (!enabled()) {
        return;
    }
    try {
        const auto timestamp = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch());
        std::fprintf(stderr,
                     "[INFINILM_BENCH_TRACE] {\"event\":\"%s\",\"phase\":\"%s\",\"device\":\"%s\","
                     "\"bytes\":%zu,\"host_timestamp_ns\":%llu}\n",
                     event, current_phase, device.ToString().c_str(), bytes,
                     static_cast<unsigned long long>(timestamp.count()));
    } catch (...) {
        std::fputs("[INFINILM_BENCH_TRACE] {\"event\":\"trace_error\"}\n", stderr);
    }
}

Scope::Scope(const char *phase, const Device &device) noexcept
    : device_(device), previous_(current_phase) {
    if (enabled()) {
        current_phase = phase;
        record("begin", device_);
    }
}

Scope::~Scope() {
    if (enabled()) {
        record("end", device_);
        current_phase = previous_;
    }
}

} // namespace infinilm::runtime::benchmark_trace
