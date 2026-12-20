#include "models/gemma4/gemma4_segmented_decode.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using namespace infinilm::runtime;
using infinilm::models::gemma4::record_segmented_decode;

void require(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void test_windows() {
    using infinilm::models::gemma4::decode_window;
    constexpr size_t capacity = 1026;
    for (size_t window : {0, 1, 512, 1024, 1026, 4096}) {
        for (size_t slot = 0; slot < capacity; ++slot) {
            const auto active = decode_window(capacity, window, slot);
            const size_t expected = window && slot >= window ? slot - window + 1 : 0;
            require(active.start == expected && active.length == slot + 1 - expected,
                    "incorrect window bounds");
        }
        for (size_t invalid : {capacity, std::numeric_limits<size_t>::max()}) {
            try {
                (void)decode_window(capacity, window, invalid);
                throw std::runtime_error("invalid cursor accepted");
            } catch (const std::invalid_argument &) {}
        }
    }
    try {
        (void)decode_window(0, 0, 0);
        throw std::runtime_error("empty cache accepted");
    } catch (const std::invalid_argument &) {}
    std::puts("host window bounds: 6156 valid and 13 rejected cases PASS");
}

void upload(Runtime &rt, Tensor &dst, const std::vector<float> &values) {
    require(dst->numel() == values.size(), "upload size");
    rt.memcpyH2D(dst->data(), values.data(), dst->nbytes(), false);
}

std::vector<float> download(Runtime &rt, const Tensor &src) {
    std::vector<float> values(src->numel());
    rt.memcpyD2H(values.data(), src->data(), src->nbytes());
    return values;
}

void run(Runtime &rt, size_t window, bool pending) {
    constexpr size_t heads = 4, kv = 2, dim = 16, capacity = 1026;
    constexpr auto type = DataType::kFloat32;
    auto query = Tensor::empty(rt, {1, 1, heads, dim}, type);
    auto kc = Tensor::empty(rt, {1, kv, capacity, dim}, type);
    auto vc = Tensor::empty(rt, kc->shape(), type);
    auto k = Tensor::empty(rt, {1, kv, 1, dim}, type);
    auto v = Tensor::empty(rt, k->shape(), type);
    auto past = std::make_shared<size_t>(0);
    infini::ops::GemmConfig gemm{infini::ops::GemmConfig::Fp32Precision::DefaultFast};
    gemm.set_implementation_index(infini::ops::Gemm::DefaultConfig(rt.device().type()).implementation_index());

    std::vector<float> keys(kc->numel(), 0.0f), values(vc->numel());
    std::vector<float> q(query->numel(), 0.0f);
    for (size_t h = 0; h < heads; ++h) {
        q[h * dim] = static_cast<float>(h + 1) * 0.25f;
    }
    for (size_t h = 0; h < kv; ++h) {
        for (size_t t = 0; t < capacity; ++t) {
            const auto off = (h * capacity + t) * dim;
            keys[off] = static_cast<float>(t % 7) * 0.125f;
            for (size_t d = 0; d < dim; ++d) {
                values[off + d] = static_cast<float>(t + 128 * h + d) / 512.0f;
            }
        }
    }
    upload(rt, query, q);
    upload(rt, kc, keys);
    upload(rt, vc, values);
    upload(rt, k, std::vector<float>(k->numel()));
    upload(rt, v, std::vector<float>(v->numel()));
    rt.startGraphRecording();
    try {
        record_segmented_decode(rt, past, query, kc, vc, k, {}, window, gemm);
        throw std::runtime_error("one-sided write accepted");
    } catch (const std::invalid_argument &) {}
    auto output = record_segmented_decode(rt, past, query, kc, vc,
                                          pending ? k : Tensor{}, pending ? v : Tensor{}, window, gemm);
    auto graph = rt.stopGraphRecording();
    require(output->shape() == Shape{1, 1, heads * dim}, "unexpected output shape");
    require(graph->execution_report().operator_count == 1, "unexpected replay plan");
    size_t iteration = 0;
    for (size_t slot : {0, 1, 510, 511, 512, 513, 1022, 1023, 1024, 1025, 0, 1}) {
        *past = slot;
        ++iteration;
        std::vector<float> new_k(k->numel(), 0.0f), new_v(v->numel());
        for (size_t h = 0; h < kv; ++h) {
            new_k[h * dim] = static_cast<float>(h + iteration) * 0.125f;
            for (size_t d = 0; d < dim; ++d) {
                new_v[h * dim + d] = static_cast<float>(iteration + d + 32 * h) * 0.0625f;
                const auto offset = (h * capacity + slot) * dim + d;
                keys[offset] = new_k[h * dim + d];
                values[offset] = new_v[h * dim + d];
            }
        }
        if (pending) {
            upload(rt, k, new_k);
            upload(rt, v, new_v);
        } else {
            // Simulate a slot-aware writer or an earlier shared layer.
            upload(rt, kc, keys);
            upload(rt, vc, values);
        }
        graph->run();
        rt.syncStream();
        require(download(rt, kc) == keys && download(rt, vc) == values, "wrong or stale KV slot");
        const auto result = download(rt, output);
        const size_t start = window && slot + 1 > window ? slot + 1 - window : 0;
        for (size_t h = 0; h < heads; ++h) {
            for (size_t d = 0; d < dim; ++d) {
                double numerator = 0, denominator = 0;
                for (size_t t = start; t <= slot; ++t) {
                    const auto off = (h / (heads / kv) * capacity + t) * dim;
                    const double weight = std::exp(static_cast<double>(q[h * dim]) * keys[off]);
                    numerator += values[off + d] * weight;
                    denominator += weight;
                }
                require(std::abs(result[h * dim + d] - numerator / denominator) < 0.0001, "incorrect decode window");
            }
        }
    }
    *past = capacity;
    try {
        graph->run();
        throw std::runtime_error("past-end slot accepted");
    } catch (const std::invalid_argument &) {}
    require(download(rt, kc) == keys && download(rt, vc) == values, "past-end write changed cache");
    std::printf("window=%zu pending=%d steps=%zu PASS\n", window, static_cast<int>(pending), iteration);
}
} // namespace

int main(int argc, char **argv) {
    try {
        test_windows();
        if (argc == 1) {
            return 0;
        }
        if (argc != 2 || std::strcmp(argv[1], "nvidia") != 0) {
            throw std::invalid_argument("usage: test_gemma4_segmented_decode [nvidia]");
        }
        const auto runtime = Runtime::create({Device::Type::kNvidia, 0});
        for (size_t window : {0, 512, 1024}) {
            run(*runtime, window, true);
            run(*runtime, window, false);
        }
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "gemma4_segmented_decode_test: %s\n", error.what());
        return 1;
    }
}
