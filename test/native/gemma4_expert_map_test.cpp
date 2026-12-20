#include "models/gemma4/gemma4_expert_map.hpp"
#include "runtime/runtime.hpp"
#include "weights/weights.hpp"
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
using namespace infinilm::runtime;
using namespace infinilm::layers::moe;
using infinilm::models::gemma4::gemma4_expert_map;

void require(bool ok, const char *msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

void verify_bank(Runtime &rt, const Shape &full, size_t rank, const std::vector<int32_t> &mapping) {
    const auto rows = full[0];
    const auto stride = full[1] * full[2];
    // Use raw BF16 bits to distinguish both projections, all experts and every column.
    std::vector<uint16_t> data(rows * stride);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<uint16_t>(i + 1);
    }
    auto all = Tensor::from_blob(data.data(), full, DataType::kBFloat16, rt.device());
    infinilm::weights::Weight bank(rt, full, DataType::kBFloat16, 0, rank, 2);
    bank.load(rt, all);
    require(bank->shape() == Shape{rows / 2, full[1], full[2]}, "wrong expert storage shape");
    const auto *actual = reinterpret_cast<const uint16_t *>(bank->data());
    for (size_t global = 0; global < rows; ++global) {
        const int local = mapping.at(global);
        if (local == -1) {
            continue;
        }
        require(local >= 0 && static_cast<size_t>(local) < rows / 2, "invalid local expert");
        require(std::memcmp(actual + local * stride, data.data() + global * stride, stride * sizeof(uint16_t)) == 0,
                "the expert map and loaded rows disagree");
    }
}

void run() {
    const auto runtime = Runtime::create({Device::Type::kCpu, 0});
    std::vector<int> owners(128);
    for (size_t rank = 0; rank < 2; ++rank) {
        const auto ep = make_ep_config("local_allreduce", 2, 2, rank);
        const auto rows = gemma4_expert_map(ep, 128, 8, 2, rank);
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto expected = (i / 64 == rank) ? static_cast<int>(i % 64) : -1;
            require(rows[i] == expected, "incorrect placement");
            owners[i] += rows[i] >= 0;
        }
        verify_bank(*runtime, {128, 16, 12}, rank, rows);
        verify_bank(*runtime, {128, 12, 8}, rank, rows);
    }
    for (int count : owners) {
        require(count == 1, "an expert was missing or counted twice");
    }

    const auto reject = [](EPConfig ep, size_t experts, size_t top_k, size_t tp, size_t rank) {
        try {
            (void)gemma4_expert_map(ep, experts, top_k, tp, rank);
        } catch (const std::invalid_argument &) { return; }
        throw std::runtime_error("invalid expert placement accepted");
    };
    const auto ep = make_ep_config("local_allreduce", 2, 2, 0);
    reject({}, 128, 8, 2, 0);
    reject(ep, 127, 8, 2, 0);
    reject(ep, 128, 0, 2, 0);
    reject(ep, 128, 65, 2, 0);
    reject(ep, 128, 8, 2, 1);
    reject(ep, 128, 8, 4, 0);
    reject(ep, 128, 8, 1, 0);
    reject(ep, 128, 8, 0, 0);
    reject(ep, 128, 8, 2, 2);
    reject(make_ep_config("ag_rs", 2, 2, 0), 128, 8, 2, 0);
}
} // namespace

int main() {
    try {
        run();
        std::puts("128 unique experts, 2 logical ranks, 4 BF16 weight slices, 10 invalid layouts rejected: PASS");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "gemma4_expert_map_test: %s\n", e.what());
        return 1;
    }
}
