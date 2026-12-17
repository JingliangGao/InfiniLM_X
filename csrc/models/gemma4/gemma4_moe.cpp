#include "gemma4_moe.hpp"

#if __has_include("base/routed_experts.h")
#include "base/routed_experts.h"
#define INFINILM_HAS_ROUTED_EXPERTS 1
#endif

#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/submit.hpp"
#include "../../utils.hpp"
#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"
#include <cmath>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4 {
namespace {

infinilm::runtime::Tensor gpu_fill_shape(infinilm::runtime::Runtime &runtime,
                                         const std::vector<size_t> &shape,
                                         double value,
                                         infinilm::runtime::DataType dtype) {
    auto t = infinilm::runtime::Tensor::empty(runtime, shape, dtype);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
        t, value, t);
    return t;
}

infinilm::runtime::Tensor gpu_mul_scalar(infinilm::runtime::Runtime &runtime,
                                         const infinilm::runtime::Tensor &a,
                                         double alpha) {
    auto out = infinilm::runtime::Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        a, alpha, out);
    return out;
}

void gpu_add_inplace(infinilm::runtime::Runtime &runtime,
                     infinilm::runtime::Tensor &a,
                     const infinilm::runtime::Tensor &b) {
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
        a, b, a);
    INFINILM_TRACE_OP(Add, a);
}

void gpu_mul_inplace(infinilm::runtime::Runtime &runtime,
                     infinilm::runtime::Tensor &a,
                     const infinilm::runtime::Tensor &b) {
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        a, b, a);
}

void gpu_gelu_tanh_inplace(infinilm::runtime::Runtime &runtime,
                           infinilm::runtime::Tensor &a) {
    infinilm::execution::submit<infini::ops::Gelu>(
        runtime, infini::ops::Gelu::DefaultConfig(runtime.device().type()),
        a, std::string("tanh"), a);
}

infinilm::runtime::Tensor gpu_rmsnorm_unscaled(infinilm::runtime::Runtime &runtime,
                                               const infinilm::runtime::Tensor &x,
                                               const infinilm::runtime::Tensor &ones,
                                               double eps) {
    auto out = infinilm::runtime::Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::RmsNorm>(
        runtime, infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
        x, ones, static_cast<float>(eps), out);
    INFINILM_TRACE_OP(RMSNorm, out);
    return out;
}

void gpu_gemm_into(infinilm::runtime::Runtime &runtime,
                   const infini::ops::GemmConfig &gemm_config,
                   const infinilm::runtime::Tensor &a,
                   const infinilm::runtime::Tensor &b,
                   float alpha,
                   infinilm::runtime::Tensor &out,
                   float beta = 0.0F) {
    const std::optional<infinilm::runtime::Tensor> c_opt = (beta != 0.0F) ? std::optional<infinilm::runtime::Tensor>{out} : std::nullopt;
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        gemm_config, a, b,
        c_opt, std::optional<float>{alpha},
        std::optional<float>{beta}, std::optional<int>{}, std::optional<int>{}, out);
    INFINILM_TRACE_OP(Gemm, out);
}

infinilm::runtime::Tensor gpu_gemm(infinilm::runtime::Runtime &runtime,
                                   const infini::ops::GemmConfig &gemm_config,
                                   const infinilm::runtime::Tensor &a,
                                   const infinilm::runtime::Tensor &b,
                                   const std::vector<size_t> &out_shape,
                                   float alpha = 1.0F) {
    auto out = infinilm::runtime::Tensor::empty(runtime, out_shape, a->dtype());
    gpu_gemm_into(runtime, gemm_config, a, b, alpha, out);
    return out;
}

std::vector<float> tensor_to_f32_host(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &t) {
    const size_t n = t->numel();
    std::vector<float> out(n, 1.0f);
    const auto dt = t->dtype();
    const bool is_cpu = (t->device().type() == infinilm::runtime::Device::Type::kCpu);
    if (dt == infinilm::runtime::DataType::kFloat32) {
        if (is_cpu) {
            std::memcpy(out.data(), t->data(), n * sizeof(float));
        } else {
            runtime.memcpyD2H(out.data(), t->data(), n * sizeof(float));
        }
    } else if (dt == infinilm::runtime::DataType::kBFloat16 || dt == infinilm::runtime::DataType::kFloat16) {
        std::vector<uint16_t> raw(n, 0);
        if (is_cpu) {
            std::memcpy(raw.data(), t->data(), n * sizeof(uint16_t));
        } else {
            runtime.memcpyD2H(raw.data(), t->data(), n * sizeof(uint16_t));
        }
        if (dt == infinilm::runtime::DataType::kBFloat16) {
            for (size_t i = 0; i < n; ++i) {
                out[i] = bf16_to_f32(raw[i]);
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                out[i] = f16_to_f32(raw[i]);
            }
        }
    } else {
        throw std::runtime_error("Unsupported dtype in Gemma4TextRouter tensor_to_f32_host");
    }
    return out;
}

infinilm::runtime::Tensor f32_host_to_tensor(infinilm::runtime::Runtime &runtime,
                                             const std::vector<float> &vals,
                                             const std::vector<size_t> &shape,
                                             infinilm::runtime::DataType dtype,
                                             bool is_parameter = false) {
    auto dst = is_parameter ? infinilm::runtime::Tensor::empty_parameter(runtime, shape, dtype)
                            : infinilm::runtime::Tensor::empty(runtime, shape, dtype);
    const size_t n = vals.size();
    const bool is_cpu = (dst->device().type() == infinilm::runtime::Device::Type::kCpu);
    if (dtype == infinilm::runtime::DataType::kFloat32) {
        if (is_cpu) {
            std::memcpy(dst->data(), vals.data(), n * sizeof(float));
        } else {
            runtime.memcpyH2D(dst->data(), vals.data(), n * sizeof(float));
        }
    } else if (dtype == infinilm::runtime::DataType::kBFloat16 || dtype == infinilm::runtime::DataType::kFloat16) {
        std::vector<uint16_t> raw(n, 0);
        if (dtype == infinilm::runtime::DataType::kBFloat16) {
            for (size_t i = 0; i < n; ++i) {
                raw[i] = f32_to_bf16(vals[i]);
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                raw[i] = f32_to_f16(vals[i]);
            }
        }
        if (is_cpu) {
            std::memcpy(dst->data(), raw.data(), n * sizeof(uint16_t));
        } else {
            runtime.memcpyH2D(dst->data(), raw.data(), n * sizeof(uint16_t));
        }
    } else {
        throw std::runtime_error("Unsupported dtype in f32_host_to_tensor");
    }
    return dst;
}

infinilm::runtime::Tensor i64_host_to_tensor(infinilm::runtime::Runtime &runtime,
                                             const std::vector<int64_t> &vals,
                                             const std::vector<size_t> &shape) {
    auto dst = infinilm::runtime::Tensor::empty(runtime, shape, infinilm::runtime::DataType::kInt64);
    const size_t bytes = vals.size() * sizeof(int64_t);
    if (dst->device().type() == infinilm::runtime::Device::Type::kCpu) {
        std::memcpy(dst->data(), vals.data(), bytes);
    } else {
        runtime.memcpyH2D(dst->data(), vals.data(), bytes);
    }
    return dst;
}

} // namespace

Gemma4TextRouter::Gemma4TextRouter(infinilm::runtime::Runtime &runtime,
                                   const Gemma4TextConfigData &cfg)
    : hidden_size_(cfg.hidden_size),
      num_experts_(cfg.num_experts),
      top_k_experts_(cfg.top_k_experts),
      rms_norm_eps_(cfg.rms_norm_eps),
      scalar_root_size_(1.0 / std::sqrt(static_cast<double>(cfg.hidden_size))),
      dtype_(cfg.dtype) {
    proj_ = this->bind_child(
        "proj",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, hidden_size_, num_experts_, false, dtype_));
    scale_ = infinilm::weights::Weight(runtime, {hidden_size_}, dtype_);
    per_expert_scale_ = infinilm::weights::Weight(runtime, {num_experts_}, dtype_);
    this->bind_weight("scale", scale_);
    this->bind_weight("per_expert_scale", per_expert_scale_);

    norm_ones_ = gpu_fill_shape(runtime, {hidden_size_}, 1.0, dtype_);
    per_expert_scale_f32_ = f32_host_to_tensor(
        runtime, std::vector<float>(num_experts_, 1.0f), {num_experts_, 1},
        infinilm::runtime::DataType::kFloat32, /*is_parameter=*/true);
}

void Gemma4TextRouter::process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool) {
    if (scale_.tensor()) {
        scaled_scale_ = gpu_mul_scalar(runtime, scale_.tensor(), scalar_root_size_);
    }
    if (per_expert_scale_.tensor()) {
        // The stable profile can expose only Cast's public API. Use the
        // teammate provider when present, without synchronizing each layer.
        const auto device = runtime.device().type();
        if (device == infinilm::runtime::Device::Type::kMetax
            && dtype_ == infinilm::runtime::DataType::kBFloat16
            && !infini::ops::Cast::active_implementation_indices(device).empty()) {
            const auto weights = per_expert_scale_.tensor();
            auto fp32 = infinilm::runtime::Tensor::empty_parameter(
                runtime, weights->shape(), infinilm::runtime::DataType::kFloat32);
            infinilm::execution::submit<infini::ops::Cast>(
                runtime, infini::ops::Cast::DefaultConfig(device), weights, fp32);
            per_expert_scale_f32_ = fp32->view({num_experts_, 1});
            return;
        }
        runtime.syncStream();
        auto host_vals = tensor_to_f32_host(runtime, per_expert_scale_.tensor());
        per_expert_scale_f32_ = f32_host_to_tensor(
            runtime, host_vals, {num_experts_, 1},
            infinilm::runtime::DataType::kFloat32, /*is_parameter=*/true);
    }
}

Gemma4RouterOutput Gemma4TextRouter::forward(infinilm::runtime::Runtime &runtime,
                                             const infinilm::runtime::Tensor &hidden_states_2d) const {
    ASSERT(hidden_states_2d->ndim() == 2);
    const size_t ntokens = hidden_states_2d->size(0);
    if (ntokens == 0) {
        return {};
    }

    auto h = gpu_rmsnorm_unscaled(runtime, hidden_states_2d, norm_ones_, rms_norm_eps_);
    if (scaled_scale_) {
        gpu_mul_inplace(runtime, h, scaled_scale_->view({1, hidden_size_}));
    } else {
        if (scale_.tensor()) {
            gpu_mul_inplace(runtime, h, scale_.tensor()->view({1, hidden_size_}));
        }
        h = gpu_mul_scalar(runtime, h, scalar_root_size_);
    }
    auto logits = proj_->forward(runtime, h);

    // Pack the four top-k and scale outputs into two allocations. Each
    // view has its own dense rows, including the unused slot indices.
    const bool pack = runtime.device().type() == infinilm::runtime::Device::Type::kMetax
                   && top_k_experts_ == 8 && num_experts_ == 128 && per_expert_scale_f32_;
    auto allocate_pair = [&](auto dtype) {
        const size_t rows = pack ? 2 * ntokens : ntokens;
        auto buffer = infinilm::runtime::Tensor::empty(runtime, {rows, top_k_experts_}, dtype);
        if (pack) {
            return std::make_pair(buffer->narrow({{0, 0, ntokens}}),
                                  buffer->narrow({{0, ntokens, ntokens}}));
        }
        return std::make_pair(buffer, infinilm::runtime::Tensor{});
    };
    auto [scores, scales] = allocate_pair(infinilm::runtime::DataType::kFloat32);
    auto [indices, scratch] = allocate_pair(infinilm::runtime::DataType::kInt32);
    if (!scratch) {
        scratch = infinilm::runtime::Tensor::empty(runtime, {ntokens, top_k_experts_}, infinilm::runtime::DataType::kInt32);
    }

    infini::ops::TopkSoftmaxConfig topk_config{0.0f, 0.0f};
    topk_config.set_implementation_index(
        infini::ops::TopkSoftmax::DefaultConfig(runtime.device().type()).implementation_index());
    infinilm::execution::submit<infini::ops::TopkSoftmax>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay, topk_config,
        logits, std::optional<infinilm::runtime::Tensor>{},
        std::optional<infinilm::runtime::Tensor>{}, /*renormalize=*/true,
        scores, indices, scratch);
    INFINILM_TRACE_OP(MoeTopkSoftmax, scores);

    const size_t nk = ntokens * top_k_experts_;
    if (per_expert_scale_f32_) {
        auto gathered_scale = scales ? scales->view({nk, 1}) : infinilm::runtime::Tensor::empty(runtime, {nk, 1}, infinilm::runtime::DataType::kFloat32);
        infinilm::execution::submit<infini::ops::Embedding>(
            runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
            indices->view({nk}), per_expert_scale_f32_, gathered_scale);
        INFINILM_TRACE_OP(Embedding, gathered_scale);
        gpu_mul_inplace(runtime, scores, gathered_scale->view({ntokens, top_k_experts_}));
    }
    Gemma4RouterOutput out;
    out.num_tokens = ntokens;
    out.top_k = top_k_experts_;
#if defined(INFINILM_HAS_ROUTED_EXPERTS)
    const auto device_type = runtime.device().type();
    bool has_device_routing = device_type == infinilm::runtime::Device::Type::kMetax;
#if defined(INFINILM_ENABLE_MARS_ROUTED_EXPERTS)
    // Only opt in when the installed InfiniOps includes the Mars provider.
    has_device_routing |= device_type == infinilm::runtime::Device::Type::kMars;
#endif
    if (has_device_routing && dtype_ == infinilm::runtime::DataType::kBFloat16) {
        out.device_scores = scores;
        out.device_ids = indices;
        return out;
    }
#endif

    runtime.syncStream();
    out.topk_weights.resize(nk);
    out.topk_indices.resize(nk);
    if (scores->device().type() == infinilm::runtime::Device::Type::kCpu) {
        std::memcpy(out.topk_weights.data(), scores->data(), nk * sizeof(float));
        std::memcpy(out.topk_indices.data(), indices->data(), nk * sizeof(int32_t));
    } else {
        runtime.memcpyD2H(out.topk_weights.data(), scores->data(), nk * sizeof(float));
        runtime.memcpyD2H(out.topk_indices.data(), indices->data(), nk * sizeof(int32_t));
    }
    return out;
}

Gemma4TextExperts::Gemma4TextExperts(infinilm::runtime::Runtime &runtime,
                                     const Gemma4TextConfigData &cfg,
                                     const infinilm::engine::distributed::RankInfo &rank)
    : tp_comm_(rank.tp_size > 1 ? rank.comm : nullptr),
      num_experts_(cfg.num_experts),
      hidden_size_(cfg.hidden_size),
      top_k_experts_(cfg.top_k_experts),
      dtype_(cfg.dtype) {
    if (rank.tp_size <= 0 || rank.tp_rank < 0 || rank.tp_rank >= rank.tp_size
        || (rank.tp_size > 1 && !tp_comm_) || cfg.moe_intermediate_size % rank.tp_size != 0) {
        throw std::invalid_argument("Gemma4TextExperts invalid tensor parallel configuration");
    }
    const size_t width = cfg.moe_intermediate_size;
    moe_intermediate_size_ = width / rank.tp_size;
    // Expose the gate/up axis while loading so both projections take the same
    // intermediate slice. The expert kernel still consumes a packed 3D bank.
    if (rank.tp_size == 1) {
        gate_up_proj_ = infinilm::weights::Weight(runtime, {num_experts_, 2 * width, hidden_size_}, dtype_);
    } else {
        gate_up_proj_ = infinilm::weights::Weight(
            runtime, {num_experts_, 2, width, hidden_size_}, dtype_, 2, rank.tp_rank, rank.tp_size);
    }
    down_proj_ = infinilm::weights::Weight(
        runtime, {num_experts_, hidden_size_, width}, dtype_, 2, rank.tp_rank, rank.tp_size);
    this->bind_weight("gate_up_proj", gate_up_proj_);
    this->bind_weight("down_proj", down_proj_);

    ones_k_ = gpu_fill_shape(runtime, {1, top_k_experts_}, 1.0, dtype_);
    const auto selected_gemm = infini::ops::Gemm::DefaultConfig(runtime.device().type());
    gemm_config_.set_implementation_index(selected_gemm.implementation_index());
}

infinilm::runtime::Tensor Gemma4TextExperts::forward(infinilm::runtime::Runtime &runtime,
                                                     const infinilm::runtime::Tensor &hidden_states_2d,
                                                     const Gemma4RouterOutput &routing) const {
    auto result = forward_local(runtime, hidden_states_2d, routing);
    // Router and tokens are replicated. Sum once after combining all top-k
    // contributions and before the decoder's expert-output RMSNorm.
    if (tp_comm_ && routing.num_tokens > 0) {
        infinilm::engine::distributed::allreduce_(runtime, result, result, infinicclSum, tp_comm_);
    }
    return result;
}

void Gemma4TextExperts::reduce_pair(infinilm::runtime::Runtime &runtime,
                                    const infinilm::runtime::Tensor &input, const Gemma4RouterOutput &routing,
                                    infinilm::runtime::Tensor pair) const {
    if (!tp_comm_ || !routing.device_ids || routing.num_tokens != 1 || pair->ndim() != 2 || pair->size(0) != 2 || pair->size(1) != hidden_size_ || !pair->is_contiguous()) {
        throw std::invalid_argument("Invalid Gemma4 paired reduction");
    }
    auto expert = pair->narrow({{0, 1, 1}});
    forward_local(runtime, input, routing, expert);
    infinilm::engine::distributed::allreduce_(runtime, pair, pair, infinicclSum, tp_comm_);
}

infinilm::runtime::Tensor Gemma4TextExperts::forward_local(infinilm::runtime::Runtime &runtime,
                                                           const infinilm::runtime::Tensor &hidden_states_2d,
                                                           const Gemma4RouterOutput &routing, infinilm::runtime::Tensor output) const {
    const size_t n = routing.num_tokens;
    const size_t k = routing.top_k;
    if (n == 0) {
        return hidden_states_2d;
    }

    auto gu_bank = gate_up_proj_.tensor();
    if (tp_comm_) {
        gu_bank = gu_bank->view({num_experts_, 2 * moe_intermediate_size_, hidden_size_});
    }
    auto dn_bank = down_proj_.tensor();

#if defined(INFINILM_HAS_ROUTED_EXPERTS)
    if (routing.device_ids) {
        if (!output) {
            output = infinilm::runtime::Tensor::empty(runtime, {n, hidden_size_}, dtype_);
        }
        infinilm::execution::submit<infini::ops::RoutedExperts>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::RoutedExperts::DefaultConfig(runtime.device().type()),
            hidden_states_2d, gu_bank, dn_bank, routing.device_scores, routing.device_ids,
            std::string("gelu_tanh"), output);
        INFINILM_TRACE_OP(RoutedExperts, output);
        return output;
    }
#endif

    // Decode fast path (N == 1): no gather/unpermute overhead, single reusable buffer y_e + in-place add.
    if (n == 1) {
        auto acc = infinilm::runtime::Tensor::empty(runtime, {1, hidden_size_}, dtype_);
        auto y_e = infinilm::runtime::Tensor::empty(runtime, {1, hidden_size_}, dtype_);
        for (size_t slot = 0; slot < k; ++slot) {
            const size_t e = static_cast<size_t>(routing.topk_indices[slot]);
            const float w = routing.topk_weights[slot];
            auto w_gu_t = gu_bank->narrow({{0, e, 1}})->squeeze(0)->permute({1, 0});
            auto gu = gpu_gemm(runtime, gemm_config_, hidden_states_2d, w_gu_t, {1, 2 * moe_intermediate_size_});
            auto gu2 = gu->view({2, moe_intermediate_size_});
            auto gate = gu2->narrow({{0, 0, 1}});
            auto up = gu2->narrow({{0, 1, 1}});
            gpu_gelu_tanh_inplace(runtime, gate);
            gpu_mul_inplace(runtime, gate, up);
            auto w_dn_t = dn_bank->narrow({{0, e, 1}})->squeeze(0)->permute({1, 0});
            if (slot == 0) {
                gpu_gemm_into(runtime, gemm_config_, gate, w_dn_t, w, acc, 0.0F);
            } else {
                gpu_gemm_into(runtime, gemm_config_, gate, w_dn_t, w, y_e, 0.0F);
                gpu_add_inplace(runtime, acc, y_e);
            }
        }
        return acc;
    }

    // General prefill path (N > 1): group by active expert on host, gather/run/unpermute/reduce 100% on GPU.
    std::vector<std::vector<size_t>> buckets(num_experts_);
    const size_t nk = n * k;
    for (size_t idx = 0; idx < nk; ++idx) {
        const int32_t eid = routing.topk_indices[idx];
        if (eid >= 0 && static_cast<size_t>(eid) < num_experts_) {
            buckets[static_cast<size_t>(eid)].push_back(idx);
        }
    }

    std::vector<int64_t> sorted_tok_ids;
    std::vector<float> sorted_weights;
    std::vector<int64_t> inv_perm_k_major(nk, 0);
    sorted_tok_ids.reserve(nk);
    sorted_weights.reserve(nk);

    struct ExpertSlice {
        size_t expert_id;
        size_t offset;
        size_t count;
    };
    std::vector<ExpertSlice> active_slices;
    for (size_t e = 0; e < num_experts_; ++e) {
        const auto &b = buckets[e];
        if (b.empty()) {
            continue;
        }
        const size_t offset = sorted_tok_ids.size();
        for (size_t pair_idx : b) {
            const size_t tok = pair_idx / k;
            const size_t slot = pair_idx % k;
            const size_t sorted_pos = sorted_tok_ids.size();
            sorted_tok_ids.push_back(static_cast<int64_t>(tok));
            sorted_weights.push_back(routing.topk_weights[pair_idx]);
            inv_perm_k_major[slot * n + tok] = static_cast<int64_t>(sorted_pos);
        }
        active_slices.push_back(ExpertSlice{e, offset, b.size()});
    }

    if (sorted_tok_ids.empty()) {
        return gpu_fill_shape(runtime, {n, hidden_size_}, 0.0, dtype_);
    }

    auto sorted_tok_ids_gpu = i64_host_to_tensor(runtime, sorted_tok_ids, {nk});
    auto sorted_weights_gpu = f32_host_to_tensor(runtime, sorted_weights, {nk, 1}, dtype_);
    auto inv_perm_gpu = i64_host_to_tensor(runtime, inv_perm_k_major, {nk});

    auto all_x = infinilm::runtime::Tensor::empty(runtime, {nk, hidden_size_}, dtype_);
    infinilm::execution::submit<infini::ops::Embedding>(
        runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
        sorted_tok_ids_gpu, hidden_states_2d,
        std::optional<int64_t>{}, std::optional<double>{}, 2.0, false, false, all_x);
    INFINILM_TRACE_OP(Embedding, all_x);

    auto all_y = infinilm::runtime::Tensor::empty(runtime, {nk, hidden_size_}, dtype_);
    for (const auto &slice : active_slices) {
        auto x_e = all_x->narrow({{0, slice.offset, slice.count}});
        auto y_e = all_y->narrow({{0, slice.offset, slice.count}});
        auto w_gu_t = gu_bank->narrow({{0, slice.expert_id, 1}})->squeeze(0)->permute({1, 0});
        auto gu = gpu_gemm(runtime, gemm_config_, x_e, w_gu_t, {slice.count, 2 * moe_intermediate_size_});
        infinilm::runtime::Tensor gate;
        infinilm::runtime::Tensor up;
        if (slice.count == 1) {
            auto gu2 = gu->view({2, moe_intermediate_size_});
            gate = gu2->narrow({{0, 0, 1}});
            up = gu2->narrow({{0, 1, 1}});
        } else {
            gate = gu->narrow({{1, 0, moe_intermediate_size_}})->contiguous(runtime);
            up = gu->narrow({{1, moe_intermediate_size_, moe_intermediate_size_}})->contiguous(runtime);
        }
        gpu_gelu_tanh_inplace(runtime, gate);
        gpu_mul_inplace(runtime, gate, up);
        auto w_dn_t = dn_bank->narrow({{0, slice.expert_id, 1}})->squeeze(0)->permute({1, 0});
        gpu_gemm_into(runtime, gemm_config_, gate, w_dn_t, 1.0F, y_e);
    }

    gpu_mul_inplace(runtime, all_y, sorted_weights_gpu);
    auto unperm = infinilm::runtime::Tensor::empty(runtime, {nk, hidden_size_}, dtype_);
    infinilm::execution::submit<infini::ops::Embedding>(
        runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
        inv_perm_gpu, all_y,
        std::optional<int64_t>{}, std::optional<double>{}, 2.0, false, false, unperm);
    INFINILM_TRACE_OP(Embedding, unperm);

    return gpu_gemm(runtime, gemm_config_, ones_k_, unperm->view({k, n * hidden_size_}), {1, n * hidden_size_})
        ->view({n, hidden_size_});
}

} // namespace infinilm::models::gemma4
