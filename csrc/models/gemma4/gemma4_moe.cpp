#include "gemma4_moe.hpp"

#include "../../execution/optional_fusion.hpp"
#include "../../execution/submit.hpp"
#include "../../utils.hpp"
#include "gemma4_ops.hpp"
#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinilm::models::gemma4 {
namespace {

bool uses_device_experts(infinilm::runtime::Device::Type device) {
    using Type = infinilm::runtime::Device::Type;
    return device == Type::kMetax || device == Type::kMars;
}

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

#if defined(INFINI_OPS_BASE_CAST_H_)
void gpu_cast_into(infinilm::runtime::Runtime &runtime,
                   const infinilm::runtime::Tensor &src,
                   const infinilm::runtime::Tensor &dst) {
    infinilm::execution::submit<infini::ops::Cast>(
        runtime, infini::ops::Cast::DefaultConfig(runtime.device().type()), src, dst);
}
#endif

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

void gpu_gelu_tanh_mul_inplace(infinilm::runtime::Runtime &runtime,
                               infinilm::runtime::Tensor &gate,
                               const infinilm::runtime::Tensor &up) {
#if defined(INFINI_OPS_BASE_GELU_TANH_MUL_H_)
    const auto dev_type = runtime.device().type();
    if (infinilm::execution::has_cpu_or_cuda_fusion<infini::ops::GeluTanhMul>(dev_type)) {
        infinilm::execution::submit<infini::ops::GeluTanhMul>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::GeluTanhMul::DefaultConfig(dev_type),
            gate, up, gate);
        INFINILM_TRACE_OP(GeluTanhMul, gate);
        return;
    }
#endif
    gpu_gelu_tanh_inplace(runtime, gate);
    gpu_mul_inplace(runtime, gate, up);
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
    if (uses_device_experts(runtime.device().type())) {
        if (dtype_ != infinilm::runtime::DataType::kBFloat16) {
            throw std::runtime_error("Gemma 4 device experts require BF16 on MetaX and Mars.");
        }
        require_provider<infini::ops::RoutedExperts>(runtime, "RoutedExperts");
        require_provider<infini::ops::Cast>(runtime, "Cast");
    }
    proj_ = this->bind_child(
        "proj",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, hidden_size_, num_experts_, false, dtype_));
    scale_ = infinilm::weights::Weight(runtime, {hidden_size_}, dtype_);
    per_expert_scale_ = infinilm::weights::Weight(runtime, {num_experts_}, dtype_);
    this->bind_weight("scale", scale_);
    this->bind_weight("per_expert_scale", per_expert_scale_);

    norm_ones_ = gpu_fill_shape(runtime, {hidden_size_}, 1.0, dtype_);
}

void Gemma4TextRouter::process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool) {
    if (per_expert_scale_.tensor()) {
        if (uses_device_experts(runtime.device().type())) {
            auto weights = per_expert_scale_.tensor();
            auto fp32 = infinilm::runtime::Tensor::empty_parameter(
                runtime, weights->shape(), infinilm::runtime::DataType::kFloat32);
            submit_required<infini::ops::Cast>(runtime, "Cast", weights, fp32);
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
                                             const infinilm::runtime::Tensor &hidden_states_2d,
                                             const infinilm::runtime::Tensor &expert_weight,
                                             infinilm::runtime::Tensor &expert_input) const {
    ASSERT(hidden_states_2d->ndim() == 2);
    const size_t ntokens = hidden_states_2d->size(0);
    if (ntokens == 0) {
        return {};
    }

    using Tensor = infinilm::runtime::Tensor;
    using DType = infinilm::runtime::DataType;
    const auto device = runtime.device().type();
    Tensor h;
    expert_input = {};
#if defined(INFINI_OPS_BASE_FUSED_ROUTER_EXPERT_NORM_H_)
    if (device_decode_fusions(device, ntokens) && expert_weight && scale_.tensor()
        && !infini::ops::FusedRouterExpertNorm::active_implementation_indices(device).empty()) {
        h = Tensor::empty(runtime, hidden_states_2d->shape(), dtype_);
        expert_input = Tensor::empty(runtime, hidden_states_2d->shape(), dtype_);
        submit_required<infini::ops::FusedRouterExpertNorm>(
            runtime, "FusedRouterExpertNorm", hidden_states_2d, scale_.tensor(), expert_weight,
            static_cast<float>(rms_norm_eps_), static_cast<float>(scalar_root_size_), h, expert_input);
        INFINILM_TRACE_OP(FusedRouterExpertNorm, h);
    }
#else
    (void)expert_weight;
#endif
    if (!h) {
        h = gpu_rmsnorm_unscaled(runtime, hidden_states_2d, norm_ones_, rms_norm_eps_);
        if (scale_.tensor()) {
            gpu_mul_inplace(runtime, h, scale_.tensor()->view({1, hidden_size_}));
        }
        // Match HF's two rounding boundaries. Pre-scaling the learned weight
        // changes top-k choices. Some device Mul implementations narrow alpha.
        if (uses_device_experts(device)) {
            auto fp32 = Tensor::empty(runtime, h->shape(), DType::kFloat32);
            submit_required<infini::ops::Cast>(runtime, "Cast", h, fp32);
            submit_required<infini::ops::Mul>(runtime, "Mul", fp32, scalar_root_size_, fp32);
            submit_required<infini::ops::Cast>(runtime, "Cast", fp32, h);
        } else {
            h = gpu_mul_scalar(runtime, h, scalar_root_size_);
        }
    }
    auto logits = proj_->forward(runtime, h);

    // Two dense halves let each operator write its own rows. Keep the two
    // owning buffers alive through the last use of the returned views.
    const bool pack = uses_device_experts(device) && top_k_experts_ == 8 && num_experts_ == 128 && per_expert_scale_f32_;
    const auto rows = pack ? 2 * ntokens : ntokens;
    auto fbuf = Tensor::empty(runtime, {rows, top_k_experts_}, DType::kFloat32);
    auto ibuf = Tensor::empty(runtime, {rows, top_k_experts_}, DType::kInt32);
    auto scores = pack ? fbuf->narrow({{0, 0, ntokens}}) : fbuf;
    auto indices = pack ? ibuf->narrow({{0, 0, ntokens}}) : ibuf;
    auto scratch = pack ? ibuf->narrow({{0, ntokens, ntokens}})
                        : Tensor::empty(runtime, {ntokens, top_k_experts_}, DType::kInt32);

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
        auto gathered_scale = pack ? fbuf->narrow({{0, ntokens, ntokens}})->view({nk, 1})
                                   : Tensor::empty(runtime, {nk, 1}, DType::kFloat32);
        infinilm::execution::submit<infini::ops::Embedding>(
            runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
            indices->view({nk}), per_expert_scale_f32_, gathered_scale);
        INFINILM_TRACE_OP(Embedding, gathered_scale);
        gpu_mul_inplace(runtime, scores, gathered_scale->view({ntokens, top_k_experts_}));
    }
    Gemma4RouterOutput out;
    out.num_tokens = ntokens;
    out.top_k = top_k_experts_;
    if (uses_device_experts(device)) {
        out.device_scores = scores;
        out.device_ids = indices;
        return out;
    }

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
                                     const infinilm::engine::distributed::RankInfo &rank,
                                     const infinilm::runtime::Tensor &expert_map)
    : num_experts_(cfg.num_experts),
      hidden_size_(cfg.hidden_size),
      moe_intermediate_size_(cfg.moe_intermediate_size),
      top_k_experts_(cfg.top_k_experts),
      dtype_(cfg.dtype),
      tp_comm_(rank.tp_size > 1 ? rank.comm : nullptr),
      expert_map_(expert_map) {
    const bool split_width = tp_comm_ && !expert_map_;
    const bool invalid_shard = rank.tp_size > 1
                            && (!tp_comm_ || !uses_device_experts(runtime.device().type())
                                || (expert_map_ && (expert_map_->numel() != num_experts_ || num_experts_ % rank.tp_size != 0))
                                || (split_width && (moe_intermediate_size_ == 0 || moe_intermediate_size_ % rank.tp_size != 0)));
    if (rank.tp_size < 1 || rank.tp_rank < 0 || rank.tp_rank >= rank.tp_size
        || (rank.tp_size == 1 && expert_map_) || invalid_shard) {
        throw std::invalid_argument("Gemma4 expert placement does not match the local rank.");
    }
    const size_t width = moe_intermediate_size_;
    if (split_width) {
        // TP takes the same inner range of gate, up and down on every expert.
        gate_up_proj_ = infinilm::weights::Weight(
            runtime, {num_experts_, 2, width, hidden_size_}, dtype_, 2, rank.tp_rank, rank.tp_size);
        moe_intermediate_size_ /= rank.tp_size;
    } else {
        // EP keeps the checkpoint layout and assigns whole experts along axis 0.
        gate_up_proj_ = infinilm::weights::Weight(
            runtime, {num_experts_, 2 * width, hidden_size_}, dtype_, 0, rank.tp_rank, rank.tp_size);
    }
    down_proj_ = infinilm::weights::Weight(
        runtime, {num_experts_, hidden_size_, width}, dtype_, split_width ? 2 : 0, rank.tp_rank, rank.tp_size);
    this->bind_weight("gate_up_proj", gate_up_proj_);
    this->bind_weight("down_proj", down_proj_);

    if (uses_device_experts(runtime.device().type())) {
        return;
    }
    ones_k_ = gpu_fill_shape(runtime, {1, top_k_experts_}, 1.0, dtype_);
    const auto selected_gemm = infini::ops::Gemm::DefaultConfig(runtime.device().type());
    gemm_config_.set_implementation_index(selected_gemm.implementation_index());
}

bool Gemma4TextExperts::can_pair_decode(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &input) const {
    return tp_comm_ && input && input->numel() == hidden_size_ && input->dtype() == infinilm::runtime::DataType::kBFloat16
        && !runtime.isGraphRecording() && device_decode_fusions(runtime.device().type(), 1);
}

infinilm::runtime::Tensor Gemma4TextExperts::forward(infinilm::runtime::Runtime &runtime,
                                                     const infinilm::runtime::Tensor &hidden_states_2d,
                                                     const Gemma4RouterOutput &routing,
                                                     infinilm::runtime::Tensor *shared_partial) const {
    const size_t n = routing.num_tokens;
    if (shared_partial && (n != 1 || !can_pair_decode(runtime, *shared_partial) || !(*shared_partial)->is_contiguous() || (*shared_partial)->device() != runtime.device())) {
        throw std::invalid_argument("Gemma4 paired reduction requires a local single-token shared projection.");
    }
    const size_t k = routing.top_k;
    if (!hidden_states_2d || hidden_states_2d->ndim() != 2 || n != hidden_states_2d->size(0)) {
        throw std::invalid_argument("Gemma4 routing does not match the hidden-state batch.");
    }
    if (n == 0) {
        return hidden_states_2d;
    }

    auto gu_bank = gate_up_proj_.tensor();
    if (tp_comm_ && !expert_map_) {
        gu_bank = gu_bank->view({num_experts_, 2 * moe_intermediate_size_, hidden_size_});
    }
    auto dn_bank = down_proj_.tensor();

    if (uses_device_experts(runtime.device().type())) {
        if (!routing.device_ids || !routing.device_scores || k != top_k_experts_) {
            throw std::invalid_argument("Gemma4 requires complete device routing for each token.");
        }
        // Preserve the unsharded top-k accumulator until after the reduction.
        const bool reduce_fp32 = tp_comm_ && (expert_map_ ? has_fp32_expert_partials<infini::ops::RoutedExperts> : has_fp32_width_partials<infini::ops::RoutedExperts>);
        const size_t rows = shared_partial ? 2 : n;
        auto sums = infinilm::runtime::Tensor::empty(
            runtime, {rows, hidden_size_}, reduce_fp32 ? infinilm::runtime::DataType::kFloat32 : dtype_);
        if (shared_partial) {
            // The shared projection is already BF16. Widening it is exact,
            // so the expert branch keeps its FP32 accumulation across ranks.
            auto shared = sums->narrow({{0, 0, 1}});
            auto local = (*shared_partial)->view({1, hidden_size_});
            if (reduce_fp32) {
                submit_required<infini::ops::Cast>(runtime, "Cast", local, shared);
            } else {
                shared->copy_from(runtime, local);
            }
        }
        auto output = shared_partial ? sums->narrow({{0, 1, 1}}) : sums;
        if constexpr (has_expert_map<infini::ops::RoutedExperts>()) {
            const std::optional<infinilm::runtime::Tensor> map = expert_map_
                                                                   ? std::optional<infinilm::runtime::Tensor>{expert_map_}
                                                                   : std::nullopt;
            submit_required<infini::ops::RoutedExperts>(
                runtime, "RoutedExperts", hidden_states_2d, gu_bank, dn_bank,
                routing.device_scores, routing.device_ids, map, std::string("gelu_tanh"), output);
        } else {
            submit_required<infini::ops::RoutedExperts>(
                runtime, "RoutedExperts", hidden_states_2d, gu_bank, dn_bank,
                routing.device_scores, routing.device_ids, std::string("gelu_tanh"), output);
        }
        INFINILM_TRACE_OP(RoutedExperts, output);
        if (tp_comm_) {
            // Combine complete experts or partial widths once before the output RMSNorm.
            infinilm::engine::distributed::allreduce_(runtime, sums, sums, infinicclSum, tp_comm_);
            if (reduce_fp32) {
                auto rounded = infinilm::runtime::Tensor::empty(runtime, {rows, hidden_size_}, dtype_);
                submit_required<infini::ops::Cast>(runtime, "Cast", sums, rounded);
                sums = rounded;
            }
        }
        if (shared_partial) {
            *shared_partial = sums->narrow({{0, 0, 1}})->view((*shared_partial)->shape());
            return sums->narrow({{0, 1, 1}});
        }
        return sums;
    }

    if (k == 0 || k > num_experts_ || routing.topk_indices.size() != n * k
        || routing.topk_weights.size() != n * k
        || std::any_of(routing.topk_indices.begin(), routing.topk_indices.end(),
                       [this](int32_t e) { return e < 0 || static_cast<size_t>(e) >= num_experts_; })) {
        throw std::invalid_argument("Gemma4 expert routing is incomplete or outside the expert bank");
    }

    // The device-dispatched provider above owns its reduction. In the grouped
    // fallback, match Transformers grouped_mm's projection -> FP32 weighting
    // and reduction in top-k order -> cast once. Keep minimal SDKs usable.
#if defined(INFINI_OPS_BASE_CAST_H_)
    const bool fp32_reduce = dtype_ != infinilm::runtime::DataType::kFloat32
                          && infinilm::execution::has_cpu_or_cuda_fusion<infini::ops::Cast>(runtime.device().type());
#else
    constexpr bool fp32_reduce = false;
#endif

    // Decode fast path (N == 1): no gather/unpermute overhead, single reusable buffer y_e + in-place add.
    if (n == 1) {
        auto acc = infinilm::runtime::Tensor::empty(runtime, {1, hidden_size_}, dtype_);
        auto y_e = infinilm::runtime::Tensor::empty(runtime, {1, hidden_size_}, dtype_);
#if defined(INFINI_OPS_BASE_CAST_H_)
        infinilm::runtime::Tensor sum, weighted;
        if (fp32_reduce) {
            sum = infinilm::runtime::Tensor::empty(runtime, acc->shape(), infinilm::runtime::DataType::kFloat32);
            weighted = infinilm::runtime::Tensor::empty(runtime, acc->shape(), sum->dtype());
        }
#endif
        for (size_t slot = 0; slot < k; ++slot) {
            const size_t e = static_cast<size_t>(routing.topk_indices[slot]);
            const float w = routing.topk_weights[slot];
            auto w_gu_t = gu_bank->narrow({{0, e, 1}})->squeeze(0)->permute({1, 0});
            auto gu = gpu_gemm(runtime, gemm_config_, hidden_states_2d, w_gu_t, {1, 2 * moe_intermediate_size_});
            auto gu2 = gu->view({2, moe_intermediate_size_});
            auto gate = gu2->narrow({{0, 0, 1}});
            auto up = gu2->narrow({{0, 1, 1}});
            gpu_gelu_tanh_mul_inplace(runtime, gate, up);
            auto w_dn_t = dn_bank->narrow({{0, e, 1}})->squeeze(0)->permute({1, 0});
#if defined(INFINI_OPS_BASE_CAST_H_)
            if (fp32_reduce) {
                gpu_gemm_into(runtime, gemm_config_, gate, w_dn_t, 1.0F, y_e);
                auto &dst = slot == 0 ? sum : weighted;
                gpu_cast_into(runtime, y_e, dst);
                infinilm::execution::submit<infini::ops::Mul>(
                    runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
                    dst, static_cast<double>(w), dst);
                if (slot != 0) {
                    gpu_add_inplace(runtime, sum, dst);
                }
                continue;
            }
#endif
            if (slot == 0) {
                gpu_gemm_into(runtime, gemm_config_, gate, w_dn_t, w, acc, 0.0F);
            } else {
                gpu_gemm_into(runtime, gemm_config_, gate, w_dn_t, w, y_e, 0.0F);
                gpu_add_inplace(runtime, acc, y_e);
            }
        }
#if defined(INFINI_OPS_BASE_CAST_H_)
        if (fp32_reduce) {
            gpu_cast_into(runtime, sum, acc);
        }
#endif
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
    sorted_weights.resize(nk);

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
            sorted_weights[fp32_reduce ? slot * n + tok : sorted_pos] = routing.topk_weights[pair_idx];
            inv_perm_k_major[slot * n + tok] = static_cast<int64_t>(sorted_pos);
        }
        active_slices.push_back(ExpertSlice{e, offset, b.size()});
    }

    if (sorted_tok_ids.empty()) {
        return gpu_fill_shape(runtime, {n, hidden_size_}, 0.0, dtype_);
    }

    auto sorted_tok_ids_gpu = i64_host_to_tensor(runtime, sorted_tok_ids, {nk});
    auto sorted_weights_gpu = f32_host_to_tensor(
        runtime, sorted_weights, {nk, 1}, fp32_reduce ? infinilm::runtime::DataType::kFloat32 : dtype_);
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
        gpu_gelu_tanh_mul_inplace(runtime, gate, up);
        auto w_dn_t = dn_bank->narrow({{0, slice.expert_id, 1}})->squeeze(0)->permute({1, 0});
        gpu_gemm_into(runtime, gemm_config_, gate, w_dn_t, 1.0F, y_e);
    }

#if defined(INFINI_OPS_BASE_CAST_H_)
    if (fp32_reduce) {
        // Keep two [N,H] FP32 buffers instead of materializing [K,N,H].
        auto tmp = infinilm::runtime::Tensor::empty(runtime, {n, hidden_size_}, dtype_);
        auto sum = infinilm::runtime::Tensor::empty(runtime, tmp->shape(), infinilm::runtime::DataType::kFloat32);
        auto weighted = infinilm::runtime::Tensor::empty(runtime, tmp->shape(), sum->dtype());
        for (size_t slot = 0; slot < k; ++slot) {
            auto ids = inv_perm_gpu->narrow({{0, slot * n, n}});
            auto weights = sorted_weights_gpu->narrow({{0, slot * n, n}});
            infinilm::execution::submit<infini::ops::Embedding>(
                runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
                ids, all_y, std::optional<int64_t>{}, std::optional<double>{}, 2.0, false, false, tmp);
            auto &dst = slot == 0 ? sum : weighted;
            gpu_cast_into(runtime, tmp, dst);
            gpu_mul_inplace(runtime, dst, weights);
            if (slot != 0) {
                gpu_add_inplace(runtime, sum, dst);
            }
        }
        gpu_cast_into(runtime, sum, tmp);
        return tmp;
    }
#endif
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
