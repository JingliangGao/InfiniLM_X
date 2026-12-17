#include "gemma4_moe.hpp"

#include "../../engine/distributed/communication_group.hpp"
#include "../../utils.hpp"
#include "gemma4_ops.hpp"
#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"
#include <cmath>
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

void gpu_mul_inplace(infinilm::runtime::Runtime &runtime,
                     infinilm::runtime::Tensor &a,
                     const infinilm::runtime::Tensor &b) {
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        a, b, a);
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

} // namespace

Gemma4TextRouter::Gemma4TextRouter(infinilm::runtime::Runtime &runtime,
                                   const Gemma4TextConfigData &cfg)
    : hidden_size_(cfg.hidden_size),
      num_experts_(cfg.num_experts),
      top_k_experts_(cfg.top_k_experts),
      rms_norm_eps_(cfg.rms_norm_eps),
      scalar_root_size_(1.0 / std::sqrt(static_cast<double>(cfg.hidden_size))),
      dtype_(cfg.dtype) {
    const auto backend = runtime.device().type();
    if ((backend != infinilm::runtime::Device::Type::kMetax && backend != infinilm::runtime::Device::Type::kMars) || dtype_ != infinilm::runtime::DataType::kBFloat16) {
        throw std::runtime_error("Gemma 4 MoE requires BF16 on MetaX or Mars.");
    }
    require_provider<infini::ops::RoutedExperts>(runtime, "RoutedExperts");
    require_provider<infini::ops::Cast>(runtime, "Cast");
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
    if (scale_.tensor()) {
        scaled_scale_ = gpu_mul_scalar(runtime, scale_.tensor(), scalar_root_size_);
    }
    if (per_expert_scale_.tensor()) {
        const auto weights = per_expert_scale_.tensor();
        auto fp32 = infinilm::runtime::Tensor::empty_parameter(runtime, weights->shape(), infinilm::runtime::DataType::kFloat32);
        infinilm::execution::submit<infini::ops::Cast>(
            runtime, infini::ops::Cast::DefaultConfig(runtime.device().type()), weights, fp32);
        per_expert_scale_f32_ = fp32->view({num_experts_, 1});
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
    out.device_scores = scores;
    out.device_ids = indices;
    return out;
}

// Older operator builds only support the unsharded call. Never silently run
// that contract with a partial expert bank.
template <class Op>
constexpr bool has_expert_map() {
    using T = infini::ops::Tensor;
    if constexpr (has_public_op<Op>) {
        return std::is_invocable_v<const Op &, T, T, T, T, T, std::optional<T>, std::string, T>;
    }
    return false;
}

Gemma4TextExperts::Gemma4TextExperts(infinilm::runtime::Runtime &runtime,
                                     const Gemma4TextConfigData &cfg,
                                     const infinilm::engine::distributed::RankInfo &rank, const infinilm::layers::moe::EPConfig &ep)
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
    const bool use_ep = ep.backend == infinilm::layers::moe::EPBackend::LocalAllReduce;
    const size_t shard_axis = use_ep ? 0 : 2;
    moe_intermediate_size_ = use_ep ? width : width / rank.tp_size;
    if (use_ep) {
        if (!has_expert_map<infini::ops::RoutedExperts>()) {
            throw std::runtime_error("Gemma4 EP requires RoutedExperts with expert_map support.");
        }
        const auto placement = infinilm::layers::moe::make_expert_placement(ep, cfg.num_experts);
        num_experts_ = placement.local_num_experts;
        // The map is fixed placement metadata. Only the device sees token IDs.
        std::vector<int32_t> map(cfg.num_experts, -1);
        for (size_t id = placement.local_expert_start; id < placement.local_expert_end; ++id) {
            map[id] = static_cast<int32_t>(placement.global_to_local(id));
        }
        expert_map_ = infinilm::runtime::Tensor::empty_parameter(
            runtime, {cfg.num_experts}, infinilm::runtime::DataType::kInt32);
        runtime.memcpyH2D(expert_map_->data(), map.data(), map.size() * sizeof(int32_t), false);
    }
    // The loader always presents [E, 2, I, H] for multi-rank gate/up.
    // EP shards whole experts. TP keeps paired rows of both projections.
    if (rank.tp_size == 1) {
        gate_up_proj_ = infinilm::weights::Weight(runtime, {cfg.num_experts, 2 * width, hidden_size_}, dtype_);
    } else {
        gate_up_proj_ = infinilm::weights::Weight(
            runtime, {cfg.num_experts, 2, width, hidden_size_}, dtype_, shard_axis, rank.tp_rank, rank.tp_size);
    }
    down_proj_ = infinilm::weights::Weight(
        runtime, {cfg.num_experts, hidden_size_, width}, dtype_, shard_axis, rank.tp_rank, rank.tp_size);
    this->bind_weight("gate_up_proj", gate_up_proj_);
    this->bind_weight("down_proj", down_proj_);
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
    if (n == 0) {
        return hidden_states_2d;
    }

    auto gu_bank = gate_up_proj_.tensor();
    if (tp_comm_) {
        gu_bank = gu_bank->view({num_experts_, 2 * moe_intermediate_size_, hidden_size_});
    }
    auto dn_bank = down_proj_.tensor();

    using Tensor = infinilm::runtime::Tensor;
    if (!output) {
        output = Tensor::empty(runtime, {n, hidden_size_}, dtype_);
    }
    if constexpr (has_expert_map<infini::ops::RoutedExperts>()) {
        const std::optional<Tensor> map = expert_map_ ? std::optional<Tensor>{expert_map_} : std::nullopt;
        submit_required<infini::ops::RoutedExperts>(
            runtime, "RoutedExperts", hidden_states_2d, gu_bank, dn_bank,
            routing.device_scores, routing.device_ids, map, std::string("gelu_tanh"), output);
    } else {
        submit_required<infini::ops::RoutedExperts>(
            runtime, "RoutedExperts", hidden_states_2d, gu_bank, dn_bank,
            routing.device_scores, routing.device_ids, std::string("gelu_tanh"), output);
    }
    INFINILM_TRACE_OP(RoutedExperts, output);
    return output;
}

} // namespace infinilm::models::gemma4
