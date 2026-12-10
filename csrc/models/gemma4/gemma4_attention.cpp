#include "gemma4_attention.hpp"

#include "../../utils.hpp"
#include "execution/submit.hpp"
#include "gemma4_utils.hpp"
#include "runtime/custom_types.h"
#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"
#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinilm::models::gemma4 {

namespace {

using detail::run_labeled;
using infinilm::runtime::DataType;
using infinilm::runtime::Device;
using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

} // namespace

Gemma4RotaryCache::Gemma4RotaryCache(Runtime &runtime, size_t head_dim, size_t rotated_pairs,
                                     double theta, size_t max_seq_len, const DataType &dtype)
    : head_dim_(head_dim), device_(runtime.device()) {
    runtime.assertOwnerThread();
    if (head_dim % 2 != 0 || rotated_pairs == 0 || rotated_pairs > head_dim / 2) {
        throw std::invalid_argument("Gemma4 rotary geometry is invalid");
    }
    if (!std::isfinite(theta) || theta <= 0 || max_seq_len == 0) {
        throw std::invalid_argument("Gemma4 rotary table parameters are invalid");
    }
    const size_t embed_dim = head_dim / 2;
    std::vector<float> inv_freq(embed_dim, 0.0f);
    for (size_t j = 0; j < rotated_pairs; ++j) {
        inv_freq[j] = static_cast<float>(
            1.0 / std::pow(theta, 2.0 * static_cast<double>(j) / static_cast<double>(head_dim)));
    }

    std::vector<float> cos_values(max_seq_len * embed_dim);
    std::vector<float> sin_values(max_seq_len * embed_dim);
    for (size_t pos = 0; pos < max_seq_len; ++pos) {
        for (size_t j = 0; j < embed_dim; ++j) {
            const float angle = static_cast<float>(pos) * inv_freq[j];
            cos_values[pos * embed_dim + j] = std::cos(angle);
            sin_values[pos * embed_dim + j] = std::sin(angle);
        }
    }

    const auto cpu_device = Device(Device::Type::kCpu);
    if (device_.type() == Device::Type::kCpu) {
        sin_cache_ = Tensor::empty_parameter(runtime, {max_seq_len, embed_dim}, dtype);
        cos_cache_ = Tensor::empty_parameter(runtime, {max_seq_len, embed_dim}, dtype);
        upload(runtime, sin_cache_, sin_values, cpu_device, dtype, max_seq_len, embed_dim);
        upload(runtime, cos_cache_, cos_values, cpu_device, dtype, max_seq_len, embed_dim);
    } else {
        cos_sin_cache_ = Tensor::empty_parameter(runtime, {max_seq_len, head_dim}, dtype);
        std::vector<float> combined(max_seq_len * head_dim);
        for (size_t pos = 0; pos < max_seq_len; ++pos) {
            std::copy_n(cos_values.begin() + pos * embed_dim, embed_dim,
                        combined.begin() + pos * head_dim);
            std::copy_n(sin_values.begin() + pos * embed_dim, embed_dim,
                        combined.begin() + pos * head_dim + embed_dim);
        }
        upload(runtime, cos_sin_cache_, combined, cpu_device, dtype, max_seq_len, head_dim);
    }
    // The host staging vectors end here, so the creation copies must finish.
    runtime.syncStream();
}

Tensor Gemma4RotaryCache::apply(Runtime &runtime, const Tensor &x, const Tensor &positions) const {
    runtime.assertOwnerThread();
    const auto shape = x->shape();
    if (shape.size() != 3 || shape.back() % head_dim_ != 0) {
        throw std::invalid_argument("Gemma4 rotary expects [batch, seq, heads * head_dim]");
    }
    auto pos = positions;
    if (pos->shape().size() == 1) {
        pos = pos->view({1, shape[1]});
    }
    if (pos->shape().size() != 2 || pos->shape()[0] != shape[0] || pos->shape()[1] != shape[1]) {
        throw std::invalid_argument("Gemma4 rotary position_ids shape mismatch");
    }
    pos = pos->contiguous(runtime);

    if (cos_sin_cache_) {
        infinilm::execution::submit<infini::ops::RotaryEmbedding>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::RotaryEmbedding::DefaultConfig(runtime.device().type()), pos, x,
            std::optional<Tensor>{}, cos_sin_cache_, static_cast<int64_t>(head_dim_), true,
            int64_t{0}, false);
        INFINILM_TRACE_OP(RotaryEmbedding, x);
        return x;
    }

    const size_t heads = shape.back() / head_dim_;
    auto x4 = x->view({shape[0], shape[1], heads, head_dim_});
    auto out4 = Tensor::empty(runtime, x4->shape(), x4->dtype());
    out4->copy_from(runtime, x4);
    infinilm::execution::submit<infini::ops::SeparateTableRope>(
        runtime, infinilm::execution::RecordingPolicy::HostOnly,
        infini::ops::SeparateTableRope::DefaultConfig(runtime.device().type()), x4, pos, sin_cache_,
        cos_cache_, true, out4);
    INFINILM_TRACE_OP(RoPE, out4);
    return out4->view(shape);
}

void Gemma4RotaryCache::upload(Runtime &runtime, Tensor &destination, std::vector<float> &values,
                               const Device &cpu_device, const DataType &dtype, size_t rows,
                               size_t cols) {
    if (dtype == DataType::kFloat32) {
        auto host = Tensor::from_blob(values.data(), {rows, cols}, dtype, cpu_device);
        destination->copy_from(runtime, host);
    } else if (dtype == DataType::kBFloat16) {
        std::vector<bf16_t> converted(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            converted[i] = ::utils::cast<bf16_t, float>(values[i]);
        }
        auto host = Tensor::from_blob(converted.data(), {rows, cols}, dtype, cpu_device);
        destination->copy_from(runtime, host);
    } else if (dtype == DataType::kFloat16) {
        std::vector<fp16_t> converted(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            converted[i] = ::utils::cast<fp16_t, float>(values[i]);
        }
        auto host = Tensor::from_blob(converted.data(), {rows, cols}, dtype, cpu_device);
        destination->copy_from(runtime, host);
    } else {
        throw std::invalid_argument("Gemma4 rotary table dtype is unsupported");
    }
}

Gemma4Attention::Gemma4Attention(Runtime &runtime,
                                 const std::shared_ptr<config::ModelConfig> &config,
                                 size_t layer_idx, const engine::distributed::RankInfo &rank_info,
                                 backends::AttentionBackend attention_backend,
                                 std::shared_ptr<Gemma4RotaryCache> rope,
                                 const Gemma4LayerGeometry &geometry)
    : layer_idx_(layer_idx), geometry_(geometry), rope_(std::move(rope)) {
    const auto &dtype = config->get_dtype();
    const size_t hidden_size = config->get<size_t>("hidden_size");
    num_heads_ = config->get<size_t>("num_attention_heads");
    rms_norm_eps_ = config->get<double>("rms_norm_eps");
    auto quantization_method = config->get_quantization_method();
    const size_t q_dim = geometry.head_dim * num_heads_;
    const size_t kv_dim = geometry.head_dim * geometry.kv_heads;

    try {
        q_proj_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, hidden_size, q_dim, false, dtype);
        this->bind_child("q_proj", q_proj_);
        q_norm_ = std::make_shared<infinilm::layers::RMSNorm>(runtime, geometry.head_dim,
                                                              rms_norm_eps_, dtype);
        this->bind_child("q_norm", q_norm_);

        if (!geometry.kv_shared) {
            k_proj_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, hidden_size, kv_dim, false, dtype);
            this->bind_child("k_proj", k_proj_);
            v_proj_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, hidden_size, kv_dim, false, dtype);
            this->bind_child("v_proj", v_proj_);
            k_norm_ = std::make_shared<infinilm::layers::RMSNorm>(
                runtime, geometry.head_dim, rms_norm_eps_, dtype);
            this->bind_child("k_norm", k_norm_);
            // The checkpoint has no v_norm scale; RMSNorm without a scale is
            // RmsNorm with an all-ones weight. Derived, never loaded.
            auto ones = Tensor::empty_parameter(runtime, {geometry.head_dim}, dtype);
            infinilm::execution::submit<infini::ops::Fill>(
                runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()), ones, 1.0,
                ones);
            v_norm_ones_ = ones;
        }

        o_proj_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, q_dim, hidden_size, false, dtype);
        this->bind_child("o_proj", o_proj_);

        infinilm::layers::attention::init_kv_cache_quant_params(
            runtime,
            [this](const std::string &name, infinilm::weights::Weight weight) {
                this->bind_weight(name, std::move(weight));
            },
            kv_cache_k_scale_, kv_cache_v_scale_, config->get_kv_quant_scheme());

        // Gemma4 alternates local (sliding) and global (full) attention; the
        // reference implementation bounds every sliding layer to
        // `sliding_window` previous tokens instead of the whole prefix.
        std::vector<int64_t> window{-1, -1};
        if (!geometry.full_attention) {
            const size_t sliding_window = config->get_or<size_t>({"sliding_window"}, 0);
            if (sliding_window > 0) {
                if (config->get_kv_quant_scheme() != infinilm::quantization::KVQuantAlgo::NONE) {
                    throw std::invalid_argument(
                        "Gemma4 sliding attention requires KVQuantAlgo::NONE");
                }
                window = {static_cast<int64_t>(sliding_window), 0};
            }
        }

        // The reference keeps `scaling = 1.0` for Gemma4 text attention.
        attn_ = std::make_shared<infinilm::layers::attention::AttentionLayer>(
            num_heads_, geometry.head_dim, 1.0f, geometry.kv_heads, layer_idx_,
            kv_cache_k_scale_, kv_cache_v_scale_, attention_backend,
            config->get_kv_quant_scheme(), window);
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

Gemma4Attention::Result Gemma4Attention::forward(const Tensor &positions,
                                                 const Tensor &hidden_states,
                                                 global_state::ForwardContext &forward_context,
                                                 const Result *shared) const {
    auto &runtime = forward_context.require_runtime();
    auto input = hidden_states;
    const auto shape = hidden_states->shape();
    if (shape.size() != 3) {
        throw std::invalid_argument("Gemma4 attention expects [batch, seq, hidden]");
    }
    const size_t batch = shape[0];
    const size_t seq = shape[1];
    const size_t q_dim = num_heads_ * geometry_.head_dim;
    const size_t kv_dim = geometry_.kv_heads * geometry_.head_dim;

    auto q_flat = run_labeled("attn.query", [&]() {
        auto q = q_proj_->forward(runtime, input);
        // Row RMSNorm kernels take 2D/3D inputs, so fold (seq, heads)
        // together: normalizing over the trailing head_dim is
        // layout-equivalent.
        auto q_normed = q_norm_->forward(runtime, q->view({batch, seq * num_heads_, geometry_.head_dim}));
        return rope_->apply(runtime, q_normed->view({batch, seq, q_dim}), positions);
    });

    Tensor key;
    Tensor value;
    if (shared != nullptr) {
        key = shared->key;
        value = shared->value;
    } else {
        run_labeled("attn.kv", [&]() {
            auto k = k_proj_->forward(runtime, input);
            auto k_normed = k_norm_->forward(
                runtime, k->view({batch, seq * geometry_.kv_heads, geometry_.head_dim}));
            key = rope_->apply(runtime, k_normed->view({batch, seq, kv_dim}), positions)
                      ->view({batch, seq, geometry_.kv_heads, geometry_.head_dim});
            auto v = v_proj_->forward(runtime, input);
            auto v_view = v->view({batch, seq * geometry_.kv_heads, geometry_.head_dim});
            auto v_normed = Tensor::empty(runtime, v_view->shape(), v_view->dtype());
            infinilm::execution::submit<infini::ops::RmsNorm>(
                runtime, infini::ops::RmsNorm::DefaultConfig(runtime.device().type()), v_view,
                v_norm_ones_, static_cast<float>(rms_norm_eps_), v_normed);
            INFINILM_TRACE_OP(RmsNorm, v_normed);
            value = v_normed->view({batch, seq, geometry_.kv_heads, geometry_.head_dim});
            return 0;
        });
    }

    auto q_view = q_flat->view({batch, seq, num_heads_, geometry_.head_dim});
    auto key_view = key;
    auto value_view = value;
    auto output = run_labeled("attn.core", [&]() {
        auto attn_output = attn_->forward(q_view, key_view, value_view, forward_context);
        return o_proj_->forward(runtime, attn_output);
    });
    return {output, key, value};
}

} // namespace infinilm::models::gemma4
