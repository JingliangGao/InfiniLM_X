#include "gemma4_attention.hpp"

#include "../../execution/optional_fusion.hpp"
#include "../../execution/paged_cache_checks.hpp"
#include "../../execution/submit.hpp"
#include "../../utils.hpp"
#include "../models_registry.hpp"
#include "gemma4_ops.hpp"
#include "gemma4_precision.hpp"
#include "gemma4_segmented_decode.hpp"
#include "runtime/custom_types.h"
#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"
#include <algorithm>
#include <base/flash_attn_with_kvcache.h>
#include <base/reshape_and_cache_flash.h>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinilm::models::gemma4 {
namespace {

// Static graph preparation validates a single physical cache row. Expose its
// [1,H,S,D] storage as a strided [1,S,H,D] page without copying or rotating it.
void submit_decode_kv(infinilm::runtime::Runtime &runtime,
                      const infinilm::runtime::Tensor &key,
                      const infinilm::runtime::Tensor &value,
                      const infinilm::runtime::Tensor &slots,
                      const infinilm::runtime::Tensor &k_cache,
                      const infinilm::runtime::Tensor &v_cache) {
    using infinilm::runtime::DataType;
    if (!slots || slots->ndim() != 1 || slots->size(0) != 1
        || slots->dtype() != DataType::kInt64 || !slots->is_contiguous()) {
        throw std::invalid_argument("Gemma4 decode requires one contiguous int64 KV slot");
    }
    auto kc = k_cache->permute({0, 2, 1, 3});
    auto vc = v_cache->permute({0, 2, 1, 3});
    auto k = key->squeeze(1);
    auto v = value->squeeze(1);
    const auto config = infinilm::execution::paged_cache_checks::validate(runtime, kc, vc, k, v, slots);
    // Same unused scale descriptors as StaticAttention in unquantized auto mode.
    const infini::ops::Tensor scale{nullptr, {1}, DataType::kFloat32, runtime.device()};
    infinilm::execution::submit<infini::ops::ReshapeAndCacheFlash>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly, config.value(),
        k, v, slots, scale, scale, std::string{"auto"}, kc, vc);
    INFINILM_TRACE_OP(PagedCaching, kc);
}

size_t read_sequence_length(infinilm::runtime::Runtime &runtime,
                            const std::optional<size_t> &snapshot,
                            const std::optional<infinilm::runtime::Tensor> &lengths) {
    if (snapshot.has_value()) {
        return snapshot.value();
    }
    if (!lengths.has_value()) {
        throw std::invalid_argument("Gemma4Attention requires sequence lengths metadata");
    }
    const auto &tensor = lengths.value();
    if (tensor->dtype() != infinilm::runtime::DataType::kInt32 || tensor->numel() == 0) {
        throw std::invalid_argument("Gemma4Attention requires nonempty int32 sequence lengths");
    }
    int32_t value = 0;
    if (tensor->device().type() == infinilm::runtime::Device::Type::kCpu) {
        std::memcpy(&value, tensor->data(), sizeof(value));
    } else if (tensor->device() == runtime.device()) {
        runtime.memcpyD2H(&value, tensor->data(), sizeof(value));
    } else {
        throw std::invalid_argument("Gemma4Attention sequence lengths belong to another device");
    }
    if (value < 0) {
        throw std::invalid_argument("Gemma4Attention sequence length must be nonnegative");
    }
    return static_cast<size_t>(value);
}

infinilm::runtime::Tensor make_ones_tensor(infinilm::runtime::Runtime &runtime,
                                           size_t len,
                                           infinilm::runtime::DataType dtype) {
    auto t = infinilm::runtime::Tensor::empty(runtime, {len}, dtype);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
        t, 1.0, t);
    return t;
}

} // namespace

Gemma4RotaryCache::Gemma4RotaryCache(infinilm::runtime::Runtime &runtime,
                                     size_t head_dim,
                                     size_t max_seq_len,
                                     double theta,
                                     const std::string &rope_type,
                                     double partial_rotary_factor,
                                     double factor,
                                     infinilm::runtime::DataType dtype)
    : head_dim_(head_dim),
      max_seq_len_(max_seq_len),
      dtype_(dtype),
      rope_config_(infini::ops::RotaryEmbedding::DefaultConfig(runtime.device().type())) {
    runtime.assertOwnerThread();
    if (head_dim_ == 0 || head_dim_ % 2 != 0 || max_seq_len_ == 0) {
        throw std::invalid_argument("Gemma4RotaryCache requires positive even head_dim and positive max_seq_len");
    }
#if defined(INFINI_OPS_ROTARY_EMBEDDING_EAGER_INDEX)
    // The unfused path rounds both products like the fused cache writer.
    using Type = infinilm::runtime::Device::Type;
    const auto device = runtime.device().type();
    if ((device == Type::kMars || device == Type::kMetax) && dtype_ == infinilm::runtime::DataType::kBFloat16) {
        const auto indices = infini::ops::RotaryEmbedding::active_implementation_indices(device);
        if (std::find(indices.begin(), indices.end(), INFINI_OPS_ROTARY_EMBEDDING_EAGER_INDEX) != indices.end()) {
            rope_config_.set_implementation_index(INFINI_OPS_ROTARY_EMBEDDING_EAGER_INDEX);
        }
    }
#endif
    const size_t half_dim = head_dim_ / 2;
    std::vector<float> inv_freq(half_dim, 0.0f);

    size_t active_angles = half_dim;
    if (rope_type == "proportional") {
        active_angles = static_cast<size_t>(
            partial_rotary_factor * static_cast<double>(head_dim_) / 2.0);
        active_angles = std::min(active_angles, half_dim);
    }
    for (size_t j = 0; j < active_angles; ++j) {
        const float exponent = 2.0f * static_cast<float>(j) / static_cast<float>(head_dim_);
        inv_freq[j] = (1.0f / std::pow(static_cast<float>(theta), exponent)) / static_cast<float>(factor);
    }

    const size_t total = max_seq_len_ * head_dim_;
    auto build_and_upload = [&](auto dummy_tag) {
        using ElemT = decltype(dummy_tag);
        std::vector<ElemT> packed(total);
        for (size_t pos = 0; pos < max_seq_len_; ++pos) {
            const float fpos = static_cast<float>(pos);
            ElemT *cos_row = packed.data() + pos * head_dim_;
            ElemT *sin_row = cos_row + half_dim;
            for (size_t j = 0; j < half_dim; ++j) {
                const float angle = fpos * inv_freq[j];
                const float c = std::cos(angle);
                const float s = std::sin(angle);
                if constexpr (std::is_same_v<ElemT, float>) {
                    cos_row[j] = c;
                    sin_row[j] = s;
                } else {
                    cos_row[j] = ::utils::cast<ElemT, float>(c);
                    sin_row[j] = ::utils::cast<ElemT, float>(s);
                }
            }
        }
        auto cpu_dev = infinilm::runtime::Device(infinilm::runtime::Device::Type::kCpu, 0);
        auto host_tensor = infinilm::runtime::Tensor::from_blob(
            packed.data(), {max_seq_len_, head_dim_}, dtype_, cpu_dev);
        cos_sin_cache_ = infinilm::runtime::Tensor::empty_parameter(runtime, {max_seq_len_, head_dim_}, dtype_);
        cos_sin_cache_->copy_from(runtime, host_tensor);
        runtime.syncStream();
    };

    if (dtype_ == infinilm::runtime::DataType::kFloat32) {
        build_and_upload(float{});
    } else if (dtype_ == infinilm::runtime::DataType::kBFloat16) {
        build_and_upload(bf16_t{});
    } else if (dtype_ == infinilm::runtime::DataType::kFloat16) {
        build_and_upload(fp16_t{});
    } else {
        throw std::invalid_argument("Gemma4RotaryCache only supports float32, float16, and bfloat16");
    }
}

void Gemma4RotaryCache::apply_inplace(infinilm::runtime::Runtime &runtime,
                                      infinilm::runtime::Tensor &x,
                                      const infinilm::runtime::Tensor &positions_2d) const {
    const auto shape = x->shape();
    if (shape.size() != 4 || shape[3] != head_dim_) {
        throw std::invalid_argument("Gemma4RotaryCache::apply_inplace expects [batch, seq, heads, head_dim]");
    }
    const size_t total_tokens = shape[0] * shape[1];
    auto x_flat = x->is_contiguous() ? x->view({total_tokens, shape[2], shape[3]})
                                     : x->contiguous(runtime)->view({total_tokens, shape[2], shape[3]});
    auto pos_flat = positions_2d->is_contiguous()
                      ? positions_2d->view({total_tokens})
                      : positions_2d->contiguous(runtime)->view({total_tokens});
    infinilm::execution::submit<infini::ops::RotaryEmbedding>(
        runtime,
        infinilm::execution::RecordingPolicy::AllowHostReplay,
        rope_config_,
        pos_flat,
        x_flat,
        std::optional<infinilm::runtime::Tensor>{},
        cos_sin_cache_,
        static_cast<int64_t>(head_dim_),
        true,
        int64_t{0},
        false);
    INFINILM_TRACE_OP(RotaryEmbedding, x_flat);
    if (!x->is_contiguous()) {
        x = x_flat->view(shape);
    }
}

Gemma4Attention::Gemma4Attention(infinilm::runtime::Runtime &runtime,
                                 const Gemma4TextConfigData &cfg,
                                 size_t layer_idx,
                                 const infinilm::engine::distributed::RankInfo &rank_info,
                                 infinilm::backends::AttentionBackend attention_backend)
    : layer_idx_(layer_idx),
      kv_source_layer_idx_(cfg.kv_source_layer(layer_idx)),
      hidden_size_(cfg.hidden_size),
      head_dim_(cfg.layer_head_dim(layer_idx)),
      num_heads_(cfg.num_attention_heads),
      num_kv_heads_(cfg.layer_num_kv_heads(layer_idx)),
      sliding_window_(cfg.sliding_window),
      rms_norm_eps_(cfg.rms_norm_eps),
      is_sliding_(cfg.is_sliding(layer_idx)),
      is_kv_shared_(cfg.is_kv_shared(layer_idx)),
      use_k_eq_v_(cfg.layer_use_k_eq_v(layer_idx)),
      attention_backend_(attention_backend),
      rmsnorm_config_(infini::ops::RmsNorm::DefaultConfig(runtime.device().type())),
      copy_config_(infini::ops::Copy::DefaultConfig(runtime.device().type())),
      softmax_config_(infini::ops::Softmax::DefaultConfig(runtime.device().type())) {
    const size_t total_num_heads = cfg.num_attention_heads;
    const size_t total_num_kv_heads = cfg.layer_num_kv_heads(layer_idx);
    if (rank_info.tp_size <= 0 || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)
        || total_num_heads % static_cast<size_t>(rank_info.tp_size) != 0) {
        throw std::invalid_argument("Gemma4Attention invalid tensor parallel configuration");
    }
    const size_t tp_size = static_cast<size_t>(rank_info.tp_size);
    num_heads_ = total_num_heads / tp_size;
    if (total_num_kv_heads >= tp_size) {
        if (total_num_kv_heads % tp_size != 0) {
            throw std::invalid_argument("Gemma4Attention total_num_kv_heads must be divisible by tp_size");
        }
        num_kv_heads_ = total_num_kv_heads / tp_size;
    } else {
        if (use_k_eq_v_ && total_num_kv_heads != 1) {
            throw std::invalid_argument(
                "Gemma4Attention k_eq_v with total_num_kv_heads < tp_size only supports total_num_kv_heads == 1");
        }
        if (tp_size % total_num_kv_heads != 0) {
            throw std::invalid_argument("Gemma4Attention tp_size must be divisible by total_num_kv_heads");
        }
        num_kv_heads_ = 1;
    }

    const auto selected_gemm = infini::ops::Gemm::DefaultConfig(runtime.device().type());
    gemm_config_.set_implementation_index(selected_gemm.implementation_index());

    const auto dtype = cfg.dtype;
    if (!is_kv_shared_ && !use_k_eq_v_) {
        auto register_fn = [this](const std::string &name, infinilm::weights::Weight param) {
            this->bind_weight(name, std::move(param));
        };
        qkv_proj_ = std::make_shared<infinilm::layers::linear::QKVParallelLinear>(
            runtime, hidden_size_, head_dim_, total_num_heads, total_num_kv_heads,
            "q_proj", "k_proj", "v_proj", register_fn, nullptr, cfg.attention_bias, dtype, rank_info);
    } else {
        q_proj_ = this->bind_child(
            "q_proj",
            std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
                runtime, hidden_size_, total_num_heads * head_dim_, cfg.attention_bias, dtype,
                rank_info.tp_rank, rank_info.tp_size, static_cast<int>(total_num_heads)));
    }
    q_norm_ = this->bind_child(
        "q_norm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype));

    if (!is_kv_shared_) {
        if (use_k_eq_v_) {
            if (total_num_kv_heads >= tp_size) {
                k_proj_ = this->bind_child(
                    "k_proj",
                    std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
                        runtime, hidden_size_, total_num_kv_heads * head_dim_, cfg.attention_bias, dtype,
                        rank_info.tp_rank, rank_info.tp_size, static_cast<int>(total_num_kv_heads)));
            } else {
                k_proj_ = this->bind_child(
                    "k_proj",
                    std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                        runtime, hidden_size_, total_num_kv_heads * head_dim_, cfg.attention_bias, dtype));
            }
        }
        k_norm_ = this->bind_child(
            "k_norm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype));
        v_norm_ones_ = make_ones_tensor(runtime, head_dim_, dtype);
    }

    o_proj_ = this->bind_child(
        "o_proj",
        std::make_shared<infinilm::layers::linear::RowParallelLinear>(
            runtime, total_num_heads * head_dim_, hidden_size_, cfg.attention_bias, dtype,
            rank_info.tp_rank, rank_info.tp_size, rank_info.comm));
}

infinilm::runtime::Tensor Gemma4Attention::forward(
    const infinilm::runtime::Tensor &position_ids,
    const infinilm::runtime::Tensor &hidden_states,
    const Gemma4RotaryCache &rope_cache,
    infinilm::global_state::ForwardContext &forward_context,
    Gemma4PrefillMasks &masks,
    const std::vector<std::pair<size_t, size_t>> &vision_spans) const {
    auto &runtime = forward_context.require_runtime();
    if (attention_backend_ != infinilm::backends::AttentionBackend::STATIC_ATTN) {
        throw std::runtime_error("Gemma4Attention currently supports STATIC_ATTN (--attn=default)");
    }
    const bool recording = runtime.isGraphRecording();
    const auto dev_type = runtime.device().type();
    using DeviceType = infinilm::runtime::Device::Type;
    const bool device_graph = dev_type == DeviceType::kMars || dev_type == DeviceType::kMetax;
    if (!hidden_states || hidden_states->ndim() != 3) {
        throw std::invalid_argument("Gemma4 attention requires [batch, sequence, hidden] input.");
    }
    const auto shape = hidden_states->shape();
    const size_t batch_size = shape[0];
    const size_t seq_len = shape[1];
    if (batch_size != 1) {
        throw std::invalid_argument("Gemma4Attention currently requires batch_size == 1");
    }

    // Normalize position_ids to [batch_size, seq_len]
    infinilm::runtime::Tensor pos_2d = position_ids;
    if (!position_ids || position_ids->device() != runtime.device()
        || position_ids->dtype() != infinilm::runtime::DataType::kInt64
        || position_ids->numel() != seq_len || seq_len == 0) {
        throw std::invalid_argument("Gemma4 requires one int64 position per token on the model device.");
    }
    const auto pos_shape = position_ids->shape();
    if (pos_shape.size() == 2) {
        if (pos_shape[0] != batch_size || pos_shape[1] != seq_len) {
            throw std::invalid_argument("Gemma4 position shape must match the input batch and sequence.");
        }
        if (!position_ids->is_contiguous()) {
            pos_2d = position_ids->contiguous(runtime);
        }
    } else if (pos_shape.size() == 1) {
        auto pos_contig = position_ids->is_contiguous() ? position_ids : position_ids->contiguous(runtime);
        pos_2d = pos_contig->view({1, seq_len});
    } else {
        throw std::runtime_error("Gemma4Attention: Unexpected position_ids shape");
    }

    if (runtime.device().type() == infinilm::runtime::Device::Type::kCpu) {
        const auto *positions = reinterpret_cast<const int64_t *>(pos_2d->data());
        const auto rows = rope_cache.cos_sin_cache()->size(0);
        for (size_t i = 0; i < seq_len; ++i) {
            if (positions[i] < 0 || static_cast<uint64_t>(positions[i]) >= rows) {
                throw std::invalid_argument("Gemma4 position is outside the rotary embedding table.");
            }
        }
    }

    // 1. Project Q / K / V (fused QKV when non-shared and !use_k_eq_v_)
    auto hidden_mut = hidden_states;
    const bool decode_single = (batch_size == 1 && seq_len == 1);
    const size_t tokens = batch_size * seq_len;
    infinilm::runtime::Tensor q_raw;
    infinilm::runtime::Tensor k_raw;
    infinilm::runtime::Tensor v_raw;
    if (qkv_proj_) {
        infinilm::runtime::Tensor qkv;
        if (decode_single) {
            qkv = linear_forward_reuse(*qkv_proj_, runtime, hidden_mut, qkv_buf_, true);
            auto flat = qkv->view({qkv->size(2)});
            const size_t q_out = num_heads_ * head_dim_;
            const size_t kv_out = num_kv_heads_ * head_dim_;
            q_raw = flat->narrow({{0, 0, q_out}})->view({1, 1, q_out});
            k_raw = flat->narrow({{0, q_out, kv_out}})->view({1, 1, kv_out});
            v_raw = flat->narrow({{0, q_out + kv_out, kv_out}})->view({1, 1, kv_out});
        } else {
            qkv = qkv_proj_->forward(runtime, hidden_mut);
            auto flat = qkv->is_contiguous() ? qkv : qkv->contiguous(runtime);
            const size_t q_out = num_heads_ * head_dim_;
            const size_t kv_out = num_kv_heads_ * head_dim_;
            q_raw = flat->narrow({{2, 0, q_out}});
            k_raw = flat->narrow({{2, q_out, kv_out}});
            v_raw = flat->narrow({{2, q_out + kv_out, kv_out}});
        }
    } else {
        q_raw = linear_forward_reuse(*q_proj_, runtime, hidden_mut, qkv_buf_, decode_single);
        if (!is_kv_shared_) {
            k_raw = k_proj_->forward(runtime, hidden_mut);
            v_raw = k_raw;
        }
    }

    // 2. Locate KV cache for kv_source_layer_idx_
    const auto &attn_meta = forward_context.attn_metadata;
    const size_t cache_pos = read_sequence_length(
        runtime, attn_meta.first_past_sequence_length, attn_meta.past_sequence_lengths);
    const size_t total_seq_len = read_sequence_length(
        runtime, attn_meta.first_total_sequence_length, attn_meta.total_sequence_lengths);

    auto kv_cache = forward_context.kv_cache_vec.at(kv_source_layer_idx_);
    if (!kv_cache || kv_cache->ndim() != 5 || kv_cache->size(0) != 2
        || kv_cache->size(2) != num_kv_heads_ || kv_cache->size(4) != head_dim_
        || kv_cache->dtype() != q_raw->dtype() || kv_cache->device() != runtime.device()) {
        throw std::invalid_argument("Gemma4 KV cache layout, dtype or device does not match the attention layer.");
    }
    const auto &prefill = attn_meta.static_prefill_host;
    const auto &decode = attn_meta.static_decode_host;
    size_t physical_row = 0;
    if (seq_len > 1 && prefill) {
        physical_row = prefill->physical_row;
    } else if (seq_len == 1 && decode) {
        physical_row = decode->first_physical_row;
    } else if (kv_cache->size(1) != 1) {
        throw std::invalid_argument("Gemma4Attention needs a validated row for a multi-row static cache");
    }
    const size_t capacity = kv_cache->size(3);
    if (physical_row >= kv_cache->size(1) || cache_pos > capacity
        || seq_len > capacity - cache_pos || total_seq_len != cache_pos + seq_len) {
        throw std::invalid_argument("Gemma4 KV cache row or sequence range is invalid.");
    }
    auto cache_view = kv_cache->narrow({{1, physical_row, 1}});
    auto k_cache_layer = cache_view->narrow({{0, 0, 1}})->squeeze(0); // [B, H_kv, max_len, head_dim]
    auto v_cache_layer = cache_view->narrow({{0, 1, 1}})->squeeze(0);

    const bool graph_decode = device_graph && (recording || attn_meta.static_decode_recordable)
                           && decode_single && kv_cache->size(1) == 1 && vision_spans.empty()
                           && q_raw->dtype() == infinilm::runtime::DataType::kBFloat16;
    if (recording && (!graph_decode || !attn_meta.replay_past_length)) {
        throw std::invalid_argument("Gemma4 graph requires single-row BF16 decode metadata on Mars or MetaX.");
    }
    const bool slot_writer = graph_decode
                          && !infini::ops::ReshapeAndCacheFlash::active_implementation_indices(dev_type).empty();
    infinilm::runtime::Tensor q_reshaped;
    infinilm::runtime::Tensor pending_key, pending_value;
// Older experimental providers placed writable caches before the attributes
// and omitted release-mode bounds checks. Retain the standard path for them.
#if defined(INFINI_OPS_FUSED_QKV_NORM_ROPE_CACHE_OUTPUTS_LAST)
    // The direct cache offset is a host scalar. Captured decode must always
    // use the slot-aware writer, whose destination changes on every replay.
    const bool device_qkv = !graph_decode && !recording && !is_kv_shared_ && !use_k_eq_v_
                         && decode_single && device_decode_fusions(dev_type, tokens)
                         && pos_2d->dtype() == infinilm::runtime::DataType::kInt64
                         && q_raw->dtype() == infinilm::runtime::DataType::kBFloat16
                         && !infini::ops::FusedQkvNormRopeCache::active_implementation_indices(dev_type).empty();
    if (device_qkv || infinilm::execution::has_cpu_or_cuda_fusion<infini::ops::FusedQkvNormRopeCache>(dev_type)) {
        auto q_flat = q_raw->view({tokens, num_heads_, head_dim_});
        const auto q_out_shape = infinilm::runtime::Shape{tokens, num_heads_, head_dim_};
        auto q_out = decode_single
                       ? q_out_buf_.view(runtime, q_out_shape, q_raw->dtype())
                       : infinilm::runtime::Tensor::empty(runtime, q_out_shape, q_raw->dtype());
        auto pos_flat = pos_2d->view({tokens});
        std::optional<infinilm::runtime::Tensor> k_opt, k_weight, v_opt;
        std::optional<infinilm::runtime::Tensor> k_cache_opt, v_cache_opt;
        if (!is_kv_shared_) {
            k_opt = k_raw->view({tokens, num_kv_heads_, head_dim_});
            k_weight = k_norm_->weight();
            v_opt = v_raw->view({tokens, num_kv_heads_, head_dim_});
            k_cache_opt = k_cache_layer->squeeze(0);
            v_cache_opt = v_cache_layer->squeeze(0);
        }
        infinilm::execution::submit<infini::ops::FusedQkvNormRopeCache>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::FusedQkvNormRopeCache::DefaultConfig(dev_type),
            q_flat, q_norm_->weight(), k_opt, k_weight, v_opt,
            rope_cache.cos_sin_cache(), pos_flat,
            static_cast<float>(rms_norm_eps_), static_cast<int64_t>(cache_pos),
            k_cache_opt, v_cache_opt, q_out);
        INFINILM_TRACE_OP(FusedQkvNormRopeCache, q_out);
        q_reshaped = q_out->view({batch_size, seq_len, num_heads_, head_dim_});
    } else
#endif
    {
        auto q = q_norm_->forward(runtime, q_raw->view({tokens, num_heads_, head_dim_}));
        q_reshaped = q->view({batch_size, seq_len, num_heads_, head_dim_});
        rope_cache.apply_inplace(runtime, q_reshaped, pos_2d);
        if (!is_kv_shared_) {
            auto k_normed = k_norm_->forward(
                runtime, k_raw->view({tokens, num_kv_heads_, head_dim_}));
            auto k_reshaped = k_normed->view({batch_size, seq_len, num_kv_heads_, head_dim_});
            rope_cache.apply_inplace(runtime, k_reshaped, pos_2d);
            auto v_flat = v_raw->view({tokens, num_kv_heads_, head_dim_});
            auto v_normed_flat = infinilm::runtime::Tensor::empty(runtime, v_flat->shape(), v_flat->dtype());
            infinilm::execution::submit<infini::ops::RmsNorm>(
                runtime, rmsnorm_config_, v_flat, v_norm_ones_,
                static_cast<float>(rms_norm_eps_), v_normed_flat);
            INFINILM_TRACE_OP(RMSNorm, v_normed_flat);
            auto v_reshaped = v_normed_flat->view({batch_size, seq_len, num_kv_heads_, head_dim_});
            if (slot_writer) {
                if (!attn_meta.slot_mapping) {
                    throw std::invalid_argument("Gemma4 graph decode needs a physical KV slot.");
                }
                submit_decode_kv(runtime, k_reshaped, v_reshaped, *attn_meta.slot_mapping, k_cache_layer, v_cache_layer);
            } else {
                auto key = k_reshaped->permute({0, 2, 1, 3});
                auto value = v_reshaped->permute({0, 2, 1, 3});
                if (recording) {
                    // The segmented path writes at the validated replay cursor, never at the captured slot.
                    pending_key = key;
                    pending_value = value;
                } else {
                    auto k_dst = k_cache_layer->narrow({{2, cache_pos, seq_len}});
                    auto v_dst = v_cache_layer->narrow({{2, cache_pos, seq_len}});
                    infinilm::execution::submit<infini::ops::Copy>(runtime, copy_config_, key, false, k_dst);
                    infinilm::execution::submit<infini::ops::Copy>(runtime, copy_config_, value, false, v_dst);
                }
            }
        }
    }

    // The slot writer is restricted to single-row BF16 graph decode on Mars and MetaX.
    // Only read the cache here after the device write. Pending KV uses segmented replay.
    if (slot_writer && (head_dim_ == 256 || head_dim_ == 512) && attn_meta.total_sequence_lengths) {
        constexpr size_t static_decode = 1;
        const auto indices = infini::ops::FlashAttnWithKvcache::active_implementation_indices(runtime.device().type());
        if (std::find(indices.begin(), indices.end(), static_decode) != indices.end()) {
            auto output = infinilm::runtime::Tensor::empty(runtime, q_reshaped->shape(), q_reshaped->dtype());
            infini::ops::Config cfg;
            cfg.set_implementation_index(static_decode);
            const std::optional<infinilm::runtime::Tensor> none;
            // FlashAttention counts positions to the left, excluding the current token.
            const int64_t left = is_sliding_ && sliding_window_ ? static_cast<int64_t>(sliding_window_) - 1 : -1;
            infinilm::execution::submit<infini::ops::FlashAttnWithKvcache>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly, cfg, q_reshaped,
                k_cache_layer->permute({0, 2, 1, 3}), v_cache_layer->permute({0, 2, 1, 3}),
                none, none, none, none, attn_meta.total_sequence_lengths, none, none, none, none,
                std::optional<double>{1.0}, true, std::vector<int64_t>{left, -1}, 0.0, true,
                int64_t{0}, false, output, none);
            auto flat = output->view({1, 1, num_heads_ * head_dim_});
            return o_proj_->forward(runtime, flat);
        }
    }

    if (recording) {
        auto flat = record_segmented_decode(
            runtime, attn_meta.replay_past_length, q_reshaped, k_cache_layer, v_cache_layer,
            pending_key, pending_value, is_sliding_ ? sliding_window_ : 0, gemm_config_);
        return o_proj_->forward(runtime, flat);
    }

    // 4. Slice active KV window
    size_t kv_start = 0;
    size_t kv_len = total_seq_len;
    if (is_sliding_ && sliding_window_ > 0 && seq_len == 1 && total_seq_len > sliding_window_) {
        kv_start = total_seq_len - sliding_window_;
        kv_len = sliding_window_;
    }

    auto k_active = k_cache_layer->narrow({{2, kv_start, kv_len}});
    auto v_active = v_cache_layer->narrow({{2, kv_start, kv_len}});

#if defined(INFINI_OPS_BASE_FUSED_DECODE_ATTENTION_H_)
    if (decode_single && kv_len <= 4096
        && infinilm::execution::has_cpu_or_cuda_fusion<infini::ops::FusedDecodeAttention>(dev_type)) {
        auto q_2d = q_reshaped->view({num_heads_, head_dim_});
        auto k_3d = k_active->squeeze(0);
        auto v_3d = v_active->squeeze(0);
        auto attn_out_2d = attn_out_buf_.view(runtime, {num_heads_, head_dim_}, q_2d->dtype());
        infinilm::execution::submit<infini::ops::FusedDecodeAttention>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::FusedDecodeAttention::DefaultConfig(dev_type),
            q_2d, k_3d, v_3d, 1.0f, attn_out_2d);
        INFINILM_TRACE_OP(FusedDecodeAttention, attn_out_2d);
        auto out_reshaped = attn_out_2d->view({batch_size, 1, num_heads_ * head_dim_});
        return linear_forward_reuse(*o_proj_, runtime, out_reshaped, o_proj_buf_, true);
    }

#endif
    // 5. QK^T with Gemma 4 scaling = 1.0f
    const size_t ngroup = num_heads_ / num_kv_heads_;
    // Zero-copy view for single-token decode (seq_len == 1): [B, 1, H, D] has identical layout to [B, H, 1, D]
    auto Q = (seq_len == 1)
               ? q_reshaped->view({batch_size * num_kv_heads_, ngroup, head_dim_})
               : q_reshaped->permute({0, 2, 1, 3})->contiguous(runtime)->view({batch_size * num_kv_heads_, ngroup * seq_len, head_dim_});
    auto K_3d = (batch_size == 1)
                  ? k_active->squeeze(0)
                  : k_active->contiguous(runtime)->view({batch_size * num_kv_heads_, kv_len, head_dim_});
    auto V = (batch_size == 1)
               ? v_active->squeeze(0)
               : v_active->contiguous(runtime)->view({batch_size * num_kv_heads_, kv_len, head_dim_});
    // HF repeat_kv broadcasts a single KV head. Keep the same batched
    // matrix shapes for reduced-precision NVIDIA prefill so BLAS does not
    // choose a different reduction by flattening heads into the token axis.
    if (seq_len > 1 && batch_size == 1 && num_kv_heads_ == 1 && num_heads_ > 1
        && dev_type == infinilm::runtime::Device::Type::kNvidia
        && Q->dtype() != infinilm::runtime::DataType::kFloat32) {
        Q = Q->view({num_heads_, seq_len, head_dim_});
        K_3d = K_3d->as_strided({num_heads_, kv_len, head_dim_}, {0, K_3d->stride(1), K_3d->stride(2)});
        V = V->as_strided({num_heads_, kv_len, head_dim_}, {0, V->stride(1), V->stride(2)});
    }
    auto K_T = K_3d->permute({0, 2, 1});

    auto attn_shape = Q->shape();
    attn_shape.back() = kv_len;
    auto attn_weight = decode_single
                         ? attn_weight_buf_.view(runtime, attn_shape, Q->dtype())
                         : infinilm::runtime::Tensor::empty(runtime, attn_shape, Q->dtype());

    // CRITICAL: Gemma4TextAttention uses self.scaling = 1.0 (because Q and K are RMSNorm'd).
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        gemm_config_, Q, K_T,
        std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{1.0F},
        std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, attn_weight);
    INFINILM_TRACE_OP(Gemm, attn_weight);

    // 6. Causal + optional sliding-window mask + Softmax
    auto attn_softmax = attn_weight->view({batch_size * num_heads_, seq_len, kv_len});
    constexpr auto dev_policy = infinilm::execution::RecordingPolicy::DeviceOnly;
    if (seq_len > 1) {
        if (seq_len > kv_len) {
            throw std::invalid_argument("Gemma4Attention: seq_len exceeds kv_len");
        }
        const auto rows = static_cast<int64_t>(seq_len);
        const auto cols = static_cast<int64_t>(kv_len);
        const int64_t diag_hi = cols - rows;

        auto &mask = is_sliding_ ? masks.sliding : masks.full;
        if (!mask) {
            mask = infinilm::runtime::Tensor::empty(runtime, {seq_len, kv_len}, attn_softmax->dtype());
            infinilm::execution::submit<infini::ops::Fill>(
                runtime, dev_policy, infini::ops::Fill::DefaultConfig(dev_type),
                mask, -std::numeric_limits<double>::infinity(), mask);
            infinilm::execution::submit<infini::ops::Triu>(
                runtime, dev_policy, infini::ops::Triu::DefaultConfig(dev_type),
                mask, diag_hi + 1, mask);
            // Apply the vision overlay before intersecting it with the sliding window.
            if (is_sliding_) {
                for (const auto &span : vision_spans) {
                    if (span.second > span.first && span.second <= seq_len) {
                        const size_t span_len = span.second - span.first;
                        auto sub_mask = mask->narrow({{0, span.first, span_len}, {1, cache_pos + span.first, span_len}});
                        infinilm::execution::submit<infini::ops::Fill>(
                            runtime, dev_policy, infini::ops::Fill::DefaultConfig(dev_type),
                            sub_mask, 0.0, sub_mask);
                    }
                }
            }
            if (is_sliding_ && sliding_window_ > 0) {
                const int64_t diag_low = diag_hi - static_cast<int64_t>(sliding_window_);
                if (diag_low >= -rows + 1) {
                    auto win_mask = infinilm::runtime::Tensor::empty(runtime, {seq_len, kv_len}, attn_softmax->dtype());
                    infinilm::execution::submit<infini::ops::Fill>(
                        runtime, dev_policy, infini::ops::Fill::DefaultConfig(dev_type),
                        win_mask, -std::numeric_limits<double>::infinity(), win_mask);
                    infinilm::execution::submit<infini::ops::Tril>(
                        runtime, dev_policy, infini::ops::Tril::DefaultConfig(dev_type),
                        win_mask, diag_low, win_mask);
                    infinilm::execution::submit<infini::ops::Add>(
                        runtime, dev_policy, infini::ops::Add::DefaultConfig(dev_type),
                        mask, win_mask, mask);
                }
            }
        }
        infinilm::execution::submit<infini::ops::Add>(
            runtime, dev_policy, infini::ops::Add::DefaultConfig(dev_type),
            attn_softmax, mask, attn_softmax);
    }
    attention_softmax(runtime, attn_softmax, softmax_config_);
    INFINILM_TRACE_OP(CausalSoftmax, attn_softmax);

    // 7. Attn * V + o_proj
    auto out_shape = attn_weight->shape();
    out_shape.back() = head_dim_;
    auto attn_out = decode_single
                      ? attn_out_buf_.view(runtime, out_shape, attn_weight->dtype())
                      : infinilm::runtime::Tensor::empty(runtime, out_shape, attn_weight->dtype());
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        gemm_config_, attn_weight, V,
        std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{1.0F},
        std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, attn_out);
    INFINILM_TRACE_OP(Gemm, attn_out);

    auto out_reshaped = (seq_len == 1)
                          ? attn_out->view({batch_size, 1, num_heads_ * head_dim_})
                          : attn_out->view({batch_size, num_heads_, seq_len, head_dim_})
                                ->permute({0, 2, 1, 3})
                                ->contiguous(runtime)
                                ->view({batch_size, seq_len, num_heads_ * head_dim_});
    if (decode_single) {
        return linear_forward_reuse(*o_proj_, runtime, out_reshaped, o_proj_buf_, true);
    }
    return o_proj_->forward(runtime, out_reshaped);
}

} // namespace infinilm::models::gemma4
