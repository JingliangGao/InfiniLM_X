#include "gemma4_attention.hpp"

#include "../../execution/paged_cache_checks.hpp"
#include "../../execution/submit.hpp"
#include "../../utils.hpp"
#include "../models_registry.hpp"
#include "runtime/custom_types.h"
#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"
#include <algorithm>
#include <base/flash_attn_with_kvcache.h>
#include <base/reshape_and_cache_flash.h>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinilm::models::gemma4 {
namespace {

// Resolve once during graph preparation. Zero delegates to the provider default.
int64_t decode_splits(bool sliding) {
    const auto *name = sliding ? "INFINILM_GEMMA4_FA_SLIDING_SPLITS" : "INFINILM_GEMMA4_FA_GLOBAL_SPLITS";
    const auto *value = std::getenv(name);
    if (!value) {
        return 0;
    }
    int64_t splits = 0;
    const auto *end = value + std::strlen(value);
    const auto parsed = std::from_chars(value, end, splits);
    if (parsed.ec != std::errc{} || parsed.ptr != end || splits < 0 || splits > 32) {
        throw std::invalid_argument(std::string(name) + " must be an integer in [0, 32]");
    }
    return splits;
}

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
    const std::vector<std::pair<size_t, size_t>> &vision_spans) const {
    auto &runtime = forward_context.require_runtime();
    if (attention_backend_ != infinilm::backends::AttentionBackend::STATIC_ATTN) {
        throw std::runtime_error("Gemma4Attention currently supports STATIC_ATTN (--attn=default)");
    }
    auto hidden_mut = hidden_states;
    const auto shape = hidden_states->shape();
    const size_t batch_size = shape[0];
    const size_t seq_len = shape[1];
    if (batch_size != 1) {
        throw std::invalid_argument("Gemma4Attention currently requires batch_size == 1");
    }

    // Normalize position_ids to [batch_size, seq_len]
    infinilm::runtime::Tensor pos_2d = position_ids;
    const auto pos_shape = position_ids->shape();
    if (pos_shape.size() == 2) {
        ASSERT_EQ(pos_shape[0], batch_size);
        ASSERT_EQ(pos_shape[1], seq_len);
        if (!position_ids->is_contiguous()) {
            pos_2d = position_ids->contiguous(runtime);
        }
    } else if (pos_shape.size() == 1) {
        ASSERT_EQ(batch_size, 1);
        ASSERT_EQ(pos_shape[0], seq_len);
        auto pos_contig = position_ids->is_contiguous() ? position_ids : position_ids->contiguous(runtime);
        pos_2d = pos_contig->view({1, seq_len});
    } else {
        throw std::runtime_error("Gemma4Attention: Unexpected position_ids shape");
    }

    // 1. Project Q / K / V (fused QKV when non-shared and !use_k_eq_v_)
    infinilm::runtime::Tensor q_raw;
    infinilm::runtime::Tensor k_raw;
    infinilm::runtime::Tensor v_raw;
    if (qkv_proj_) {
        if (batch_size == 1 && seq_len == 1) {
            auto qkv = qkv_proj_->forward(runtime, hidden_mut);
            auto flat = qkv->view({qkv->size(2)});
            const size_t q_out = num_heads_ * head_dim_;
            const size_t kv_out = num_kv_heads_ * head_dim_;
            q_raw = flat->narrow({{0, 0, q_out}})->view({1, 1, q_out});
            k_raw = flat->narrow({{0, q_out, kv_out}})->view({1, 1, kv_out});
            v_raw = flat->narrow({{0, q_out + kv_out, kv_out}})->view({1, 1, kv_out});
        } else {
            std::tie(q_raw, k_raw, v_raw) = qkv_proj_->forward_split(runtime, hidden_mut);
        }
    } else {
        q_raw = q_proj_->forward(runtime, hidden_mut);
        if (!is_kv_shared_) {
            k_raw = k_proj_->forward(runtime, hidden_mut);
            v_raw = k_raw;
        }
    }

    auto q = q_norm_->forward(runtime, q_raw->view({batch_size * seq_len, num_heads_, head_dim_}));
    auto q_reshaped = q->view({batch_size, seq_len, num_heads_, head_dim_});
    rope_cache.apply_inplace(runtime, q_reshaped, pos_2d);

    // 2. Locate KV cache for kv_source_layer_idx_
    const auto &attn_meta = forward_context.attn_metadata;
    const size_t cache_pos = read_sequence_length(
        runtime, attn_meta.first_past_sequence_length, attn_meta.past_sequence_lengths);
    const size_t total_seq_len = read_sequence_length(
        runtime, attn_meta.first_total_sequence_length, attn_meta.total_sequence_lengths);

    auto kv_cache = forward_context.kv_cache_vec.at(kv_source_layer_idx_);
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
    auto cache_view = kv_cache->narrow({{1, physical_row, 1}});
    auto k_cache_layer = cache_view->narrow({{0, 0, 1}})->squeeze(0); // [B, H_kv, max_len, head_dim]
    auto v_cache_layer = cache_view->narrow({{0, 1, 1}})->squeeze(0);

    if (runtime.isGraphRecording()
        && (seq_len != 1 || kv_cache->size(1) != 1 || !attn_meta.replay_past_length || !vision_spans.empty())) {
        throw std::invalid_argument("Gemma4 graph requires single-row static decode metadata");
    }
    infinilm::runtime::Tensor k_to_cache, v_to_cache;
    // 3. For non-shared layers: compute K, V, norms, RoPE on K, and write to KV cache
    if (!is_kv_shared_) {
        auto k_normed = k_norm_->forward(
            runtime, k_raw->view({batch_size * seq_len, num_kv_heads_, head_dim_}));
        auto k_reshaped = k_normed->view({batch_size, seq_len, num_kv_heads_, head_dim_});
        rope_cache.apply_inplace(runtime, k_reshaped, pos_2d);

        auto v_flat = v_raw->view({batch_size * seq_len, num_kv_heads_, head_dim_});
        auto v_normed_flat = infinilm::runtime::Tensor::empty(runtime, v_flat->shape(), v_flat->dtype());
        infinilm::execution::submit<infini::ops::RmsNorm>(
            runtime,
            rmsnorm_config_,
            v_flat, v_norm_ones_, static_cast<float>(rms_norm_eps_), v_normed_flat);
        INFINILM_TRACE_OP(RMSNorm, v_normed_flat);
        auto v_reshaped = v_normed_flat->view({batch_size, seq_len, num_kv_heads_, head_dim_});

        // Warm up the same provider we record. Keep eager as the reference and
        // preserve the previous mixed graph for API-only InfiniOps profiles.
        const bool preparing = runtime.isGraphRecording() || attn_meta.static_decode_recordable;
        if (preparing && seq_len == 1 && kv_cache->size(1) == 1
            && !infini::ops::ReshapeAndCacheFlash::active_implementation_indices(runtime.device().type()).empty()) {
            submit_decode_kv(runtime, k_reshaped, v_reshaped, attn_meta.slot_mapping.value(),
                             k_cache_layer, v_cache_layer);
        } else {
            k_to_cache = k_reshaped->permute({0, 2, 1, 3});
            v_to_cache = v_reshaped->permute({0, 2, 1, 3});
        }
    }

    if (runtime.isGraphRecording() || attn_meta.static_decode_recordable) {
        const char *native = std::getenv("INFINILM_GEMMA4_NATIVE_DECODE");
        if (native && std::strcmp(native, "1") == 0) {
            if (seq_len != 1 || kv_cache->size(1) != 1 || k_to_cache || !attn_meta.total_sequence_lengths) {
                throw std::invalid_argument("Native decode requires one device-updated cache row");
            }
            auto output = infinilm::runtime::Tensor::empty(runtime, q_reshaped->shape(), q_reshaped->dtype());
            infini::ops::Config cfg;
            cfg.set_implementation_index(1);
            const std::optional<infinilm::runtime::Tensor> none;
            // FlashAttention counts positions to the left, excluding the current token.
            const int64_t left = is_sliding_ && sliding_window_ ? static_cast<int64_t>(sliding_window_) - 1 : -1;
            infinilm::execution::submit<infini::ops::FlashAttnWithKvcache>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly, cfg, q_reshaped,
                k_cache_layer->permute({0, 2, 1, 3}), v_cache_layer->permute({0, 2, 1, 3}),
                none, none, none, none, attn_meta.total_sequence_lengths, none, none, none, none,
                std::optional<double>{1.0}, true, std::vector<int64_t>{left, -1}, 0.0, true,
                decode_splits(is_sliding_), false, output, none);
            auto flat = output->view({1, 1, num_heads_ * head_dim_});
            return o_proj_->forward(runtime, flat);
        }
    }

    // The next projection reads a fixed address. Window and score shape vary on replay.
    auto attn_out = infinilm::runtime::Tensor::empty(
        runtime, {batch_size * num_kv_heads_, num_heads_ / num_kv_heads_ * seq_len, head_dim_}, q_reshaped->dtype());
    // Graph pinning keeps addresses valid, but the eager allocator can reuse
    // pinned blocks. Reserve scores while recording so replay cannot overwrite
    // live residuals or per-layer inputs between device segments.
    infinilm::runtime::Tensor scores;
    if (runtime.isGraphRecording()) {
        const size_t capacity = k_cache_layer->size(2);
        const size_t limit = is_sliding_ && sliding_window_ ? std::min(capacity, sliding_window_) : capacity;
        scores = infinilm::runtime::Tensor::empty(runtime, {num_heads_ * limit}, q_reshaped->dtype());
    }
    auto attend = [scores, q_reshaped, k_to_cache, v_to_cache, k_cache_layer, v_cache_layer, attn_out,
                   batch_size, seq_len, vision_spans, num_heads_ = num_heads_, num_kv_heads_ = num_kv_heads_,
                   head_dim_ = head_dim_, is_sliding_ = is_sliding_, sliding_window_ = sliding_window_,
                   copy_config_ = copy_config_, gemm_config_ = gemm_config_, softmax_config_ = softmax_config_](
                      infinilm::runtime::Runtime &runtime, size_t cache_pos, size_t total_seq_len) {
        if (k_to_cache) {
            ASSERT(cache_pos + seq_len <= k_cache_layer->size(2));
            auto k_dst = k_cache_layer->narrow({{2, cache_pos, seq_len}});
            auto v_dst = v_cache_layer->narrow({{2, cache_pos, seq_len}});

            infinilm::execution::submit<infini::ops::Copy>(
                runtime, copy_config_,
                k_to_cache, false, k_dst);
            infinilm::execution::submit<infini::ops::Copy>(
                runtime, copy_config_,
                v_to_cache, false, v_dst);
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
        auto K_T = K_3d->permute({0, 2, 1});

        auto attn_shape = Q->shape();
        attn_shape.back() = kv_len;
        auto attn_weight = scores
                             ? scores->narrow({{0, 0, num_heads_ * kv_len}})->view(attn_shape)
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
        const auto dev_type = runtime.device().type();
        constexpr auto dev_policy = infinilm::execution::RecordingPolicy::DeviceOnly;
        if (seq_len > 1) {
            if (seq_len > kv_len) {
                throw std::invalid_argument("Gemma4Attention: seq_len exceeds kv_len");
            }
            const auto rows = static_cast<int64_t>(seq_len);
            const auto cols = static_cast<int64_t>(kv_len);
            const int64_t diag_hi = cols - rows;

            auto mask = infinilm::runtime::Tensor::empty(runtime, {seq_len, kv_len}, attn_softmax->dtype());
            infinilm::execution::submit<infini::ops::Fill>(
                runtime, dev_policy, infini::ops::Fill::DefaultConfig(dev_type),
                mask, -std::numeric_limits<double>::infinity(), mask);
            infinilm::execution::submit<infini::ops::Triu>(
                runtime, dev_policy, infini::ops::Triu::DefaultConfig(dev_type),
                mask, diag_hi + 1, mask);

            if (!is_sliding_ || vision_spans.empty()) {
                infinilm::execution::submit<infini::ops::Tril>(
                    runtime, dev_policy, infini::ops::Tril::DefaultConfig(dev_type),
                    attn_softmax, diag_hi, attn_softmax);
                infinilm::execution::submit<infini::ops::Add>(
                    runtime, dev_policy, infini::ops::Add::DefaultConfig(dev_type),
                    attn_softmax, mask, attn_softmax);

                if (is_sliding_ && sliding_window_ > 0) {
                    const int64_t diag_low = diag_hi - static_cast<int64_t>(sliding_window_);
                    if (diag_low >= -rows + 1) {
                        infinilm::execution::submit<infini::ops::Triu>(
                            runtime, dev_policy, infini::ops::Triu::DefaultConfig(dev_type),
                            attn_softmax, diag_low + 1, attn_softmax);
                        infinilm::execution::submit<infini::ops::Fill>(
                            runtime, dev_policy, infini::ops::Fill::DefaultConfig(dev_type),
                            mask, -std::numeric_limits<double>::infinity(), mask);
                        infinilm::execution::submit<infini::ops::Tril>(
                            runtime, dev_policy, infini::ops::Tril::DefaultConfig(dev_type),
                            mask, diag_low, mask);
                        infinilm::execution::submit<infini::ops::Add>(
                            runtime, dev_policy, infini::ops::Add::DefaultConfig(dev_type),
                            attn_softmax, mask, attn_softmax);
                    }
                }
            } else {
                // Apply the vision overlay before intersecting it with the sliding window.
                for (const auto &span : vision_spans) {
                    if (span.second > span.first && span.second <= seq_len && cache_pos + span.second <= kv_len) {
                        const size_t span_len = span.second - span.first;
                        auto sub_mask = mask->narrow({{0, span.first, span_len}, {1, cache_pos + span.first, span_len}});
                        infinilm::execution::submit<infini::ops::Fill>(
                            runtime, dev_policy, infini::ops::Fill::DefaultConfig(dev_type),
                            sub_mask, 0.0, sub_mask);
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
                infinilm::execution::submit<infini::ops::Add>(
                    runtime, dev_policy, infini::ops::Add::DefaultConfig(dev_type),
                    attn_softmax, mask, attn_softmax);
            }
        }
        infinilm::execution::submit<infini::ops::Softmax>(
            runtime, dev_policy, softmax_config_,
            attn_softmax, int64_t{-1}, std::optional<infini::ops::DataType>{}, attn_softmax);
        INFINILM_TRACE_OP(CausalSoftmax, attn_softmax);

        // 7. Attn * V + o_proj
        infinilm::execution::submit<infini::ops::Gemm>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            gemm_config_, attn_weight, V,
            std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{1.0F},
            std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, attn_out);
        INFINILM_TRACE_OP(Gemm, attn_out);
    };
    if (runtime.isGraphRecording()) {
        runtime.addGraphOperator(std::make_shared<infinilm::execution::graph::RecordedCall>(
            [owner = runtime.shared_from_this(), past = attn_meta.replay_past_length, attend = std::move(attend)] {
                attend(*owner, *past, *past + 1);
            },
            false, true));
    } else {
        attend(runtime, cache_pos, total_seq_len);
    }

    auto out_reshaped = (seq_len == 1)
                          ? attn_out->view({batch_size, 1, num_heads_ * head_dim_})
                          : attn_out->view({batch_size, num_heads_, seq_len, head_dim_})
                                ->permute({0, 2, 1, 3})
                                ->contiguous(runtime)
                                ->view({batch_size, seq_len, num_heads_ * head_dim_});
    return o_proj_->forward(runtime, out_reshaped);
}

} // namespace infinilm::models::gemma4
