#include "gemma4_for_conditional_generation.hpp"

#include "../../cache/kv_cache.hpp"
#include "../../execution/submit.hpp"
#include "../../global_state/global_state.hpp"
#include "../../layers/linear/dense.hpp"
#include "../models_registry.hpp"
#include "runtime/runtime.hpp"
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4 {
namespace {

infinilm::runtime::Tensor pack_image_pair(infinilm::runtime::Runtime &runtime,
                                          const std::vector<infinilm::runtime::Tensor> &tensors,
                                          size_t first) {
    const auto &image = tensors[first];
    const size_t rows = image->size(0);
    auto packed = infinilm::runtime::Tensor::empty(runtime, {2 * rows, image->size(1)}, image->dtype());
    for (size_t slot = 0; slot < 2; ++slot) {
        auto dst = packed->narrow({{0, slot * rows, rows}});
        infinilm::execution::submit<infini::ops::Copy>(
            runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
            tensors[first + slot], false, dst);
    }
    return packed;
}

std::vector<int64_t> read_i64_tensor(infinilm::runtime::Runtime &runtime,
                                     const infinilm::runtime::Tensor &t) {
    if (!t || t->dtype() != infinilm::runtime::DataType::kInt64) {
        throw std::invalid_argument("Gemma 4 media grids and bounds must contain int64 values.");
    }
    auto c = t->is_contiguous() ? t : t->contiguous(runtime);
    std::vector<int64_t> out(c->numel());
    if (out.empty()) {
        return out;
    }
    if (c->device().type() == infinilm::runtime::Device::Type::kCpu) {
        std::memcpy(out.data(), c->data(), out.size() * sizeof(int64_t));
    } else {
        runtime.memcpyD2H(out.data(), c->data(), out.size() * sizeof(int64_t));
    }
    return out;
}

} // namespace

Gemma4Model::Gemma4Model(infinilm::runtime::Runtime &runtime,
                         const Gemma4TextConfigData &cfg,
                         const Gemma4VisionConfigData &vcfg,
                         const Gemma4AudioConfigData &acfg,
                         const infinilm::engine::distributed::RankInfo &rank,
                         infinilm::backends::AttentionBackend attention_backend,
                         const infinilm::layers::moe::EPConfig &ep)
    : cfg_(cfg), vcfg_(vcfg), acfg_(acfg),
      pp_size_(static_cast<size_t>(rank.pp_size)),
      pp_stage_(static_cast<size_t>(rank.pp_stage)) {
    language_model_ = this->bind_child(
        "language_model",
        std::make_shared<Gemma4TextModel>(runtime, cfg_, rank, attention_backend, ep));
    if ((pp_size_ == 1 || pp_stage_ == 0) && vcfg_.enabled) {
        vision_tower_ = this->bind_child(
            "vision_tower",
            std::make_shared<Gemma4VisionModel>(runtime, vcfg_));
        embed_vision_ = this->bind_child(
            "embed_vision",
            std::make_shared<Gemma4MultimodalEmbedder>(
                runtime, vcfg_.hidden_size, cfg_.hidden_size, vcfg_.rms_norm_eps, vcfg_.dtype));
    }
    if ((pp_size_ == 1 || pp_stage_ == 0) && acfg_.enabled) {
        audio_tower_ = this->bind_child(
            "audio_tower",
            std::make_shared<Gemma4AudioModel>(runtime, acfg_));
        embed_audio_ = this->bind_child(
            "embed_audio",
            std::make_shared<Gemma4MultimodalEmbedder>(
                runtime, acfg_.output_proj_dims, cfg_.hidden_size, acfg_.rms_norm_eps, acfg_.dtype));
    }
}

infinilm::runtime::Tensor Gemma4Model::forward(
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    if (!input.pixel_values.has_value() || input.pixel_values->empty()) {
        return language_model_->forward(input, forward_context);
    }
    if (pp_size_ > 1) {
        throw std::runtime_error("Gemma4 multimodal inference is not supported with pipeline parallelism");
    }
    if (!input.input_ids.has_value() || !input.position_ids.has_value()
        || !input.tgt_sizes.has_value() || !input.image_grid_thw.has_value()
        || !input.image_bound.has_value()) {
        throw std::invalid_argument("Gemma4Model multimodal forward requires pixel_values, tgt_sizes, image_grid_thw, and image_bound");
    }

    const auto &mm_tensors = input.pixel_values.value();
    const auto &mm_positions = input.tgt_sizes.value();
    const auto &mm_grids = input.image_grid_thw.value();
    const auto &mm_bounds = input.image_bound.value();
    if (mm_tensors.size() != mm_positions.size() || mm_tensors.size() != mm_grids.size()
        || mm_tensors.size() != mm_bounds.size()) {
        throw std::invalid_argument("Gemma4Model multimodal input vectors must have equal length");
    }

    auto &runtime = forward_context.require_runtime();
    const auto input_ids = input.input_ids.value();
    const auto id_shape = input_ids->shape();
    if (id_shape.size() != 2 || id_shape[0] != 1) {
        throw std::invalid_argument("Gemma4Model multimodal prefill requires [1, seq_len] input_ids");
    }
    const size_t seq_len = id_shape[1];

    struct MediaSpan {
        int64_t modality{0};
        size_t d1{0};
        size_t d2{0};
        size_t start{0};
        size_t end{0};
    };
    std::vector<MediaSpan> spans;
    spans.reserve(mm_tensors.size());
    for (size_t i = 0; i < mm_tensors.size(); ++i) {
        const auto grid = read_i64_tensor(runtime, mm_grids[i]);
        const auto bound = read_i64_tensor(runtime, mm_bounds[i]);
        if (grid.size() < 3 || bound.size() < 2) {
            throw std::invalid_argument("Gemma4Model invalid grid or bound tensor");
        }
        if (bound[0] < 0 || bound[1] <= bound[0] || static_cast<size_t>(bound[1]) > seq_len) {
            throw std::invalid_argument("Gemma4Model multimodal span out of sequence range");
        }
        spans.push_back({
            grid[0],
            static_cast<size_t>(grid[1]),
            static_cast<size_t>(grid[2]),
            static_cast<size_t>(bound[0]),
            static_cast<size_t>(bound[1]),
        });
    }

    auto llm_input_ids = infinilm::runtime::Tensor::empty(runtime, input_ids->shape(), input_ids->dtype());
    infinilm::execution::submit<infini::ops::Copy>(
        runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
        input_ids, false, llm_input_ids);
    for (const auto &s : spans) {
        auto id_slice = llm_input_ids->narrow({{1, s.start, s.end - s.start}});
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
            id_slice, static_cast<double>(cfg_.pad_token_id), id_slice);
    }

    auto inputs_embeds = language_model_->scale_inputs_embeds(
        runtime, language_model_->embed_tokens_unscaled(runtime, llm_input_ids));

    const char *batch = spans.size() > 1 ? std::getenv("INFINILM_GEMMA4_VISION_BATCH") : nullptr;
    using DeviceType = infinilm::runtime::Device::Type;
    const auto device = runtime.device().type();
    const bool pair_images = batch && std::strcmp(batch, "1") == 0
                          && (device == DeviceType::kMetax || device == DeviceType::kMars || device == DeviceType::kNvidia)
                          && vcfg_.dtype == infinilm::runtime::DataType::kBFloat16
                          && vcfg_.num_attention_heads > 0
                          && vcfg_.num_attention_heads == vcfg_.num_key_value_heads;
    auto can_pair = [&](size_t i) {
        const auto &a = spans[i];
        const auto &b = spans[i + 1];
        if (b.modality != 1 || a.d1 != b.d1 || a.d2 != b.d2 || a.end > b.start
            || a.end - a.start != b.end - b.start
            || a.d1 == 0 || a.d2 == 0 || a.d1 > 1024 || a.d2 > 1024) {
            return false;
        }
        const size_t patches = a.d1 * a.d2;
        // Limit the score allocation to 512 MiB even for high resolutions.
        constexpr size_t max_scores = (512ULL << 20) / sizeof(uint16_t);
        if (patches > max_scores / 2 / vcfg_.num_attention_heads / patches) {
            return false;
        }
        for (size_t j = i; j <= i + 1; ++j) {
            const auto &pixels = mm_tensors[j];
            const auto &positions = mm_positions[j];
            if (!pixels || !positions || pixels->ndim() != 2 || pixels->size(0) != patches || pixels->size(1) != 3 * vcfg_.patch_size * vcfg_.patch_size
                || positions->ndim() != 2 || positions->size(0) != patches || positions->size(1) != 2
                || pixels->dtype() != vcfg_.dtype || positions->dtype() != infinilm::runtime::DataType::kInt64
                || pixels->device() != runtime.device() || positions->device() != runtime.device()
                || !pixels->is_contiguous() || !positions->is_contiguous()) {
                return false;
            }
        }
        return true;
    };

    std::vector<std::pair<size_t, size_t>> vision_spans;
    for (size_t i = 0; i < spans.size(); ++i) {
        const auto &s = spans[i];
        const size_t span_len = s.end - s.start;
        if (s.modality == 1) {
            if (!vision_tower_ || !embed_vision_) {
                throw std::runtime_error("Gemma4 image input received but vision_config is disabled");
            }
            const bool paired = pair_images && i + 1 < spans.size() && can_pair(i);
            const size_t count = paired ? 2 : 1;
            auto vis_hidden = paired ? vision_tower_->forward(runtime, pack_image_pair(runtime, mm_tensors, i),
                                                              pack_image_pair(runtime, mm_positions, i), s.d1, s.d2, count)
                                     : vision_tower_->forward(runtime, mm_tensors[i], mm_positions[i], s.d1, s.d2);
            if (vis_hidden->size(0) != count * span_len) {
                throw std::runtime_error("Gemma4 image feature length does not match image token span");
            }
            for (size_t slot = 0; slot < count; ++slot) {
                const auto &span = spans[i + slot];
                auto features = paired ? vis_hidden->narrow({{0, slot * span_len, span_len}}) : vis_hidden;
                auto src = embed_vision_->forward(runtime, features);
                auto dst = inputs_embeds->narrow({{1, span.start, span_len}});
                infinilm::execution::submit<infini::ops::Copy>(
                    runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
                    src->view({1, span_len, cfg_.hidden_size}), false, dst);
                if (cfg_.use_bidirectional_attention == "vision") {
                    vision_spans.emplace_back(span.start, span.end);
                }
            }
            i += count - 1;
        } else if (s.modality == 2) {
            if (!audio_tower_ || !embed_audio_) {
                throw std::runtime_error("Gemma4 audio input received but audio_config is disabled");
            }
            auto aud_hidden = audio_tower_->forward(runtime, mm_tensors[i], s.d1);
            auto aud_emb = embed_audio_->forward(runtime, aud_hidden);
            if (aud_emb->size(0) != span_len) {
                throw std::runtime_error("Gemma4 audio feature length (" + std::to_string(aud_emb->size(0))
                                         + ") does not match audio token span (" + std::to_string(span_len) + ")");
            }
            auto dst = inputs_embeds->narrow({{1, s.start, span_len}});
            infinilm::execution::submit<infini::ops::Copy>(
                runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
                aud_emb->view({1, span_len, cfg_.hidden_size}), false, dst);
        } else {
            throw std::runtime_error("Gemma4Model unsupported multimodal modality id: " + std::to_string(s.modality));
        }
    }

    infinilm::runtime::Tensor per_layer_inputs;
    if (cfg_.hidden_size_per_layer_input > 0) {
        per_layer_inputs = language_model_->compute_per_layer_inputs(
            runtime, llm_input_ids, inputs_embeds);
    }

    return language_model_->forward_from_embeds(
        input.position_ids.value(), inputs_embeds, per_layer_inputs, forward_context, vision_spans);
}

Gemma4ForConditionalGeneration::Gemma4ForConditionalGeneration(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const infinilm::engine::distributed::RankInfo &rank,
    infinilm::backends::AttentionBackend attention_backend,
    const infinilm::layers::moe::EPConfig &ep) {
    models::validate_runtime_construction(model_config, runtime, rank);
    model_config_ = model_config;
    cfg_ = parse_gemma4_text_config(*model_config);
    vcfg_ = parse_gemma4_vision_config(*model_config);
    acfg_ = parse_gemma4_audio_config(*model_config);
    tp_rank_ = rank.tp_rank;
    tp_size_ = rank.tp_size;
    pp_stage_ = rank.pp_stage;
    pp_size_ = rank.pp_size;
    tp_comm_ = rank.comm;

    model_ = this->bind_child(
        "model",
        std::make_shared<Gemma4Model>(runtime, cfg_, vcfg_, acfg_, rank, attention_backend, ep));
    if (!cfg_.tie_word_embeddings && (pp_size_ == 1 || pp_stage_ + 1 == pp_size_)) {
        lm_head_ = this->bind_child(
            "lm_head",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, cfg_.hidden_size, cfg_.vocab_size, false, cfg_.dtype));
    }

    if (cfg_.final_logit_softcapping > 0.0) {
        neg_softcap_ = infinilm::runtime::Tensor::empty(runtime, {1}, cfg_.dtype);
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
            neg_softcap_, -cfg_.final_logit_softcapping, neg_softcap_);
    }

    int32_t shift_value = -1;
    auto shift_host = infinilm::runtime::Tensor::from_blob(
        &shift_value, {1}, infinilm::runtime::DataType::kInt32,
        infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
    last_token_shift_ = infinilm::runtime::Tensor::empty(runtime, {1}, infinilm::runtime::DataType::kInt32);
    last_token_shift_->copy_from(runtime, shift_host);
    runtime.syncStream();
}

infinilm::InfinilmModel::Output Gemma4ForConditionalGeneration::forward(
    const Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    auto hidden_states = model_->forward(input, forward_context);
    if (pp_size_ > 1 && pp_stage_ + 1 != pp_size_) {
        return {infinilm::runtime::Tensor{}, hidden_states};
    }

    auto lm_head_input = hidden_states;
    if (!input.sample_all_positions && input.input_offsets.has_value()) {
        const size_t num_requests = input.input_offsets.value()->numel() - 1;
        const bool is_packed_prefill = hidden_states->ndim() == 3
                                    && hidden_states->size(0) == 1
                                    && hidden_states->size(1) > num_requests;
        if (is_packed_prefill) {
            auto end_offsets = input.input_offsets.value()->narrow({{0, 1, num_requests}});
            auto last_token_positions = infinilm::runtime::Tensor::empty(
                runtime, end_offsets->shape(), end_offsets->dtype());
            infinilm::execution::submit<infini::ops::Add>(
                runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
                end_offsets, last_token_shift_, last_token_positions);
            INFINILM_TRACE_OP(Add, last_token_positions);
            auto packed_hidden = hidden_states->view({hidden_states->size(1), hidden_states->size(2)});
            auto gathered_hidden = infinilm::runtime::Tensor::empty(
                runtime, {num_requests, hidden_states->size(2)}, packed_hidden->dtype());
            infinilm::execution::submit<infini::ops::Embedding>(
                runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
                last_token_positions, packed_hidden, gathered_hidden);
            INFINILM_TRACE_OP(Embedding, gathered_hidden);
            lm_head_input = gathered_hidden->view({1, num_requests, hidden_states->size(2)});
        }
    }

    const auto apply_softcap_inplace = [&](infinilm::runtime::Tensor &target) {
        if (cfg_.final_logit_softcapping <= 0.0) {
            return;
        }
        const double cap = cfg_.final_logit_softcapping;
        const auto dev_type = runtime.device().type();
#if defined(INFINI_OPS_BASE_LOGIT_SOFTCAP_H_)
        const auto *softcap = std::getenv("INFINILM_GEMMA4_BF16_SOFTCAP");
        if (cfg_.enable_moe_block && dev_type == infinilm::runtime::Device::Type::kMetax
            && target->dtype() == infinilm::runtime::DataType::kBFloat16
            && softcap && std::strcmp(softcap, "1") == 0
            && !infini::ops::LogitSoftcap::active_implementation_indices(dev_type).empty()) {
            infinilm::execution::submit<infini::ops::LogitSoftcap>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::LogitSoftcap::DefaultConfig(dev_type),
                target, static_cast<float>(cap), target);
            return;
        }
#endif
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infini::ops::Mul::DefaultConfig(dev_type),
            target, 2.0 / cap, target);
        infinilm::execution::submit<infini::ops::Sigmoid>(
            runtime, infini::ops::Sigmoid::DefaultConfig(dev_type),
            target, target);
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infini::ops::Mul::DefaultConfig(dev_type),
            target, 2.0 * cap, target);
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infini::ops::Add::DefaultConfig(dev_type),
            target, neg_softcap_, target);
    };

    infinilm::runtime::Tensor logits;
    if (!lm_head_ && cfg_.tie_word_embeddings && tp_size_ > 1 && tp_comm_ != nullptr
        && cfg_.vocab_size % static_cast<size_t>(tp_size_) == 0
        && lm_head_input->ndim() == 3 && lm_head_input->size(0) == 1 && lm_head_input->size(1) == 1) {
        const size_t local_vocab = cfg_.vocab_size / static_cast<size_t>(tp_size_);
        auto local_w = model_->embed_tokens_weight()->narrow(
            {{0, static_cast<size_t>(tp_rank_) * local_vocab, local_vocab}});
        auto local_logits = infinilm::layers::linear::dense_projection(
            runtime, lm_head_input, local_w,
            std::nullopt, 1.0F, std::nullopt, false);
        apply_softcap_inplace(local_logits);
        logits = infinilm::runtime::Tensor::empty(
            runtime, {1, 1, cfg_.vocab_size}, local_logits->dtype());
        infinilm::engine::distributed::allgather_(runtime, logits, local_logits, tp_comm_);
    } else {
        logits = lm_head_
                   ? lm_head_->forward(runtime, lm_head_input)
                   : infinilm::layers::linear::dense_projection(
                         runtime, lm_head_input, model_->embed_tokens_weight(),
                         std::nullopt, 1.0F, std::nullopt, false);
        apply_softcap_inplace(logits);
    }

    return {logits, hidden_states};
}

std::vector<size_t> Gemma4ForConditionalGeneration::single_row_decode_layout() const {
    using Device = infinilm::runtime::Device;
    const auto device = model_->embed_tokens_weight()->device().type();
    if ((device != Device::Type::kMars && device != Device::Type::kMetax)
        || cfg_.dtype != infinilm::runtime::DataType::kBFloat16
        || cfg_.enable_moe_block || tp_size_ != 1 || pp_size_ != 1) {
        return {};
    }
    std::vector<size_t> dims(cfg_.num_hidden_layers, 0);
    for (size_t i = 0; i < cfg_.first_kv_shared_layer_idx; ++i) {
        dims[i] = cfg_.layer_head_dim(i);
    }
    return dims;
}

void Gemma4ForConditionalGeneration::reset_cache(
    const infinilm::cache::CacheConfig *cache_config,
    infinilm::global_state::ForwardContext &forward_context,
    infinilm::backends::AttentionBackend attention_backend,
    const infinilm::engine::distributed::RankInfo &rank) {
    infinilm::cache::validate_backend_cache_config(cache_config, attention_backend);
    if (nullptr == cache_config) {
        InfinilmModel::reset_cache(nullptr, forward_context, attention_backend, rank);
        return;
    }
    if (attention_backend != infinilm::backends::AttentionBackend::STATIC_ATTN) {
        throw std::runtime_error("Gemma4 currently supports STATIC_ATTN (--attn=default)");
    }
    auto &runtime = forward_context.require_runtime();
    infinilm::cache::validate_cache_runtime(runtime, rank);
    const auto *static_cfg = dynamic_cast<const infinilm::cache::StaticKVCacheConfig *>(cache_config);
    if (nullptr == static_cfg) {
        throw std::runtime_error("Gemma4 reset_cache requires StaticKVCacheConfig");
    }

    const auto kv_cache_dtype = model_config_->get_kv_cache_dtype();
    if (kv_cache_dtype != cfg_.dtype) {
        throw std::invalid_argument("Gemma4 requires the KV cache to use the model dtype.");
    }
    cache_config_ = cache_config->unique_copy();
    auto &kv_cache_vec = forward_context.kv_cache_vec;
    kv_cache_vec.clear();
    kv_cache_vec.resize(cfg_.num_hidden_layers);

    const size_t local_begin = pp_size_ > 1 ? model_->local_layer_begin() : 0;
    const size_t local_end = pp_size_ > 1 ? model_->local_layer_end() : cfg_.first_kv_shared_layer_idx;
    for (size_t i = local_begin; i < local_end && i < cfg_.first_kv_shared_layer_idx; ++i) {
        const size_t head_dim = cfg_.layer_head_dim(i);
        const size_t kv_heads = cfg_.layer_num_kv_heads(i);
        kv_cache_vec[i] = infinilm::cache::StaticKVCache::create_layer_kv_cache(
            runtime, rank, head_dim, head_dim, kv_heads, kv_heads,
            cfg_.max_position_embeddings, kv_cache_dtype, *static_cfg);
    }
}

} // namespace infinilm::models::gemma4

namespace {
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    gemma4,
    infinilm::models::gemma4::Gemma4ForConditionalGeneration,
    infinilm::models::gemma4::create_gemma4_model_config);
} // namespace
