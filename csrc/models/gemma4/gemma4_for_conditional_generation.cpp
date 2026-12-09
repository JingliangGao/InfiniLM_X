#include "gemma4_for_conditional_generation.hpp"

#include "../../cache/kv_cache.hpp"
#include "../../execution/submit.hpp"
#include "../../global_state/global_state.hpp"
#include "../models_registry.hpp"
#include "runtime/runtime.hpp"
#include <stdexcept>

namespace infinilm::models::gemma4 {

Gemma4Model::Gemma4Model(infinilm::runtime::Runtime &runtime,
                         const Gemma4TextConfigData &cfg,
                         const infinilm::engine::distributed::RankInfo &rank,
                         infinilm::backends::AttentionBackend attention_backend) {
    language_model_ = this->bind_child(
        "language_model",
        std::make_shared<Gemma4TextModel>(runtime, cfg, rank, attention_backend));
}

infinilm::runtime::Tensor Gemma4Model::forward(
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    return language_model_->forward(input, forward_context);
}

Gemma4ForConditionalGeneration::Gemma4ForConditionalGeneration(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const infinilm::engine::distributed::RankInfo &rank,
    infinilm::backends::AttentionBackend attention_backend,
    const infinilm::layers::moe::EPConfig &) {
    models::validate_runtime_construction(model_config, runtime, rank);
    model_config_ = model_config;
    cfg_ = parse_gemma4_text_config(*model_config);

    model_ = this->bind_child(
        "model",
        std::make_shared<Gemma4Model>(runtime, cfg_, rank, attention_backend));
    lm_head_ = this->bind_child(
        "lm_head",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, cfg_.hidden_size, cfg_.vocab_size, false, cfg_.dtype));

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

    auto logits = lm_head_->forward(runtime, lm_head_input);
    if (cfg_.final_logit_softcapping > 0.0) {
        const double cap = cfg_.final_logit_softcapping;
        auto scaled = infinilm::runtime::Tensor::empty(runtime, logits->shape(), logits->dtype());
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
            logits, 2.0 / cap, scaled);

        auto sig = infinilm::runtime::Tensor::empty(runtime, logits->shape(), logits->dtype());
        infinilm::execution::submit<infini::ops::Sigmoid>(
            runtime, infini::ops::Sigmoid::DefaultConfig(runtime.device().type()),
            scaled, sig);

        auto mul_out = infinilm::runtime::Tensor::empty(runtime, logits->shape(), logits->dtype());
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
            sig, 2.0 * cap, mul_out);

        auto capped = infinilm::runtime::Tensor::empty(runtime, logits->shape(), logits->dtype());
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
            mul_out, neg_softcap_, capped);
        logits = capped;
    }

    return {logits, hidden_states};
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
    cache_config_ = cache_config->unique_copy();

    const auto *static_cfg = dynamic_cast<const infinilm::cache::StaticKVCacheConfig *>(cache_config);
    if (nullptr == static_cfg) {
        throw std::runtime_error("Gemma4 reset_cache requires StaticKVCacheConfig");
    }

    const auto kv_cache_dtype = model_config_->get_kv_cache_dtype();
    auto &kv_cache_vec = forward_context.kv_cache_vec;
    kv_cache_vec.clear();
    kv_cache_vec.resize(cfg_.num_hidden_layers);

    for (size_t i = 0; i < cfg_.first_kv_shared_layer_idx; ++i) {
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
