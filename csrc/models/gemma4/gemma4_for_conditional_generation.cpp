#include "gemma4_for_conditional_generation.hpp"

#include "../../cache/kv_cache.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/linear/linear.hpp"
#include "../models_registry.hpp"
#include "gemma4_config.hpp"
#include "runtime/runtime.hpp"
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4 {

using infinilm::runtime::Device;
using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

Gemma4ForConditionalGeneration::Gemma4ForConditionalGeneration(
    Runtime &runtime, std::shared_ptr<config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info, backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    if (rank_info.tp_size != 1 || rank_info.pp_size != 1) {
        throw std::invalid_argument(
            "Gemma4 requires tp=1 and pp=1: 8 query heads and 1 KV head cannot be split across 3 ranks, "
            "and this port does not implement pipeline stages");
    }
    if (attention_backend != backends::AttentionBackend::STATIC_ATTN
        && attention_backend != backends::AttentionBackend::PAGED_ATTN) {
        throw std::invalid_argument("Gemma4 supports static or paged attention caches only");
    }
    model_config_ = model_config;
    const auto &dtype = model_config->get_dtype();
    const size_t hidden_size = model_config->get<size_t>("hidden_size");
    const size_t vocab_size = model_config->get<size_t>("vocab_size");

    try {
        model_ = std::make_shared<Gemma4Model>(runtime, model_config, rank_info,
                                               attention_backend, ep_config);
        this->bind_child("model", model_);
        // Gemma4 ties lm_head to the token embedding; the loader copies
        // embed_tokens.weight into this parameter when the checkpoint omits it.
        lm_head_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, hidden_size, vocab_size, false, dtype);
        this->bind_child("lm_head", lm_head_);
        if (runtime.device().type() != Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

InfinilmModel::Output Gemma4ForConditionalGeneration::forward(
    const Input &input, global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    auto hidden_states = model_->forward(input, forward_context);
    auto logits = lm_head_->forward(runtime, hidden_states);
    return {logits, hidden_states};
}

void Gemma4ForConditionalGeneration::reset_cache(
    const cache::CacheConfig *cache_config, global_state::ForwardContext &forward_context,
    backends::AttentionBackend attention_backend,
    const engine::distributed::RankInfo &rank_info) {
    cache::validate_backend_cache_config(cache_config, attention_backend);
    if (cache_config == nullptr) {
        InfinilmModel::reset_cache(nullptr, forward_context, attention_backend, rank_info);
        return;
    }
    auto &runtime = forward_context.require_runtime();
    cache::validate_cache_runtime(runtime, rank_info);
    const auto *static_config = dynamic_cast<const cache::StaticKVCacheConfig *>(cache_config);
    const auto *paged_config = dynamic_cast<const cache::PagedKVCacheConfig *>(cache_config);
    if (attention_backend == backends::AttentionBackend::STATIC_ATTN && static_config == nullptr) {
        throw std::invalid_argument("Gemma4 static cache requires a StaticKVCacheConfig");
    }
    if (attention_backend == backends::AttentionBackend::PAGED_ATTN && paged_config == nullptr) {
        throw std::invalid_argument("Gemma4 paged cache requires a PagedKVCacheConfig");
    }

    cache_config_ = cache_config->unique_copy();
    const auto &geometries = model_->geometries();
    const auto &dtype = model_config_->get_kv_cache_dtype();
    const size_t max_positions = model_config_->get<size_t>("max_position_embeddings");

    std::vector<Tensor> caches(geometries.size());
    try {
        for (size_t i = 0; i < geometries.size(); ++i) {
            const auto &geometry = geometries[i];
            if (attention_backend == backends::AttentionBackend::STATIC_ATTN) {
                caches[i] = cache::StaticKVCache::create_layer_kv_cache(
                    runtime, rank_info, geometry.head_dim, geometry.head_dim,
                    geometry.kv_heads, geometry.kv_heads, max_positions, dtype, *static_config);
            } else {
                caches[i] = cache::PagedKVCache::create_layer_kv_cache(
                    runtime, rank_info, geometry.head_dim, geometry.head_dim,
                    geometry.kv_heads, geometry.kv_heads, dtype, *paged_config);
            }
        }
        // KV-sharing layers read the source layer's cache storage, which keeps
        // the geometry consistent without any extra device memory.
        for (size_t i = 0; i < geometries.size(); ++i) {
            if (geometries[i].kv_shared) {
                caches[i] = caches[geometries[i].kv_source];
            }
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }

    auto &kv_cache_vec = forward_context.kv_cache_vec;
    kv_cache_vec.clear();
    kv_cache_vec = std::move(caches);
}

} // namespace infinilm::models::gemma4

namespace {

INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    gemma4,
    infinilm::models::gemma4::Gemma4ForConditionalGeneration,
    infinilm::models::gemma4::create_gemma4_model_config);

} // namespace
