#pragma once

#include "../../layers/common_modules.hpp"
#include "gemma4_text.hpp"
#include <memory>

namespace infinilm::models::gemma4 {

// Gemma4 text tower (the language model of Gemma4ForConditionalGeneration).
//
// Supported subset: text-only, tp=1, pp=1, MoE block disabled. The vision and
// audio towers are not implemented; their checkpoint keys are simply unused.
class Gemma4ForConditionalGeneration : public InfinilmModel {
public:
    Gemma4ForConditionalGeneration(infinilm::runtime::Runtime &runtime,
                                   std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                   const engine::distributed::RankInfo &rank_info,
                                   backends::AttentionBackend attention_backend,
                                   const layers::moe::EPConfig &ep_config);

    Output forward(const Input &input,
                   global_state::ForwardContext &forward_context) const override;

    // Gemma4 mixes 256-dim sliding layers with 512-dim full layers, so the
    // default uniform-shape cache allocation cannot be used. Layers that share
    // KV reuse the source layer's cache storage.
    void reset_cache(const cache::CacheConfig *cache_config,
                     global_state::ForwardContext &forward_context,
                     backends::AttentionBackend attention_backend,
                     const engine::distributed::RankInfo &rank_info) override;

private:
    std::shared_ptr<Gemma4Model> model_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> lm_head_;
};

} // namespace infinilm::models::gemma4
