#pragma once

#include "../../backends/attention_backends.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../infinilm_model.hpp"
#include "gemma4_audio.hpp"
#include "gemma4_config.hpp"
#include "gemma4_text.hpp"
#include "gemma4_vision.hpp"
#include <memory>

namespace infinilm::models::gemma4 {

class Gemma4Model : public infinilm::weights::ModelWeights {
public:
    Gemma4Model(infinilm::runtime::Runtime &runtime,
                const Gemma4TextConfigData &cfg,
                const Gemma4VisionConfigData &vcfg,
                const Gemma4AudioConfigData &acfg,
                const infinilm::engine::distributed::RankInfo &rank,
                infinilm::backends::AttentionBackend attention_backend,
                const infinilm::layers::moe::EPConfig &ep);

    infinilm::runtime::Tensor forward(const infinilm::InfinilmModel::Input &input,
                                      infinilm::global_state::ForwardContext &forward_context) const;

    infinilm::runtime::Tensor embed_tokens_weight() const { return language_model_->embed_tokens_weight(); }
    size_t local_layer_begin() const { return language_model_->local_layer_begin(); }
    size_t local_layer_end() const { return language_model_->local_layer_end(); }

private:
    Gemma4TextConfigData cfg_;
    Gemma4VisionConfigData vcfg_;
    Gemma4AudioConfigData acfg_;
    size_t pp_size_{1};
    size_t pp_stage_{0};
    std::shared_ptr<Gemma4TextModel> language_model_;
    std::shared_ptr<Gemma4VisionModel> vision_tower_;
    std::shared_ptr<Gemma4MultimodalEmbedder> embed_vision_;
    std::shared_ptr<Gemma4AudioModel> audio_tower_;
    std::shared_ptr<Gemma4MultimodalEmbedder> embed_audio_;
};

class Gemma4ForConditionalGeneration : public infinilm::InfinilmModel {
public:
    Gemma4ForConditionalGeneration(infinilm::runtime::Runtime &runtime,
                                   std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                   const infinilm::engine::distributed::RankInfo &rank,
                                   infinilm::backends::AttentionBackend attention_backend,
                                   const infinilm::layers::moe::EPConfig &ep);

    std::vector<size_t> single_row_decode_layout() const override;
    bool needs_static_prefill_metadata() const override { return true; }

    Output forward(const Input &input,
                   infinilm::global_state::ForwardContext &forward_context) const override;

    void reset_cache(const infinilm::cache::CacheConfig *cache_config,
                     infinilm::global_state::ForwardContext &forward_context,
                     infinilm::backends::AttentionBackend attention_backend,
                     const infinilm::engine::distributed::RankInfo &rank) override;

private:
    Gemma4TextConfigData cfg_;
    Gemma4VisionConfigData vcfg_;
    Gemma4AudioConfigData acfg_;
    int tp_rank_{0};
    int tp_size_{1};
    int pp_stage_{0};
    int pp_size_{1};
    infinicclComm_t tp_comm_{nullptr};
    std::shared_ptr<Gemma4Model> model_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> lm_head_;
    infinilm::runtime::Tensor neg_softcap_;
    infinilm::runtime::Tensor last_token_shift_;
};

} // namespace infinilm::models::gemma4
