#pragma once

#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/submit.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_config.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace infinilm::models::gemma4 {

struct Gemma4RouterOutput {
    size_t num_tokens{0};
    size_t top_k{0};
    infinilm::runtime::Tensor device_scores;
    infinilm::runtime::Tensor device_ids;
    std::vector<float> topk_weights;
    std::vector<int32_t> topk_indices;
};

/// Gemma 4 top-k MoE router (`Gemma4TextRouter`), executing unscaled RMSNorm,
/// learned routing projection, and native TopkSoftmax, with
/// `per_expert_scale` applied to selected expert weights.
class Gemma4TextRouter : public infinilm::weights::ModelWeights {
public:
    Gemma4TextRouter(infinilm::runtime::Runtime &runtime, const Gemma4TextConfigData &cfg);

    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

    Gemma4RouterOutput forward(infinilm::runtime::Runtime &runtime,
                               const infinilm::runtime::Tensor &hidden_states_2d,
                               const infinilm::runtime::Tensor &expert_weight,
                               infinilm::runtime::Tensor &expert_input) const;

private:
    size_t hidden_size_{0};
    size_t num_experts_{0};
    size_t top_k_experts_{0};
    double rms_norm_eps_{1e-6};
    double scalar_root_size_{1.0};
    infinilm::runtime::DataType dtype_{infinilm::runtime::DataType::kBFloat16};

    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> proj_;
    infinilm::weights::Weight scale_;
    infinilm::weights::Weight per_expert_scale_;

    infinilm::runtime::Tensor norm_ones_;
    infinilm::runtime::Tensor per_expert_scale_f32_;
};

/// Gemma 4 routed expert bank (`Gemma4TextExperts`) backed by packed 3D weights
/// (`gate_up_proj`, `down_proj`), using native RoutedExperts on Mars and MetaX.
/// CPU and NVIDIA retain the grouped reference path with host-side routing.
class Gemma4TextExperts : public infinilm::weights::ModelWeights {
public:
    Gemma4TextExperts(infinilm::runtime::Runtime &runtime, const Gemma4TextConfigData &cfg,
                      const infinilm::engine::distributed::RankInfo &rank, const infinilm::runtime::Tensor &expert_map);

    bool can_pair_decode(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &input) const;

    // With a local shared projection, also replace it with its global sum.
    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states_2d,
                                      const Gemma4RouterOutput &routing,
                                      infinilm::runtime::Tensor *shared_partial = nullptr) const;

private:
    size_t num_experts_{0};
    size_t hidden_size_{0};
    size_t moe_intermediate_size_{0};
    size_t top_k_experts_{0};
    infinilm::runtime::DataType dtype_{infinilm::runtime::DataType::kBFloat16};

    infinicclComm_t tp_comm_{nullptr};
    infinilm::runtime::Tensor expert_map_;
    infinilm::weights::Weight gate_up_proj_;
    infinilm::weights::Weight down_proj_;
    infinilm::runtime::Tensor ones_k_;
    infini::ops::GemmConfig gemm_config_{infini::ops::GemmConfig::Fp32Precision::DefaultFast};
};

} // namespace infinilm::models::gemma4
