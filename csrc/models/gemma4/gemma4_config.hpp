#pragma once

#include "../../config/model_config.hpp"
#include <memory>
#include <runtime/dtype.hpp>
#include <string>
#include <vector>

namespace infinilm::models::gemma4 {

struct Gemma4RopeParams {
    double theta{10000.0};
    std::string rope_type{"default"};
    double partial_rotary_factor{1.0};
    double factor{1.0};
};

struct Gemma4TextConfigData {
    size_t num_hidden_layers{0};
    size_t hidden_size{0};
    size_t intermediate_size{0};
    size_t vocab_size{0};
    size_t max_position_embeddings{0};
    double rms_norm_eps{1e-6};

    size_t num_attention_heads{0};
    size_t num_key_value_heads{0};
    size_t head_dim{0};
    size_t global_head_dim{0};
    bool attention_k_eq_v{false};
    size_t num_global_key_value_heads{0};
    bool attention_bias{false};

    std::vector<std::string> layer_types;
    size_t sliding_window{512};

    size_t num_kv_shared_layers{0};
    size_t first_kv_shared_layer_idx{0};
    bool use_double_wide_mlp{false};

    size_t hidden_size_per_layer_input{0};
    size_t vocab_size_per_layer_input{0};

    bool enable_moe_block{false};
    size_t num_experts{0};
    size_t top_k_experts{0};
    size_t moe_intermediate_size{0};

    double final_logit_softcapping{0.0};
    bool tie_word_embeddings{true};
    int64_t pad_token_id{0};
    int64_t image_token_id{258880};
    int64_t audio_token_id{258881};
    int64_t video_token_id{258884};
    std::string use_bidirectional_attention;

    infinilm::runtime::DataType dtype{infinilm::runtime::DataType::kBFloat16};
    Gemma4RopeParams sliding_rope;
    Gemma4RopeParams full_rope;

    bool is_sliding(size_t layer_idx) const;
    bool is_kv_shared(size_t layer_idx) const;
    size_t kv_source_layer(size_t layer_idx) const;
    size_t layer_head_dim(size_t layer_idx) const;
    bool layer_use_k_eq_v(size_t layer_idx) const;
    size_t layer_num_kv_heads(size_t layer_idx) const;
    size_t layer_intermediate_size(size_t layer_idx) const;
};

struct Gemma4VisionConfigData {
    bool enabled{false};
    size_t hidden_size{0};
    size_t intermediate_size{0};
    size_t num_hidden_layers{0};
    size_t num_attention_heads{0};
    size_t num_key_value_heads{0};
    size_t head_dim{0};
    size_t patch_size{16};
    size_t pooling_kernel_size{3};
    size_t position_embedding_size{10240};
    double rms_norm_eps{1e-6};
    double rope_theta{100.0};
    bool use_clipped_linears{false};
    bool standardize{false};
    infinilm::runtime::DataType dtype{infinilm::runtime::DataType::kBFloat16};
};

struct Gemma4AudioConfigData {
    bool enabled{false};
    size_t hidden_size{1024};
    size_t num_hidden_layers{12};
    size_t num_attention_heads{8};
    size_t output_proj_dims{1536};
    size_t conv_kernel_size{5};
    size_t attention_chunk_size{12};
    size_t attention_context_left{13};
    size_t attention_context_right{0};
    double attention_logit_cap{50.0};
    double attention_invalid_logits_value{-1e9};
    double residual_weight{0.5};
    double rms_norm_eps{1e-6};
    size_t input_feat_size{128};
    std::vector<size_t> subsampling_conv_channels{128, 32};
    bool use_clipped_linears{true};
    infinilm::runtime::DataType dtype{infinilm::runtime::DataType::kBFloat16};
};

Gemma4TextConfigData parse_gemma4_text_config(const infinilm::config::ModelConfig &model_config);

Gemma4VisionConfigData parse_gemma4_vision_config(const infinilm::config::ModelConfig &model_config);

Gemma4AudioConfigData parse_gemma4_audio_config(const infinilm::config::ModelConfig &model_config);

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config);

} // namespace infinilm::models::gemma4
