#include "gemma4_config.hpp"

#include "../../config/model_config.hpp"
#include "../models_registry.hpp"
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinilm::models::gemma4 {

std::shared_ptr<config::ModelConfig> create_gemma4_model_config(
    std::shared_ptr<config::ModelConfig> model_config) {
    if (!model_config) {
        throw std::invalid_argument("Gemma4 configuration is required");
    }
    auto &json = model_config->get_config_json();
    if (!json.contains("model_type") || json.at("model_type").get<std::string>() != "gemma4") {
        throw std::runtime_error("infinilm::models::gemma4: model_type is not gemma4");
    }
    if (!json.contains("text_config") || !json.at("text_config").is_object()) {
        throw std::invalid_argument("Gemma4 requires a text_config object");
    }

    // The engine reads a flat config, so promote the text-tower fields. The
    // multimodal towers (audio/vision) are not implemented.
    const nlohmann::json text = json.at("text_config");
    for (auto it = text.begin(); it != text.end(); ++it) {
        if (it.key() == "model_type") {
            continue;
        }
        json[it.key()] = it.value();
    }

    if (!json.contains("layer_types")) {
        const size_t layers = model_config->get<size_t>("num_hidden_layers");
        std::vector<std::string> layer_types(layers, "sliding_attention");
        for (size_t i = 0; i < layers; ++i) {
            if ((i + 1) % 6 == 0) {
                layer_types[i] = "full_attention";
            }
        }
        if (!layer_types.empty()) {
            layer_types.back() = "full_attention";
        }
        json["layer_types"] = layer_types;
    }
    if (!json.contains("global_head_dim")) {
        json["global_head_dim"] = model_config->get<size_t>("head_dim");
    }
    if (!json.contains("num_kv_shared_layers")) {
        json["num_kv_shared_layers"] = 0;
    }
    if (!json.contains("use_double_wide_mlp")) {
        json["use_double_wide_mlp"] = false;
    }
    if (!json.contains("hidden_size_per_layer_input")) {
        json["hidden_size_per_layer_input"] = 0;
    }

    const auto &rope_parameters = json.contains("rope_parameters") && json.at("rope_parameters").is_object()
                                    ? json.at("rope_parameters")
                                    : nlohmann::json::object();
    const auto rope_field = [&rope_parameters](const char *type, const char *key,
                                               double fallback) -> nlohmann::json {
        if (rope_parameters.contains(type) && rope_parameters.at(type).is_object()
            && rope_parameters.at(type).contains(key)) {
            return rope_parameters.at(type).at(key);
        }
        return nlohmann::json(fallback);
    };
    json["gemma4_sliding_rope_theta"] = rope_field("sliding_attention", "rope_theta", 10000.0);
    json["gemma4_full_rope_theta"] = rope_field("full_attention", "rope_theta", 1000000.0);
    json["gemma4_full_partial_rotary_factor"] = rope_field("full_attention", "partial_rotary_factor", 0.25);

    const std::string activation = model_config->get_or<std::string>(
        {"hidden_activation"}, "gelu_pytorch_tanh");
    if (activation != "gelu_pytorch_tanh" && activation != "gelu_tanh") {
        throw std::invalid_argument("Gemma4 implements only the GELU-tanh activation");
    }
    if (model_config->get_or<bool>({"enable_moe_block"}, false)) {
        throw std::invalid_argument("Gemma4 MoE block is not implemented");
    }
    if (model_config->get_or<std::string>({"use_bidirectional_attention"}, "causal") != "causal") {
        throw std::invalid_argument("Gemma4 non-causal bidirectional attention is not implemented");
    }

    for (const char *key : {"hidden_size", "vocab_size", "num_hidden_layers", "head_dim",
                            "num_attention_heads", "num_key_value_heads", "intermediate_size",
                            "max_position_embeddings"}) {
        if (model_config->get<int64_t>(key) <= 0) {
            throw std::invalid_argument(std::string("Gemma4 requires positive ") + key);
        }
    }
    const double epsilon = model_config->get<double>("rms_norm_eps");
    if (!std::isfinite(epsilon) || epsilon <= 0) {
        throw std::invalid_argument("Gemma4 requires a valid rms_norm_eps");
    }
    const auto heads = model_config->get<size_t>("num_attention_heads");
    const auto kv_heads = model_config->get<size_t>("num_key_value_heads");
    if (heads % kv_heads != 0) {
        throw std::invalid_argument("Gemma4 GQA geometry is invalid");
    }
    return model_config;
}

} // namespace infinilm::models::gemma4
