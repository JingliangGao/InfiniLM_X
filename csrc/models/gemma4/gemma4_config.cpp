#include "gemma4_config.hpp"

#include "../../utils.hpp"
#include <stdexcept>

namespace infinilm::models::gemma4 {
namespace {

const nlohmann::json &resolve_text_json(const nlohmann::json &root) {
    if (root.contains("text_config") && root["text_config"].is_object()) {
        return root["text_config"];
    }
    return root;
}

template <typename T>
T get_required(const nlohmann::json &obj, const char *key, const char *ctx) {
    if (!obj.contains(key) || obj.at(key).is_null()) {
        throw std::invalid_argument(std::string("Gemma4 config missing required key `") + key + "` in `" + ctx + "`");
    }
    return obj.at(key).get<T>();
}

template <typename T>
T get_optional(const nlohmann::json &obj, const char *key, const T &fallback) {
    if (!obj.contains(key) || obj.at(key).is_null()) {
        return fallback;
    }
    return obj.at(key).get<T>();
}

Gemma4RopeParams parse_rope_params(const nlohmann::json &text_json, const char *layer_type_key,
                                   double default_theta, const char *default_type, double default_partial) {
    Gemma4RopeParams out;
    out.theta = default_theta;
    out.rope_type = default_type;
    out.partial_rotary_factor = default_partial;
    out.factor = 1.0;

    if (!text_json.contains("rope_parameters") || !text_json["rope_parameters"].is_object()) {
        return out;
    }
    const auto &rope_all = text_json["rope_parameters"];
    const nlohmann::json *entry = nullptr;
    if (rope_all.contains(layer_type_key) && rope_all[layer_type_key].is_object()) {
        entry = &rope_all[layer_type_key];
    } else if (rope_all.contains("rope_theta") || rope_all.contains("rope_type")) {
        entry = &rope_all;
    }
    if (entry != nullptr) {
        out.theta = get_optional<double>(*entry, "rope_theta", out.theta);
        out.rope_type = get_optional<std::string>(*entry, "rope_type", out.rope_type);
        out.partial_rotary_factor = get_optional<double>(*entry, "partial_rotary_factor", out.partial_rotary_factor);
        out.factor = get_optional<double>(*entry, "factor", out.factor);
    }
    if (out.theta <= 0.0 || out.factor <= 0.0 || out.partial_rotary_factor <= 0.0 || out.partial_rotary_factor > 1.0) {
        throw std::invalid_argument(std::string("Gemma4 invalid `rope_parameters` for ") + layer_type_key);
    }
    return out;
}

} // namespace

bool Gemma4TextConfigData::is_sliding(size_t layer_idx) const {
    return layer_types.at(layer_idx) == "sliding_attention";
}

bool Gemma4TextConfigData::is_kv_shared(size_t layer_idx) const {
    return num_kv_shared_layers > 0 && layer_idx >= first_kv_shared_layer_idx;
}

size_t Gemma4TextConfigData::kv_source_layer(size_t layer_idx) const {
    if (!is_kv_shared(layer_idx)) {
        return layer_idx;
    }
    const std::string &target_type = layer_types.at(layer_idx);
    for (size_t j = first_kv_shared_layer_idx; j-- > 0;) {
        if (layer_types[j] == target_type) {
            return j;
        }
    }
    throw std::invalid_argument("Gemma4 KV shared layer has no preceding layer of matching `layer_type`");
}

size_t Gemma4TextConfigData::layer_head_dim(size_t layer_idx) const {
    return (!is_sliding(layer_idx) && global_head_dim > 0) ? global_head_dim : head_dim;
}

bool Gemma4TextConfigData::layer_use_k_eq_v(size_t layer_idx) const {
    return attention_k_eq_v && !is_sliding(layer_idx);
}

size_t Gemma4TextConfigData::layer_num_kv_heads(size_t layer_idx) const {
    return layer_use_k_eq_v(layer_idx) ? num_global_key_value_heads : num_key_value_heads;
}

size_t Gemma4TextConfigData::layer_intermediate_size(size_t layer_idx) const {
    return (use_double_wide_mlp && is_kv_shared(layer_idx)) ? (intermediate_size * 2) : intermediate_size;
}

Gemma4TextConfigData parse_gemma4_text_config(const infinilm::config::ModelConfig &model_config) {
    const nlohmann::json &root = model_config.get_config_json();
    const nlohmann::json &text = resolve_text_json(root);

    Gemma4TextConfigData cfg;
    cfg.num_hidden_layers = get_required<size_t>(text, "num_hidden_layers", "text_config");
    cfg.hidden_size = get_required<size_t>(text, "hidden_size", "text_config");
    cfg.intermediate_size = get_required<size_t>(text, "intermediate_size", "text_config");
    cfg.vocab_size = get_required<size_t>(text, "vocab_size", "text_config");
    cfg.max_position_embeddings = get_required<size_t>(text, "max_position_embeddings", "text_config");
    cfg.rms_norm_eps = get_optional<double>(text, "rms_norm_eps", 1e-6);

    cfg.num_attention_heads = get_required<size_t>(text, "num_attention_heads", "text_config");
    cfg.num_key_value_heads = get_required<size_t>(text, "num_key_value_heads", "text_config");
    if (cfg.num_hidden_layers == 0 || cfg.hidden_size == 0 || cfg.intermediate_size == 0
        || cfg.vocab_size == 0 || cfg.max_position_embeddings == 0
        || cfg.num_attention_heads == 0 || cfg.num_key_value_heads == 0) {
        throw std::invalid_argument("Gemma4 dimensions must be positive");
    }

    cfg.head_dim = get_optional<size_t>(text, "head_dim", cfg.hidden_size / cfg.num_attention_heads);
    cfg.global_head_dim = get_optional<size_t>(text, "global_head_dim", cfg.head_dim);
    cfg.attention_k_eq_v = get_optional<bool>(text, "attention_k_eq_v", false);
    cfg.num_global_key_value_heads = get_optional<size_t>(text, "num_global_key_value_heads", cfg.num_key_value_heads);
    cfg.attention_bias = get_optional<bool>(text, "attention_bias", false);

    if (cfg.head_dim == 0 || cfg.head_dim % 2 != 0 || cfg.global_head_dim == 0 || cfg.global_head_dim % 2 != 0) {
        throw std::invalid_argument("Gemma4 `head_dim` and `global_head_dim` must be positive and even");
    }
    if (cfg.num_global_key_value_heads == 0) {
        throw std::invalid_argument("Gemma4 `num_global_key_value_heads` must be positive");
    }
    if (cfg.num_attention_heads % cfg.num_key_value_heads != 0
        || cfg.num_attention_heads % cfg.num_global_key_value_heads != 0) {
        throw std::invalid_argument("Gemma4 `num_attention_heads` must be divisible by KV heads");
    }

    cfg.layer_types = get_required<std::vector<std::string>>(text, "layer_types", "text_config");
    if (cfg.layer_types.size() != cfg.num_hidden_layers) {
        throw std::invalid_argument("Gemma4 `layer_types` length must equal `num_hidden_layers`");
    }
    for (const auto &lt : cfg.layer_types) {
        if (lt != "sliding_attention" && lt != "full_attention") {
            throw std::invalid_argument("Gemma4 unsupported `layer_type`: " + lt);
        }
    }

    cfg.sliding_window = get_optional<size_t>(text, "sliding_window", 512);
    cfg.num_kv_shared_layers = get_optional<size_t>(text, "num_kv_shared_layers", 0);
    if (cfg.num_kv_shared_layers >= cfg.num_hidden_layers) {
        throw std::invalid_argument("Gemma4 `num_kv_shared_layers` must be less than `num_hidden_layers`");
    }
    cfg.first_kv_shared_layer_idx = cfg.num_hidden_layers - cfg.num_kv_shared_layers;
    for (size_t i = cfg.first_kv_shared_layer_idx; i < cfg.num_hidden_layers; ++i) {
        (void)cfg.kv_source_layer(i);
    }

    cfg.use_double_wide_mlp = get_optional<bool>(text, "use_double_wide_mlp", false);
    cfg.hidden_size_per_layer_input = get_optional<size_t>(text, "hidden_size_per_layer_input", 0);
    cfg.vocab_size_per_layer_input = get_optional<size_t>(text, "vocab_size_per_layer_input", cfg.vocab_size);

    cfg.enable_moe_block = get_optional<bool>(text, "enable_moe_block", false);
    if (cfg.enable_moe_block) {
        cfg.num_experts = get_optional<size_t>(text, "num_experts", 0);
        cfg.top_k_experts = get_optional<size_t>(text, "top_k_experts", 0);
        if (text.contains("moe_intermediate_size") && !text["moe_intermediate_size"].is_null()) {
            cfg.moe_intermediate_size = text["moe_intermediate_size"].get<size_t>();
        } else {
            cfg.moe_intermediate_size = get_optional<size_t>(text, "expert_intermediate_size", 0);
        }
        if (cfg.num_experts == 0 || cfg.top_k_experts == 0 || cfg.moe_intermediate_size == 0
            || cfg.top_k_experts > cfg.num_experts) {
            throw std::invalid_argument(
                "Gemma4 MoE requires positive `num_experts`, `top_k_experts` (<= `num_experts`), and `moe_intermediate_size`");
        }
    }
    cfg.final_logit_softcapping = get_optional<double>(text, "final_logit_softcapping", 0.0);
    cfg.tie_word_embeddings = get_optional<bool>(text, "tie_word_embeddings",
                                                 get_optional<bool>(root, "tie_word_embeddings", true));
    cfg.pad_token_id = get_optional<int64_t>(text, "pad_token_id", 0);
    cfg.image_token_id = get_optional<int64_t>(root, "image_token_id", 258880);
    cfg.audio_token_id = get_optional<int64_t>(root, "audio_token_id", 258881);
    cfg.video_token_id = get_optional<int64_t>(root, "video_token_id", 258884);
    cfg.use_bidirectional_attention = get_optional<std::string>(text, "use_bidirectional_attention", "");

    std::string dtype_str;
    if (text.contains("dtype") && text["dtype"].is_string()) {
        dtype_str = text["dtype"].get<std::string>();
    } else if (root.contains("dtype") && root["dtype"].is_string()) {
        dtype_str = root["dtype"].get<std::string>();
    } else if (root.contains("torch_dtype") && root["torch_dtype"].is_string()) {
        dtype_str = root["torch_dtype"].get<std::string>();
    } else {
        throw std::invalid_argument("Gemma4 config missing `dtype`/`torch_dtype`");
    }
    cfg.dtype = parse_dtype(dtype_str);

    cfg.sliding_rope = parse_rope_params(text, "sliding_attention", 10000.0, "default", 1.0);
    cfg.full_rope = parse_rope_params(text, "full_attention", 1000000.0, "proportional", 0.25);
    return cfg;
}

Gemma4VisionConfigData parse_gemma4_vision_config(const infinilm::config::ModelConfig &model_config) {
    const nlohmann::json &root = model_config.get_config_json();
    Gemma4VisionConfigData vcfg;
    if (!root.contains("vision_config") || root["vision_config"].is_null() || !root["vision_config"].is_object()) {
        return vcfg;
    }
    const nlohmann::json &vc = root["vision_config"];
    vcfg.enabled = true;
    vcfg.hidden_size = get_required<size_t>(vc, "hidden_size", "vision_config");
    vcfg.intermediate_size = get_required<size_t>(vc, "intermediate_size", "vision_config");
    vcfg.num_hidden_layers = get_required<size_t>(vc, "num_hidden_layers", "vision_config");
    vcfg.num_attention_heads = get_required<size_t>(vc, "num_attention_heads", "vision_config");
    vcfg.num_key_value_heads = get_optional<size_t>(vc, "num_key_value_heads", vcfg.num_attention_heads);
    if (vcfg.num_attention_heads == 0) {
        throw std::invalid_argument("Gemma4 `vision_config`.`num_attention_heads` must be positive");
    }
    vcfg.head_dim = get_optional<size_t>(vc, "head_dim", vcfg.hidden_size / vcfg.num_attention_heads);
    vcfg.patch_size = get_optional<size_t>(vc, "patch_size", 16);
    vcfg.pooling_kernel_size = get_optional<size_t>(vc, "pooling_kernel_size", 3);
    vcfg.position_embedding_size = get_optional<size_t>(vc, "position_embedding_size", 10240);
    vcfg.rms_norm_eps = get_optional<double>(vc, "rms_norm_eps", 1e-6);
    vcfg.use_clipped_linears = get_optional<bool>(vc, "use_clipped_linears", false);
    vcfg.standardize = get_optional<bool>(vc, "standardize", false);

    if (vc.contains("rope_parameters") && vc["rope_parameters"].is_object()) {
        vcfg.rope_theta = get_optional<double>(vc["rope_parameters"], "rope_theta", 100.0);
    }

    if (vcfg.hidden_size == 0 || vcfg.intermediate_size == 0 || vcfg.num_hidden_layers == 0
        || vcfg.num_key_value_heads == 0
        || vcfg.num_attention_heads % vcfg.num_key_value_heads != 0
        || vcfg.head_dim == 0 || vcfg.head_dim % 4 != 0
        || vcfg.patch_size == 0 || vcfg.pooling_kernel_size == 0) {
        throw std::invalid_argument("Gemma4 `vision_config` has invalid dimensions");
    }

    std::string dtype_str;
    if (vc.contains("dtype") && vc["dtype"].is_string()) {
        dtype_str = vc["dtype"].get<std::string>();
    } else if (root.contains("dtype") && root["dtype"].is_string()) {
        dtype_str = root["dtype"].get<std::string>();
    } else if (root.contains("torch_dtype") && root["torch_dtype"].is_string()) {
        dtype_str = root["torch_dtype"].get<std::string>();
    } else {
        dtype_str = "bfloat16";
    }
    vcfg.dtype = parse_dtype(dtype_str);
    return vcfg;
}

Gemma4AudioConfigData parse_gemma4_audio_config(const infinilm::config::ModelConfig &model_config) {
    const nlohmann::json &root = model_config.get_config_json();
    Gemma4AudioConfigData acfg;
    if (!root.contains("audio_config") || root["audio_config"].is_null() || !root["audio_config"].is_object()) {
        return acfg;
    }
    const nlohmann::json &ac = root["audio_config"];
    acfg.enabled = true;
    acfg.hidden_size = get_required<size_t>(ac, "hidden_size", "audio_config");
    acfg.num_hidden_layers = get_required<size_t>(ac, "num_hidden_layers", "audio_config");
    acfg.num_attention_heads = get_required<size_t>(ac, "num_attention_heads", "audio_config");
    acfg.output_proj_dims = get_optional<size_t>(ac, "output_proj_dims", acfg.hidden_size);
    acfg.conv_kernel_size = get_optional<size_t>(ac, "conv_kernel_size", 5);
    acfg.attention_chunk_size = get_optional<size_t>(ac, "attention_chunk_size", 12);
    acfg.attention_context_left = get_optional<size_t>(ac, "attention_context_left", 13);
    acfg.attention_context_right = get_optional<size_t>(ac, "attention_context_right", 0);
    acfg.attention_logit_cap = get_optional<double>(ac, "attention_logit_cap", 50.0);
    acfg.attention_invalid_logits_value = get_optional<double>(ac, "attention_invalid_logits_value", -1e9);
    acfg.residual_weight = get_optional<double>(ac, "residual_weight", 0.5);
    acfg.rms_norm_eps = get_optional<double>(ac, "rms_norm_eps", 1e-6);
    acfg.input_feat_size = get_optional<size_t>(ac, "input_feat_size", 128);
    acfg.subsampling_conv_channels = get_optional<std::vector<size_t>>(
        ac, "subsampling_conv_channels", std::vector<size_t>{128, 32});
    acfg.use_clipped_linears = get_optional<bool>(ac, "use_clipped_linears", true);

    if (acfg.hidden_size == 0 || acfg.num_hidden_layers == 0 || acfg.num_attention_heads == 0
        || acfg.hidden_size % acfg.num_attention_heads != 0
        || acfg.input_feat_size == 0
        || acfg.subsampling_conv_channels.size() != 2
        || acfg.attention_chunk_size == 0 || acfg.attention_context_left == 0) {
        throw std::invalid_argument("Gemma4 `audio_config` has invalid dimensions");
    }

    std::string dtype_str;
    if (ac.contains("dtype") && ac["dtype"].is_string()) {
        dtype_str = ac["dtype"].get<std::string>();
    } else if (root.contains("dtype") && root["dtype"].is_string()) {
        dtype_str = root["dtype"].get<std::string>();
    } else if (root.contains("torch_dtype") && root["torch_dtype"].is_string()) {
        dtype_str = root["torch_dtype"].get<std::string>();
    } else {
        dtype_str = "bfloat16";
    }
    acfg.dtype = parse_dtype(dtype_str);
    return acfg;
}

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    if (!model_config) {
        throw std::invalid_argument("Gemma4 configuration is required");
    }
    const std::string model_type = model_config->get<std::string>("model_type");
    if (model_type != "gemma4") {
        throw std::runtime_error("`create_gemma4_model_config` requires `model_type` to be `gemma4`");
    }

    const Gemma4TextConfigData cfg = parse_gemma4_text_config(*model_config);

    nlohmann::json &root = model_config->get_config_json();
    const nlohmann::json &text = resolve_text_json(root);
    if (!root.contains("dtype") && text.contains("dtype")) {
        root["dtype"] = text["dtype"];
    }
    if (!root.contains("torch_dtype") && root.contains("dtype")) {
        root["torch_dtype"] = root["dtype"];
    }
    for (const char *promoted : {"vocab_size", "hidden_size", "max_position_embeddings", "num_hidden_layers",
                                 "num_attention_heads", "num_key_value_heads", "head_dim"}) {
        if (!root.contains(promoted) && text.contains(promoted)) {
            root[promoted] = text[promoted];
        }
    }
    (void)cfg;
    return model_config;
}

} // namespace infinilm::models::gemma4
