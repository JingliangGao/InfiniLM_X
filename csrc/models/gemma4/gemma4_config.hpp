#pragma once

#include "../../config/model_config.hpp"
#include <memory>

namespace infinilm::models::gemma4 {

// Flattens the Gemma4 `text_config` into the engine-visible configuration and
// validates the fields the text tower depends on.
std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config);

} // namespace infinilm::models::gemma4
