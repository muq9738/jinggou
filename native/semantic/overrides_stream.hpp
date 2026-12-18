#pragma once

#include <nlohmann/json.hpp>
#include <string>

namespace uavsem {

nlohmann::json applySemanticOverride(
    const std::string& manifest_path,
    const nlohmann::json& operation,
    const std::string& points_path = "",
    const std::string& gs_ply_path = ""
);

nlohmann::json buildSemanticPointsStream(
    const std::string& manifest_path,
    const std::string& target = "auto",
    int max_points = 400000,
    const std::string& points_path = "",
    const std::string& gs_ply_path = ""
);

}  // namespace uavsem
