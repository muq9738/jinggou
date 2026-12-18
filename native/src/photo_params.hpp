#pragma once
#include <filesystem>

namespace nt {
void photoParams(const std::filesystem::path& input, const std::filesystem::path& stage,
                const std::filesystem::path& output, bool forceGimbal);
}
