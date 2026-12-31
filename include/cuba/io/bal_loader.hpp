#pragma once

#include <string>
#include "cuba/core/types.hpp"

namespace cuba {
namespace io {

// Load BAL dataset from uncompressed TXT file
BAProblem loadBALFromTxt(const std::string& path, CameraModelType model = CameraModelType::BalRadial);

// Save BAProblem back to BAL TXT format
void saveBALToTxt(const std::string& path, const BAProblem& problem);

// Export 3D landmarks (white/gray) and camera centers (red) to ASCII PLY
void exportPointCloudPLY(const std::string& path, const BAProblem& problem);

}  // namespace io
}  // namespace cuba
