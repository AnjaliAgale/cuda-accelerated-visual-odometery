#pragma once
// Opens any supported dataset behind the IDataset interface.
//   type "kitti"     : root = folder with sequences/ and poses/ (also the synthetic sequences)
//   type "synthetic" : same layout as KITTI (scripts/make_synthetic.py)
//   type "euroc"     : root = one EuRoC sequence folder (contains mav0/); seq is ignored
#include <filesystem>
#include <memory>
#include <string>

#include "vo/core/config.hpp"
#include "vo/io/dataset.hpp"

namespace vo {

std::unique_ptr<IDataset> openDataset(const std::string& type, const std::filesystem::path& root, int seq,
                                      Backend rectify = Backend::Cpu, int threads = 1);

}  // namespace vo
