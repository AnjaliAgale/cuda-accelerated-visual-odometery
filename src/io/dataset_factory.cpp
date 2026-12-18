#include "vo/io/dataset_factory.hpp"

#include <stdexcept>

#include "vo/io/euroc.hpp"
#include "vo/io/kitti.hpp"

namespace vo {

std::unique_ptr<IDataset> openDataset(const std::string& type, const std::filesystem::path& root, int seq,
                                      Backend rectify, int threads) {
  if (type == "kitti" || type == "synthetic") return std::make_unique<KittiDataset>(root, seq);
  if (type == "euroc") return std::make_unique<EurocDataset>(root, rectify, threads);
  throw std::runtime_error("unknown dataset type '" + type + "' (kitti | synthetic | euroc)");
}

}  // namespace vo
