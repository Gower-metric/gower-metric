// Copyright (c) 2025 - 2026 the gower-metric developers
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <utility>

#if defined(__APPLE__)
#include <libproc.h>
#include <unistd.h>
#elif defined(__linux__)
#include <fstream>
#include <sstream>
#include <string>
#endif

namespace gower_detail {
using FileId = std::pair<std::uint64_t, std::uint64_t>;

// A path may have been removed or reused since the file was mapped.
inline auto mapped_file([[maybe_unused]] std::uintptr_t address)
    -> std::optional<FileId> {
#if defined(__APPLE__)
  proc_regionwithpathinfo region{};
  const int bytes = proc_pidinfo(getpid(), PROC_PIDREGIONPATHINFO, address,
                                 &region, sizeof(region));
  const auto& info = region.prp_prinfo;
  const auto& file = region.prp_vip.vip_vi.vi_stat;
  if (bytes == sizeof(region) && address >= info.pri_address &&
      address - info.pri_address < info.pri_size && file.vst_ino != 0) {
    return FileId{file.vst_dev, file.vst_ino};
  }
#elif defined(__linux__)
  std::ifstream maps("/proc/self/maps");
  std::string line;
  while (std::getline(maps, line)) {
    std::istringstream fields(line);
    std::uintptr_t begin, end;
    char dash;
    if (!(fields >> std::hex >> begin >> dash >> end) || dash != '-') continue;
    if (address < begin || address >= end) continue;
    std::string permissions, offset;
    std::uint64_t major_id, minor_id, inode;
    char colon;
    if (fields >> permissions >> offset >> major_id >> colon >> minor_id >>
            std::dec >> inode &&
        colon == ':' && inode != 0) {
      return FileId{(major_id << 32) | minor_id, inode};
    }
    break;
  }
#endif
  return std::nullopt;
}
}  // namespace gower_detail
