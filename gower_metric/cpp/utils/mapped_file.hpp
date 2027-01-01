// Copyright (c) 2027 the gower-metric developers
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>

#if defined(__APPLE__)
#include <libproc.h>
#include <mach/vm_inherit.h>
#include <unistd.h>
#elif defined(__linux__)
#include <fstream>
#include <sstream>
#include <string>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#undef ERROR  // GDI conflicts with the strategy enums in bindings.cpp.
#endif

namespace gower_detail {
using FileId = std::pair<std::uint64_t, std::uint64_t>;
using Mapping =
    std::tuple<std::optional<FileId>, std::optional<std::uint64_t>, bool>;

// A path may have been removed or reused since the file was mapped.
inline auto mapped_file([[maybe_unused]] std::uintptr_t address) -> Mapping {
#if defined(__APPLE__)
  proc_regionwithpathinfo region{};
  const int bytes = proc_pidinfo(getpid(), PROC_PIDREGIONPATHINFO, address,
                                 &region, sizeof(region));
  const auto& info = region.prp_prinfo;
  const auto& file = region.prp_vip.vip_vi.vi_stat;
  if (bytes == sizeof(region) && address >= info.pri_address &&
      address - info.pri_address < info.pri_size && file.vst_ino != 0) {
    // The share mode changes once all pages have private copies.
    const bool copy = info.pri_inheritance == VM_INHERIT_COPY;
    // Darwin may report the shadow object's offset after a private write.
    std::optional<std::uint64_t> offset;
    if (!copy || info.pri_shadow_depth == 1) {
      offset = info.pri_offset + (address - info.pri_address);
    }
    return {FileId{file.vst_dev, file.vst_ino}, offset, copy};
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
    std::string permissions;
    std::uint64_t offset, major_id, minor_id, inode;
    char colon;
    if (fields >> permissions >> offset >> major_id >> colon >> minor_id >>
            std::dec >> inode &&
        colon == ':' && inode != 0) {
      return {FileId{(major_id << 32) | minor_id, inode},
              offset + (address - begin), permissions.back() == 'p'};
    }
    break;
  }
#elif defined(_WIN32)
  MEMORY_BASIC_INFORMATION region{};
  if (VirtualQuery(reinterpret_cast<const void*>(address), &region,
                   sizeof(region)) != 0) {
    const auto flags = region.AllocationProtect;
    return {std::nullopt, std::nullopt,
            (flags & (PAGE_WRITECOPY | PAGE_EXECUTE_WRITECOPY)) != 0};
  }
#endif
  return {};
}
}  // namespace gower_detail
