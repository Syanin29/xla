/* Copyright 2026 The OpenXLA Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xla/codegen/xtile/peer_ops.h"

#include <cstddef>
#include <optional>
#include <string>

#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"

namespace xla::xtile {

std::string SerializePeerOpConfig(const PeerOpConfig& config) {
  return absl::StrCat("slot=", config.slot, ";double_buffered=",
                      config.double_buffered ? "true" : "false");
}

std::optional<PeerOpConfig> ParsePeerOpConfig(absl::string_view text) {
  PeerOpConfig config;
  bool has_slot = false, has_db = false;
  for (absl::string_view part : absl::StrSplit(text, ';')) {
    const size_t eq = part.find('=');
    if (eq == absl::string_view::npos) {
      return std::nullopt;
    }
    const absl::string_view k = part.substr(0, eq), v = part.substr(eq + 1);
    if (k == "slot" && !has_slot && absl::SimpleAtoi(v, &config.slot) &&
        config.slot >= 0) {
      has_slot = true;
    } else if (k == "double_buffered" && !has_db &&
               (v == "true" || v == "false")) {
      config.double_buffered = (v == "true");
      has_db = true;
    } else {
      return std::nullopt;
    }
  }
  return (has_slot && has_db) ? std::make_optional(config) : std::nullopt;
}

}  // namespace xla::xtile
