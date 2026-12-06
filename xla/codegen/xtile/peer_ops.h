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

#ifndef XLA_CODEGEN_XTILE_PEER_OPS_H_
#define XLA_CODEGEN_XTILE_PEER_OPS_H_

#include <cstdint>
#include <optional>
#include <string>

#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"

namespace xla::xtile {

inline constexpr absl::string_view kPeerStoreCustomCallTarget = "peer_store";
inline constexpr absl::string_view kPeerLoadCustomCallTarget = "peer_load";

// Parsed backend_config (`slot=<k>;double_buffered=<true|false>`) for
// `@peer_store` and `@peer_load` custom calls on a `[W, ...]` tensor where dim
// 0 indexes the `W` peer GPUs:
// - `peer_store(x)` writes slice `x[p]` into GPU `p`'s scratch at this rank.
// - `peer_load(store)` reads this GPU's scratch so slice `y[s]` came from `s`.
// TODO(b/579307586): Add `peers=` for fixed-peer patterns (collective-permute).
struct PeerOpConfig {
  int64_t slot = 0;
  bool double_buffered = false;

  bool operator==(const PeerOpConfig& other) const = default;
};

inline bool IsPeerStoreOp(const HloInstruction* instr) {
  return instr != nullptr && instr->IsCustomCall(kPeerStoreCustomCallTarget);
}

inline bool IsPeerLoadOp(const HloInstruction* instr) {
  return instr != nullptr && instr->IsCustomCall(kPeerLoadCustomCallTarget);
}

inline bool IsPeerOp(const HloInstruction* instr) {
  return IsPeerStoreOp(instr) || IsPeerLoadOp(instr);
}

std::string SerializePeerOpConfig(const PeerOpConfig& config);
std::optional<PeerOpConfig> ParsePeerOpConfig(absl::string_view text);

}  // namespace xla::xtile

#endif  // XLA_CODEGEN_XTILE_PEER_OPS_H_
