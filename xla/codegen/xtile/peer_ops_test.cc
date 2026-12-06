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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <optional>
#include <string>

#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla::xtile {
namespace {

using ::testing::Eq;
using ::testing::Optional;

TEST(PeerOpsTest, RoundTripValidConfigs) {
  for (const PeerOpConfig& cfg :
       {PeerOpConfig{0, false}, PeerOpConfig{7, true}}) {
    EXPECT_THAT(ParsePeerOpConfig(SerializePeerOpConfig(cfg)), Optional(cfg));
  }
  EXPECT_THAT(ParsePeerOpConfig("double_buffered=true;slot=3"),
              Optional(PeerOpConfig{3, true}));
}

TEST(PeerOpsTest, RejectsInvalidConfigs) {
  for (const std::string& bad : {
           "",
           "slot=0",
           "double_buffered=true",
           "slot=-1;double_buffered=false",
           "slot=abc;double_buffered=false",
           "slot=0;double_buffered=1",
           "slot=0;slot=1;double_buffered=false",
           "slot=0;double_buffered=true;double_buffered=false",
           "slot=0;double_buffered=true;extra=1",
           "slot=0;bad",
       }) {
    EXPECT_THAT(ParsePeerOpConfig(bad), Eq(std::nullopt)) << bad;
  }
}

TEST(PeerOpsTest, IdentifiesPeerOpCustomCalls) {
  auto param = HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(F32, {2, 8}), "p");
  auto store = HloInstruction::CreateCustomCall(param->shape(), {param.get()},
                                                kPeerStoreCustomCallTarget, "");
  auto load = HloInstruction::CreateCustomCall(param->shape(), {store.get()},
                                               kPeerLoadCustomCallTarget, "");
  auto other = HloInstruction::CreateCustomCall(param->shape(), {param.get()},
                                                "other", "");
  EXPECT_TRUE(IsPeerStoreOp(store.get()));
  EXPECT_FALSE(IsPeerLoadOp(store.get()));
  EXPECT_TRUE(IsPeerOp(store.get()));
  EXPECT_TRUE(IsPeerLoadOp(load.get()));
  EXPECT_FALSE(IsPeerStoreOp(load.get()));
  EXPECT_TRUE(IsPeerOp(load.get()));
  EXPECT_FALSE(IsPeerOp(other.get()));
  EXPECT_FALSE(IsPeerOp(param.get()));
  EXPECT_FALSE(IsPeerOp(nullptr));
}

}  // namespace
}  // namespace xla::xtile
