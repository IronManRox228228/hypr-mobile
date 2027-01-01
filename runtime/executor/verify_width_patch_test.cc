// Copyright 2026 The ODML Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "runtime/executor/verify_width_patch.h"

#include <cstdint>
#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "tflite/schema/schema_generated.h"  // from @litert

namespace litert::lm {
namespace {

std::vector<uint8_t> ReadModel(const std::string& name) {
  std::ifstream in(std::filesystem::path(::testing::SrcDir()) /
                       "litert_lm/runtime/testdata" / name,
                   std::ios::binary);
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                             std::istreambuf_iterator<char>());
  EXPECT_FALSE(bytes.empty()) << name;
  return bytes;
}

// The first dimension of the logits of verify that is the width.
int LogitsWidth(const std::vector<uint8_t>& bytes) {
  const tflite::Model* model = tflite::GetModel(bytes.data());
  for (const tflite::SignatureDef* signature : *model->signature_defs()) {
    if (signature->signature_key()->str() != "verify") continue;
    const tflite::SubGraph* subgraph =
        model->subgraphs()->Get(signature->subgraph_index());
    for (const tflite::TensorMap* output : *signature->outputs()) {
      if (output->name()->str() != "logits") continue;
      return subgraph->tensors()->Get(output->tensor_index())->shape()->Get(1);
    }
  }
  return 0;
}

TEST(VerifyWidthPatchTest, RewritesVerifyToWidthTwo) {
  std::vector<uint8_t> bytes = ReadModel("checksum_fake_lm_mtp.tflite");
  ASSERT_EQ(LogitsWidth(bytes), 4);

  EXPECT_EQ(PatchVerifyWidth(bytes.data(), bytes.size(), 2), "");

  EXPECT_EQ(LogitsWidth(bytes), 2);
}

TEST(VerifyWidthPatchTest, LeavesAModelItCannotRewriteAsItWas) {
  // The drafter has no verify signature.
  for (const char* name : {"checksum_fake_lm_mtp_drafter.tflite"}) {
    std::vector<uint8_t> bytes = ReadModel(name);
    const std::vector<uint8_t> before = bytes;
    EXPECT_NE(PatchVerifyWidth(bytes.data(), bytes.size(), 2), "");
    EXPECT_EQ(bytes, before);
  }
  std::vector<uint8_t> truncated = ReadModel("checksum_fake_lm_mtp.tflite");
  truncated.resize(truncated.size() / 2);
  const std::vector<uint8_t> before = truncated;
  EXPECT_NE(PatchVerifyWidth(truncated.data(), truncated.size(), 2), "");
  EXPECT_EQ(truncated, before);
}

}  // namespace
}  // namespace litert::lm
