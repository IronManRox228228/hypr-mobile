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

#include "runtime/components/embedding_lookup/embedding_prefetch.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "tflite/schema/schema_generated.h"  // from @litert

namespace litert::lm {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Pair;

TEST(EmbeddingPageRangesTest, MergesNeighbouringPages) {
  const EmbeddingTable table = {0, 4096};
  EXPECT_THAT(EmbeddingPageRanges({table}, {2, 0, 1, 5}),
              ElementsAre(Pair(0, 3 * 4096), Pair(5 * 4096, 4096)));
}

TEST(EmbeddingPageRangesTest, TakesBothPagesOfARowAcrossAPageEdge) {
  const EmbeddingTable table = {4000, 200};
  EXPECT_THAT(EmbeddingPageRanges({table}, {0}), ElementsAre(Pair(0, 8192)));
}

TEST(EmbeddingPageRangesTest, TakesAPageOnce) {
  const EmbeddingTable first = {0, 16};
  const EmbeddingTable second = {64, 16};
  EXPECT_THAT(EmbeddingPageRanges({first, second}, {1, 1, 3, -1}),
              ElementsAre(Pair(0, 4096)));
}

TEST(EmbeddingPageRangesTest, IsEmptyWithoutTokensOrTables) {
  EXPECT_THAT(EmbeddingPageRanges({{0, 16}}, {}), IsEmpty());
  EXPECT_THAT(EmbeddingPageRanges({}, {1}), IsEmpty());
}

// A model with one EMBEDDING_LOOKUP on a table of 4 rows of 8 bytes, whose data
// is in the flatbuffer, or at `outside` bytes from its start.
std::string Model(uint64_t outside) {
  flatbuffers::FlatBufferBuilder fbb;
  const std::vector<uint8_t> data(32, 7);
  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers = {
      tflite::CreateBuffer(fbb),
      outside > 0
          ? tflite::CreateBuffer(fbb, 0, outside, data.size())
          : tflite::CreateBuffer(fbb, fbb.CreateVector(data))};
  const std::vector<int32_t> shape = {4, 8};
  std::vector<flatbuffers::Offset<tflite::Tensor>> tensors = {
      tflite::CreateTensorDirect(fbb, &shape, tflite::TensorType_INT8,
                                 /*buffer=*/0),
      tflite::CreateTensorDirect(fbb, &shape, tflite::TensorType_INT8,
                                 /*buffer=*/1)};
  const std::vector<int32_t> inputs = {0, 1};
  std::vector<flatbuffers::Offset<tflite::Operator>> ops = {
      tflite::CreateOperatorDirect(fbb, /*opcode_index=*/0, &inputs)};
  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs = {
      tflite::CreateSubGraphDirect(fbb, &tensors, nullptr, nullptr, &ops)};
  std::vector<flatbuffers::Offset<tflite::OperatorCode>> codes = {
      tflite::CreateOperatorCode(
          fbb, tflite::BuiltinOperator_EMBEDDING_LOOKUP, 0, 1,
          tflite::BuiltinOperator_EMBEDDING_LOOKUP)};
  tflite::FinishModelBuffer(
      fbb, tflite::CreateModelDirect(fbb, 3, &codes, &subgraphs, nullptr,
                                     &buffers));
  return std::string(reinterpret_cast<const char*>(fbb.GetBufferPointer()),
                     fbb.GetSize());
}

TEST(FindEmbeddingTablesTest, FindsATableInTheFlatbuffer) {
  const std::string model = Model(0);
  const std::vector<EmbeddingTable> tables = FindEmbeddingTables(model);
  ASSERT_EQ(tables.size(), 1);
  EXPECT_EQ(tables[0].row_bytes, 8);
  EXPECT_EQ(absl::string_view(model).substr(tables[0].offset, 32),
            std::string(32, 7));
}

TEST(FindEmbeddingTablesTest, FindsATableAfterTheFlatbuffer) {
  std::string model = Model(4096);
  model.resize(4096 + 32);
  const std::vector<EmbeddingTable> tables = FindEmbeddingTables(model);
  ASSERT_EQ(tables.size(), 1);
  EXPECT_EQ(tables[0].offset, 4096);
  EXPECT_EQ(tables[0].row_bytes, 8);
}

TEST(FindEmbeddingTablesTest, IgnoresWhatDoesNotFit) {
  EXPECT_THAT(FindEmbeddingTables(Model(1 << 20)), IsEmpty());
  EXPECT_THAT(FindEmbeddingTables("not a model"), IsEmpty());
  EXPECT_THAT(FindEmbeddingTables(""), IsEmpty());
}

TEST(PrefetchPagesTest, TakesAnyRange) {
  static const char data[10000] = {1};
  PrefetchPages(EmbeddingPageRanges(
      {{reinterpret_cast<uint64_t>(data), 100}}, {0, 50}));
}

}  // namespace
}  // namespace litert::lm
