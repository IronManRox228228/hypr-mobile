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

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <cstddef>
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

TEST(EmbeddingTableRangesTest, LeavesOutPagesSharedWithOtherData) {
  // Bytes 100 to 10100: only the second page holds nothing else.
  EXPECT_THAT(EmbeddingTableRanges({{100, 8, 10000}}, 4096),
              ElementsAre(Pair(4096, 4096)));
  EXPECT_THAT(EmbeddingTableRanges({{8192, 8, 8192}}, 4096),
              ElementsAre(Pair(8192, 8192)));
  EXPECT_THAT(EmbeddingTableRanges({{100, 8, 8000}}, 4096), IsEmpty());
}

TEST(EmbeddingTableRangesTest, JoinsTablesThatFollowEachOther) {
  // The page at 4096 holds the end of one table and the start of the next.
  EXPECT_THAT(EmbeddingTableRanges({{6000, 8, 6288}, {0, 8, 6000}}, 4096),
              ElementsAre(Pair(0, 12288)));
  // With a gap between them it holds other data too.
  EXPECT_THAT(EmbeddingTableRanges({{0, 8, 6000}, {6001, 8, 6287}}, 4096),
              ElementsAre(Pair(0, 4096), Pair(8192, 4096)));
}

TEST(EmbeddingTableRangesTest, FollowsThePageSize) {
  EXPECT_THAT(EmbeddingTableRanges({{4096, 8, 32768}}, 16384),
              ElementsAre(Pair(16384, 16384)));
}

#if defined(__linux__)
// `MADV_RANDOM` must not take `MADV_WILLNEED` away from a range.
TEST(PrefetchPagesTest, ReadsAheadInARangeAdvisedRandom) {
  const uint64_t page = sysconf(_SC_PAGESIZE);
  const size_t size = 64 * page;
  const std::string path = ::testing::TempDir() + "/embedding_prefetch_pages";
  const int fd = open(path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
  ASSERT_GE(fd, 0);
  const std::string data(size, 'x');
  ASSERT_EQ(write(fd, data.data(), size), static_cast<ssize_t>(size));
  ASSERT_EQ(fsync(fd), 0);
  ASSERT_EQ(posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED), 0);
  void* map = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  ASSERT_NE(map, MAP_FAILED);
  const uint64_t begin = reinterpret_cast<uint64_t>(map);
  ASSERT_TRUE(AdviseRandomAccess({{begin, size}}, /*random=*/true));

  PrefetchPages({{begin + 8 * page, 4 * page}});

  std::vector<unsigned char> resident(64);
  bool read = false;
  for (int i = 0; i < 500 && !read; ++i) {
    ASSERT_EQ(mincore(map, size, resident.data()), 0);
    read = (resident[8] & resident[9] & resident[10] & resident[11] & 1) != 0;
    if (!read) usleep(10000);
  }
  EXPECT_TRUE(read);
  EXPECT_TRUE(AdviseRandomAccess({{begin, size}}, /*random=*/false));
  munmap(map, size);
  close(fd);
  unlink(path.c_str());
}
#endif  // defined(__linux__)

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
  EXPECT_EQ(tables[0].bytes, 32);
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
