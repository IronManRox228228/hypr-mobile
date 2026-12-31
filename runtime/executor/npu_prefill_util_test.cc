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

#include "runtime/executor/npu_prefill_util.h"

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::lm::npu_prefill {
namespace {

constexpr int kMaskWidth = kNpuContext + kBlock;
constexpr int8_t kStale = 90;

// A value that differs between neighbouring positions and channels, and never
// equals kStale or zero.
int8_t Pattern(int position, int channel) {
  return static_cast<int8_t>((position * 31 + channel * 7) % 89 + 1);
}

// A slice as the NPU graph returns it for positions start..start+127: keys are
// [dim, 128], values are [128, dim].
std::vector<int8_t> MakeSlice(int dim, bool is_key, int start) {
  std::vector<int8_t> slice(static_cast<size_t>(dim) * kBlock);
  for (int p = 0; p < kBlock; ++p) {
    for (int d = 0; d < dim; ++d) {
      slice[is_key ? d * kBlock + p : p * dim + d] = Pattern(start + p, d);
    }
  }
  return slice;
}

// Index of (position, channel) in the CPU cache: keys are [context, dim],
// values are [dim, context].
size_t CpuIndex(const CpuLayout& l, int position, int channel) {
  return l.is_key ? static_cast<size_t>(position) * l.dim + channel
                  : static_cast<size_t>(channel) * l.context + position;
}

// Index of (position, channel) in the NPU cache: keys are [dim, 2048], values
// are [2048, dim].
size_t NpuIndex(int dim, bool is_key, int position, int channel) {
  return is_key ? static_cast<size_t>(channel) * kNpuContext + position
                : static_cast<size_t>(position) * dim + channel;
}

TEST(FillMaskTest, MatchesBruteForceRule) {
  for (int start : {0, 1, 130, 511, 512, 513, 700, 1920}) {
    for (bool local : {false, true}) {
      std::vector<int8_t> mask(kBlock * kMaskWidth, kStale);
      FillMask(start, local, absl::MakeSpan(mask));
      for (int row = 0; row < kBlock; ++row) {
        for (int col = 0; col < kMaskWidth; ++col) {
          const bool in_block = col >= kNpuContext;
          const int position = in_block ? start + col - kNpuContext : col;
          bool visible = in_block ? col - kNpuContext <= row : col < start;
          if (local && position <= start + row - kLocalWindow) visible = false;
          ASSERT_EQ(mask[row * kMaskWidth + col], visible ? 127 : -128)
              << "start=" << start << " local=" << local << " row=" << row
              << " col=" << col;
        }
      }
    }
  }
}

TEST(CopySliceToCpuTest, WritesOnlyTheRequestedPositions) {
  constexpr int kContext = 4000;
  for (int dim : {256, 512}) {
    for (bool is_key : {true, false}) {
      for (int count : {1, 127, 128}) {
        for (int start : {0, 1, 1921}) {
          const CpuLayout layout{dim, kContext, is_key};
          const std::vector<int8_t> slice = MakeSlice(dim, is_key, start);
          std::vector<int8_t> cpu(static_cast<size_t>(dim) * kContext, kStale);
          std::vector<int8_t> expected = cpu;
          for (int p = start; p < start + count; ++p) {
            for (int d = 0; d < dim; ++d) {
              expected[CpuIndex(layout, p, d)] = Pattern(p, d);
            }
          }
          CopySliceToCpu(slice, layout, start, count, absl::MakeSpan(cpu));
          ASSERT_EQ(cpu, expected) << "dim=" << dim << " is_key=" << is_key
                                   << " count=" << count << " start=" << start;
        }
      }
    }
  }
}

TEST(CopySliceToNpuTest, WritesOnlyTheRequestedPositions) {
  for (int dim : {256, 512}) {
    for (bool is_key : {true, false}) {
      for (int count : {1, 127, 128}) {
        for (int start : {0, 1, 1921}) {
          // The NPU cache ends at 2048, so 128 positions cannot start at 1921.
          if (start + count > kNpuContext) continue;
          const std::vector<int8_t> slice = MakeSlice(dim, is_key, start);
          std::vector<int8_t> npu(static_cast<size_t>(dim) * kNpuContext,
                                  kStale);
          std::vector<int8_t> expected = npu;
          for (int p = start; p < start + count; ++p) {
            for (int d = 0; d < dim; ++d) {
              expected[NpuIndex(dim, is_key, p, d)] = Pattern(p, d);
            }
          }
          CopySliceToNpu(slice, dim, is_key, start, count,
                         absl::MakeSpan(npu));
          ASSERT_EQ(npu, expected) << "dim=" << dim << " is_key=" << is_key
                                   << " count=" << count << " start=" << start;
        }
      }
    }
  }
}

TEST(RefreshNpuFromCpuTest, RoundTripEqualsDirectCopy) {
  for (int context : {kNpuContext, 4000}) {
    for (int dim : {256, 512}) {
      for (bool is_key : {true, false}) {
        for (int count : {1, 127, 128}) {
          for (int start : {0, 1, 1921}) {
            if (start + count > kNpuContext) continue;
            const CpuLayout layout{dim, context, is_key};
            const std::vector<int8_t> slice = MakeSlice(dim, is_key, start);
            std::vector<int8_t> cpu(static_cast<size_t>(dim) * context, 0);
            std::vector<int8_t> direct(
                static_cast<size_t>(dim) * kNpuContext, 0);
            std::vector<int8_t> refreshed = direct;
            CopySliceToCpu(slice, layout, start, count, absl::MakeSpan(cpu));
            CopySliceToNpu(slice, dim, is_key, start, count,
                           absl::MakeSpan(direct));
            RefreshNpuFromCpu(cpu, layout, start + count,
                              absl::MakeSpan(refreshed));
            ASSERT_EQ(refreshed, direct)
                << "context=" << context << " dim=" << dim
                << " is_key=" << is_key << " count=" << count
                << " start=" << start;
          }
        }
      }
    }
  }
}

TEST(RefreshNpuFromCpuTest, ReplacesStaleData) {
  for (int context : {kNpuContext, 4000}) {
    for (int dim : {256, 512}) {
      for (bool is_key : {true, false}) {
        for (int count : {0, 1, 7, 130, 1931, kNpuContext}) {
          const CpuLayout layout{dim, context, is_key};
          std::vector<int8_t> cpu(static_cast<size_t>(dim) * context);
          for (int p = 0; p < context; ++p) {
            for (int d = 0; d < dim; ++d) {
              cpu[CpuIndex(layout, p, d)] = Pattern(p, d);
            }
          }
          std::vector<int8_t> npu(static_cast<size_t>(dim) * kNpuContext,
                                  kStale);
          std::vector<int8_t> expected = npu;
          for (int p = 0; p < count; ++p) {
            for (int d = 0; d < dim; ++d) {
              expected[NpuIndex(dim, is_key, p, d)] = Pattern(p, d);
            }
          }
          RefreshNpuFromCpu(cpu, layout, count, absl::MakeSpan(npu));
          ASSERT_EQ(npu, expected)
              << "context=" << context << " dim=" << dim
              << " is_key=" << is_key << " count=" << count;
        }
      }
    }
  }
}

RequestShape Text(int start, int count) {
  return {start, count, /*has_media=*/false, /*has_lora=*/false, /*batch=*/1};
}

TEST(CpuReasonTest, EmptyWhenTheBlockFits) {
  EXPECT_EQ(CpuReason(Text(0, 1)), "");
  EXPECT_EQ(CpuReason(Text(0, kBlock)), "");
  EXPECT_EQ(CpuReason(Text(1920, 128)), "");
}

TEST(CpuReasonTest, NamesWhyTheCpuIsNeeded) {
  EXPECT_NE(CpuReason(Text(1921, 128)), "");
  EXPECT_NE(CpuReason(Text(0, 0)), "");
  EXPECT_NE(CpuReason(Text(0, kBlock + 1)), "");
  EXPECT_NE(CpuReason(Text(-1, 1)), "");
  RequestShape media = Text(0, 1);
  media.has_media = true;
  EXPECT_NE(CpuReason(media), "");
  RequestShape lora = Text(0, 1);
  lora.has_lora = true;
  EXPECT_NE(CpuReason(lora), "");
  RequestShape batch = Text(0, 1);
  batch.batch = 2;
  EXPECT_NE(CpuReason(batch), "");
}

}  // namespace
}  // namespace litert::lm::npu_prefill
