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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::lm::npu_prefill {
namespace {

constexpr int8_t kVisible = 127;
constexpr int8_t kHidden = -128;

#if defined(__ARM_NEON)
// Transposes one 8x8 block with three rounds of TRN (8, 16 and 32 bit).
void Transpose8x8(const uint8_t* src, size_t src_stride, uint8_t* dst,
                  size_t dst_stride) {
  const uint8x8x2_t a0 = vtrn_u8(vld1_u8(src), vld1_u8(src + src_stride));
  const uint8x8x2_t a1 = vtrn_u8(vld1_u8(src + 2 * src_stride),
                                 vld1_u8(src + 3 * src_stride));
  const uint8x8x2_t a2 = vtrn_u8(vld1_u8(src + 4 * src_stride),
                                 vld1_u8(src + 5 * src_stride));
  const uint8x8x2_t a3 = vtrn_u8(vld1_u8(src + 6 * src_stride),
                                 vld1_u8(src + 7 * src_stride));

  const uint16x4x2_t b0 = vtrn_u16(vreinterpret_u16_u8(a0.val[0]),
                                   vreinterpret_u16_u8(a1.val[0]));
  const uint16x4x2_t b1 = vtrn_u16(vreinterpret_u16_u8(a0.val[1]),
                                   vreinterpret_u16_u8(a1.val[1]));
  const uint16x4x2_t b2 = vtrn_u16(vreinterpret_u16_u8(a2.val[0]),
                                   vreinterpret_u16_u8(a3.val[0]));
  const uint16x4x2_t b3 = vtrn_u16(vreinterpret_u16_u8(a2.val[1]),
                                   vreinterpret_u16_u8(a3.val[1]));

  const uint32x2x2_t c0 = vtrn_u32(vreinterpret_u32_u16(b0.val[0]),
                                   vreinterpret_u32_u16(b2.val[0]));
  const uint32x2x2_t c1 = vtrn_u32(vreinterpret_u32_u16(b1.val[0]),
                                   vreinterpret_u32_u16(b3.val[0]));
  const uint32x2x2_t c2 = vtrn_u32(vreinterpret_u32_u16(b0.val[1]),
                                   vreinterpret_u32_u16(b2.val[1]));
  const uint32x2x2_t c3 = vtrn_u32(vreinterpret_u32_u16(b1.val[1]),
                                   vreinterpret_u32_u16(b3.val[1]));

  vst1_u8(dst, vreinterpret_u8_u32(c0.val[0]));
  vst1_u8(dst + dst_stride, vreinterpret_u8_u32(c1.val[0]));
  vst1_u8(dst + 2 * dst_stride, vreinterpret_u8_u32(c2.val[0]));
  vst1_u8(dst + 3 * dst_stride, vreinterpret_u8_u32(c3.val[0]));
  vst1_u8(dst + 4 * dst_stride, vreinterpret_u8_u32(c0.val[1]));
  vst1_u8(dst + 5 * dst_stride, vreinterpret_u8_u32(c1.val[1]));
  vst1_u8(dst + 6 * dst_stride, vreinterpret_u8_u32(c2.val[1]));
  vst1_u8(dst + 7 * dst_stride, vreinterpret_u8_u32(c3.val[1]));
}
#endif  // defined(__ARM_NEON)

// dst[c * dst_stride + r] = src[r * src_stride + c] for r < rows, c < cols.
// Source and destination must not overlap.
void TransposeBytes(const int8_t* src, size_t src_stride, int8_t* dst,
                    size_t dst_stride, size_t rows, size_t cols) {
  size_t block_rows = 0;
  size_t block_cols = 0;
#if defined(__ARM_NEON)
  block_rows = rows & ~size_t{7};
  block_cols = cols & ~size_t{7};
  for (size_t r = 0; r < block_rows; r += 8) {
    for (size_t c = 0; c < block_cols; c += 8) {
      Transpose8x8(reinterpret_cast<const uint8_t*>(src) + r * src_stride + c,
                   src_stride,
                   reinterpret_cast<uint8_t*>(dst) + c * dst_stride + r,
                   dst_stride);
    }
  }
#endif  // defined(__ARM_NEON)
  // Whatever the 8x8 blocks did not cover.
  for (size_t r = 0; r < rows; ++r) {
    for (size_t c = r < block_rows ? block_cols : 0; c < cols; ++c) {
      dst[c * dst_stride + r] = src[r * src_stride + c];
    }
  }
}

// Checks that positions [start, start + count) exist in a cache of `capacity`
// positions and that a slice holds them.
void CheckSlice(absl::Span<const int8_t> slice, int dim, int start, int count,
                int capacity) {
  ABSL_CHECK_GT(dim, 0);
  ABSL_CHECK_GE(start, 0);
  ABSL_CHECK_GE(count, 0);
  ABSL_CHECK_LE(count, kBlock);
  ABSL_CHECK_LE(start, capacity - count);
  ABSL_CHECK_EQ(slice.size(), static_cast<size_t>(dim) * kBlock);
}

}  // namespace

void FillMask(int start, bool local, absl::Span<int8_t> mask) {
  constexpr int kWidth = kNpuContext + kBlock;
  ABSL_CHECK_GE(start, 0);
  ABSL_CHECK_EQ(mask.size(), static_cast<size_t>(kBlock) * kWidth);
  std::memset(mask.data(), kHidden, mask.size());
  for (int row = 0; row < kBlock; ++row) {
    int8_t* const out = mask.data() + static_cast<size_t>(row) * kWidth;
    // First position this row can see.
    const int first =
        local ? std::max(0, start + row - kLocalWindow + 1) : 0;
    const int cache_end = std::min(start, kNpuContext);
    if (first < cache_end) {
      std::memset(out + first, kVisible, cache_end - first);
    }
    const int block_first = std::max(0, first - start);
    if (block_first <= row) {
      std::memset(out + kNpuContext + block_first, kVisible,
                  row - block_first + 1);
    }
  }
}

void CopySliceToCpu(absl::Span<const int8_t> slice, const CpuLayout& l,
                    int start, int count, absl::Span<int8_t> cpu) {
  CheckSlice(slice, l.dim, start, count, l.context);
  ABSL_CHECK_EQ(cpu.size(), static_cast<size_t>(l.dim) * l.context);
  if (l.is_key) {
    TransposeBytes(slice.data(), kBlock,
                   cpu.data() + static_cast<size_t>(start) * l.dim, l.dim,
                   l.dim, count);
  } else {
    TransposeBytes(slice.data(), l.dim, cpu.data() + start, l.context, count,
                   l.dim);
  }
}

void CopySliceToNpu(absl::Span<const int8_t> slice, int dim, bool is_key,
                    int start, int count, absl::Span<int8_t> npu) {
  CheckSlice(slice, dim, start, count, kNpuContext);
  ABSL_CHECK_EQ(npu.size(), static_cast<size_t>(dim) * kNpuContext);
  if (is_key) {
    for (int d = 0; d < dim; ++d) {
      std::memcpy(npu.data() + static_cast<size_t>(d) * kNpuContext + start,
                  slice.data() + static_cast<size_t>(d) * kBlock, count);
    }
  } else {
    std::memcpy(npu.data() + static_cast<size_t>(start) * dim, slice.data(),
                static_cast<size_t>(count) * dim);
  }
}

void RefreshNpuFromCpu(absl::Span<const int8_t> cpu, const CpuLayout& l,
                       int count, absl::Span<int8_t> npu) {
  ABSL_CHECK_GT(l.dim, 0);
  ABSL_CHECK_GE(count, 0);
  ABSL_CHECK_LE(count, std::min(l.context, kNpuContext));
  ABSL_CHECK_EQ(cpu.size(), static_cast<size_t>(l.dim) * l.context);
  ABSL_CHECK_EQ(npu.size(), static_cast<size_t>(l.dim) * kNpuContext);
  if (l.is_key) {
    TransposeBytes(cpu.data(), l.dim, npu.data(), kNpuContext, count, l.dim);
  } else {
    TransposeBytes(cpu.data(), l.context, npu.data(), l.dim, l.dim, count);
  }
}

std::string CpuReason(const RequestShape& r) {
  if (r.batch != 1) return absl::StrCat("batch size is ", r.batch);
  if (r.has_media) return "the prompt has an image or audio";
  if (r.has_lora) return "a LoRA adapter is in use";
  if (r.start < 0 || r.count <= 0 || r.count > kBlock) {
    return absl::StrCat("unexpected block of ", r.count, " tokens at position ",
                        r.start);
  }
  if (r.start > kNpuContext - r.count) {
    return absl::StrCat("past the NPU's ", kNpuContext, " positions");
  }
  return "";
}

}  // namespace litert::lm::npu_prefill
