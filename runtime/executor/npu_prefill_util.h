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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NPU_PREFILL_UTIL_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NPU_PREFILL_UTIL_H_

#include <cstdint>
#include <string>

#include "absl/types/span.h"  // from @com_google_absl

// Attention masks, KV cache copies and position limits for reading a prompt on
// the NPU while the CPU executor owns the KV cache.
//
// Cache layouts for one layer and one of keys or values, int8, with D channels:
//   CPU cache:  keys [1,1,context,D]  values [1,1,D,context]
//   NPU cache:  keys [1,1,D,2048]     values [1,1,2048,D]
//   NPU slice:  keys [1,1,D,128]      values [1,1,128,D]
//
// The functions check buffer sizes and position ranges and abort on a mistake;
// callers use CpuReason() to decide whether a block may go to the NPU at all.
namespace litert::lm::npu_prefill {

// Tokens the NPU graph reads in one run.
constexpr int kBlock = 128;
// Positions held by the NPU graph's KV cache.
constexpr int kNpuContext = 2048;
// Positions a local attention layer can see, its own included.
constexpr int kLocalWindow = 512;

// Writes the attention mask of the block at positions `start`..`start` + 127.
// `mask` has 128 rows of kNpuContext + kBlock columns: the cache positions, then
// the block itself. 127 is visible and -128 is hidden. With `local` set, rows
// also lose the positions that have left the local window.
void FillMask(int start, bool local, absl::Span<int8_t> mask);

// Layout of one CPU cache tensor.
struct CpuLayout {
  int dim;      // Channels, D above.
  int context;  // Positions in the CPU cache.
  bool is_key;
};

// Copies the first `count` positions of an NPU output slice into the CPU cache,
// transposed, at positions `start`..`start` + `count` - 1.
void CopySliceToCpu(absl::Span<const int8_t> slice, const CpuLayout& l,
                    int start, int count, absl::Span<int8_t> cpu);

// As above, into the NPU's own cache, which has the layout of the slice.
void CopySliceToNpu(absl::Span<const int8_t> slice, int dim, bool is_key,
                    int start, int count, absl::Span<int8_t> npu);

// Overwrites positions [0, `count`) of the NPU cache with those of the CPU
// cache, which has layout `l`.
void RefreshNpuFromCpu(absl::Span<const int8_t> cpu, const CpuLayout& l,
                       int count, absl::Span<int8_t> npu);

// What CpuReason() needs to know about one block of a prompt.
struct RequestShape {
  int start;  // Position of the first token.
  int count;  // Tokens in the block.
  bool has_media;
  bool has_lora;
  int batch;
};

// Why the CPU has to read this block, or an empty string if the NPU may.
std::string CpuReason(const RequestShape& r);

}  // namespace litert::lm::npu_prefill

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NPU_PREFILL_UTIL_H_
