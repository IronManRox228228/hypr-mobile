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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_EMBEDDING_LOOKUP_EMBEDDING_PREFETCH_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_EMBEDDING_LOOKUP_EMBEDDING_PREFETCH_H_

#include <cstdint>
#include <utility>
#include <vector>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

// Asks the OS to read the rows of the embedding tables that a prompt needs
// before they are looked up one by one.
namespace litert::lm {

// An embedding table with one row per token.
struct EmbeddingTable {
  // Where the first row is, as an offset in a model or as an address.
  uint64_t offset;
  uint32_t row_bytes;
};

// The pages of 4096 bytes that hold the rows of `token_ids` in `tables`, as
// sorted (offset, length) ranges that neither overlap nor touch. Negative ids,
// which stand for images and audio, have no row.
std::vector<std::pair<uint64_t, uint64_t>> EmbeddingPageRanges(
    absl::Span<const EmbeddingTable> tables, absl::Span<const int> token_ids);

// The constant tables of the EMBEDDING_LOOKUP ops of a TFLite model, with
// offsets from the start of `model`. Empty if there are none or if `model` is
// not a valid TFLite model.
std::vector<EmbeddingTable> FindEmbeddingTables(absl::string_view model);

// Asks for the pages of `ranges`, whose offsets are addresses in memory mapped
// files, to be read ahead. Does nothing where this is not supported.
void PrefetchPages(
    absl::Span<const std::pair<uint64_t, uint64_t>> ranges);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_EMBEDDING_LOOKUP_EMBEDDING_PREFETCH_H_
