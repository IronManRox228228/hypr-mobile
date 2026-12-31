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
#include <utility>
#include <vector>

namespace litert::lm {

// Not implemented yet.
std::vector<std::pair<uint64_t, uint64_t>> EmbeddingPageRanges(
    absl::Span<const EmbeddingTable> tables, absl::Span<const int> token_ids) {
  return {};
}

std::vector<EmbeddingTable> FindEmbeddingTables(absl::string_view model) {
  return {};
}

void PrefetchPages(absl::Span<const std::pair<uint64_t, uint64_t>> ranges) {}

}  // namespace litert::lm
