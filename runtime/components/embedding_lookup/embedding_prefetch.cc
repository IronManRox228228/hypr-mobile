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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/verifier.h"  // from @flatbuffers
#include "tflite/schema/schema_generated.h"  // from @litert

namespace litert::lm {
namespace {

constexpr uint64_t kPage = 4096;

}  // namespace

std::vector<std::pair<uint64_t, uint64_t>> EmbeddingPageRanges(
    absl::Span<const EmbeddingTable> tables, absl::Span<const int> token_ids) {
  std::vector<std::pair<uint64_t, uint64_t>> pages;  // (begin, end)
  pages.reserve(tables.size() * token_ids.size());
  for (const EmbeddingTable& table : tables) {
    if (table.row_bytes == 0) continue;
    for (const int token : token_ids) {
      if (token < 0) continue;
      const uint64_t row =
          table.offset + static_cast<uint64_t>(token) * table.row_bytes;
      pages.emplace_back(row / kPage * kPage,
                         (row + table.row_bytes + kPage - 1) / kPage * kPage);
    }
  }
  std::sort(pages.begin(), pages.end());
  std::vector<std::pair<uint64_t, uint64_t>> ranges;  // (offset, length)
  for (const auto& [begin, end] : pages) {
    if (!ranges.empty() &&
        begin <= ranges.back().first + ranges.back().second) {
      ranges.back().second =
          std::max(ranges.back().second, end - ranges.back().first);
    } else {
      ranges.emplace_back(begin, end - begin);
    }
  }
  return ranges;
}

std::vector<std::pair<uint64_t, uint64_t>> EmbeddingTableRanges(
    absl::Span<const EmbeddingTable> tables, uint64_t page_bytes) {
  std::vector<std::pair<uint64_t, uint64_t>> spans;  // (begin, end)
  for (const EmbeddingTable& table : tables) {
    if (table.bytes > 0) {
      spans.emplace_back(table.offset, table.offset + table.bytes);
    }
  }
  std::sort(spans.begin(), spans.end());
  std::vector<std::pair<uint64_t, uint64_t>> merged;  // (begin, end)
  for (const auto& [begin, end] : spans) {
    if (!merged.empty() && begin <= merged.back().second) {
      merged.back().second = std::max(merged.back().second, end);
    } else {
      merged.emplace_back(begin, end);
    }
  }
  std::vector<std::pair<uint64_t, uint64_t>> ranges;  // (offset, length)
  for (const auto& [begin, end] : merged) {
    const uint64_t first = (begin + page_bytes - 1) / page_bytes * page_bytes;
    const uint64_t last = end / page_bytes * page_bytes;
    if (first < last) ranges.emplace_back(first, last - first);
  }
  return ranges;
}

bool AdviseRandomAccess(absl::Span<const std::pair<uint64_t, uint64_t>> ranges,
                        bool random) {
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  bool ok = true;
  for (const auto& [offset, length] : ranges) {
    ok &= madvise(reinterpret_cast<void*>(offset), length,
                  random ? MADV_RANDOM : MADV_NORMAL) == 0;
  }
  return ok;
#else
  return false;
#endif
}

std::vector<EmbeddingTable> FindEmbeddingTables(absl::string_view model) {
  std::vector<EmbeddingTable> tables;
  const auto* data = reinterpret_cast<const uint8_t*>(model.data());
  // A model over 2 GB keeps its constants after the flatbuffer, which is all
  // that is verified.
  flatbuffers::Verifier::Options options;
  options.max_tables = 100000000;
  flatbuffers::Verifier verifier(
      data, std::min<size_t>(model.size(), FLATBUFFERS_MAX_BUFFER_SIZE - 1),
      options);
  if (model.size() < 8 || !tflite::VerifyModelBuffer(verifier)) return tables;
  const tflite::Model* root = tflite::GetModel(data);
  if (root->subgraphs() == nullptr || root->operator_codes() == nullptr ||
      root->buffers() == nullptr) {
    return tables;
  }
  for (const auto* subgraph : *root->subgraphs()) {
    if (subgraph->operators() == nullptr || subgraph->tensors() == nullptr) {
      continue;
    }
    for (const auto* op : *subgraph->operators()) {
      if (op->opcode_index() >= root->operator_codes()->size()) continue;
      const auto* code = root->operator_codes()->Get(op->opcode_index());
      // Older models only set the deprecated field.
      const int builtin = std::max<int>(code->builtin_code(),
                                        code->deprecated_builtin_code());
      if (builtin != tflite::BuiltinOperator_EMBEDDING_LOOKUP ||
          op->inputs() == nullptr || op->inputs()->size() < 2) {
        continue;
      }
      const int index = op->inputs()->Get(1);
      if (index < 0 || index >= static_cast<int>(subgraph->tensors()->size())) {
        continue;
      }
      const auto* tensor = subgraph->tensors()->Get(index);
      if (tensor->shape() == nullptr || tensor->shape()->size() == 0 ||
          tensor->shape()->Get(0) <= 0 ||
          tensor->buffer() >= root->buffers()->size()) {
        continue;
      }
      const auto* buffer = root->buffers()->Get(tensor->buffer());
      uint64_t offset = 0;
      uint64_t size = 0;
      if (buffer->offset() > 1) {
        offset = buffer->offset();
        size = buffer->size();
      } else if (buffer->data() != nullptr) {
        offset = buffer->data()->data() - data;
        size = buffer->data()->size();
      }
      const uint64_t rows = tensor->shape()->Get(0);
      if (size == 0 || size % rows != 0 || offset > model.size() ||
          size > model.size() - offset) {
        continue;
      }
      tables.push_back({offset, static_cast<uint32_t>(size / rows), size});
    }
  }
  return tables;
}

void PrefetchPages(absl::Span<const std::pair<uint64_t, uint64_t>> ranges) {
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  // The pages of some devices are larger than 4096 bytes.
  const uint64_t page = sysconf(_SC_PAGESIZE);
  for (const auto& [offset, length] : ranges) {
    const uint64_t begin = offset / page * page;
    // Only advice, so a failure changes nothing.
    madvise(reinterpret_cast<void*>(begin), offset + length - begin,
            MADV_WILLNEED);
  }
#endif
}

}  // namespace litert::lm
