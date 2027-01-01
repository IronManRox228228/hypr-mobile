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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_EMBEDDING_LOOKUP_EMBEDDING_REPLY_IO_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_EMBEDDING_LOOKUP_EMBEDDING_REPLY_IO_H_

#include <cstdint>
#include <optional>
#include <vector>

#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "runtime/components/embedding_lookup/embedding_prefetch.h"

namespace litert::lm {

// How the embedding tables are read from storage during replies. On Android two
// system properties choose it, both off unless set to 1:
//   debug.hypr.ple_random    a fault in a table reads one page only
//   debug.hypr.ple_prefetch  the rows of a token are read ahead as soon as its
//                            id is known
// Neither changes any output. Each reply logs what it cost under the tag HYPR.
class EmbeddingReplyIo {
 public:
  // `tables` have the addresses of their rows in mapped memory as offsets.
  void SetTables(std::vector<EmbeddingTable> tables);

  // Reads the properties and advises the tables to match.
  void ReadSettings();

  // Whether a prompt's rows should be read ahead. With random access nothing
  // else reads them ahead, so that asks for it too.
  bool PrefetchesPrompts() const { return random_ || prefetch_; }

  // Reads the rows of `token_ids` ahead, whatever the settings.
  void Prefetch(absl::Span<const int> token_ids) const;

  // Reads the row of a token that has just become known ahead, if
  // debug.hypr.ple_prefetch is on.
  void PrefetchNewToken(int token_id) const {
    if (prefetch_) Prefetch(absl::MakeConstSpan(&token_id, 1));
  }

  // Starts and ends the counters of a reply. The times are the total time spent
  // so far in the lookups of token embeddings and of per-layer embeddings.
  void BeginReply(absl::Duration token_lookups, absl::Duration layer_lookups);
  void EndReply(absl::Duration token_lookups, absl::Duration layer_lookups);

 private:
  struct Counters {
    int64_t major_faults = 0;
    int64_t minor_faults = 0;
    // From /proc/self/io, if the process may read it.
    std::optional<int64_t> read_bytes;
    absl::Duration token_lookups;
    absl::Duration layer_lookups;
  };
  static Counters Read(absl::Duration token_lookups,
                       absl::Duration layer_lookups);

  std::vector<EmbeddingTable> tables_;
  bool random_ = false;
  bool prefetch_ = false;
  std::optional<Counters> start_;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_EMBEDDING_LOOKUP_EMBEDDING_REPLY_IO_H_
