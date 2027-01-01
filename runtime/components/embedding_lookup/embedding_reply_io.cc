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

#include "runtime/components/embedding_lookup/embedding_reply_io.h"

#include <cstdint>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
#include <sys/resource.h>
#include <unistd.h>
#endif

#if defined(__ANDROID__)
#include <android/log.h>
#include <sys/system_properties.h>
#endif

#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "runtime/components/embedding_lookup/embedding_prefetch.h"

namespace litert::lm {
namespace {

bool PropertyIsOne(const char* name) {
#if defined(__ANDROID__)
  char value[PROP_VALUE_MAX] = {0};
  __system_property_get(name, value);
  return value[0] == '1' && value[1] == '\0';
#else
  return false;
#endif
}

void Log(const std::string& message) {
  ABSL_LOG(INFO) << message;
#if defined(__ANDROID__)
  // The app's native log level hides the line above.
  __android_log_write(ANDROID_LOG_INFO, "HYPR", message.c_str());
#endif
}

}  // namespace

void EmbeddingReplyIo::SetTables(std::vector<EmbeddingTable> tables) {
  tables_ = std::move(tables);
}

void EmbeddingReplyIo::ReadSettings() {
  prefetch_ = PropertyIsOne("debug.hypr.ple_prefetch");
  const bool random = PropertyIsOne("debug.hypr.ple_random");
  if (random == random_) return;
  random_ = random;
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  const auto ranges = EmbeddingTableRanges(tables_, sysconf(_SC_PAGESIZE));
  uint64_t bytes = 0;
  for (const auto& range : ranges) bytes += range.second;
  const bool ok = AdviseRandomAccess(ranges, random);
  Log(absl::StrCat("Embedding tables: random access ", random ? "on" : "off",
                   " for ", bytes, " bytes in ", ranges.size(), " ranges",
                   ok ? "" : ", refused by the system"));
#endif
}

void EmbeddingReplyIo::Prefetch(absl::Span<const int> token_ids) const {
  if (!tables_.empty()) {
    PrefetchPages(EmbeddingPageRanges(tables_, token_ids));
  }
}

EmbeddingReplyIo::Counters EmbeddingReplyIo::Read(
    absl::Duration token_lookups, absl::Duration layer_lookups) {
  Counters counters;
  counters.token_lookups = token_lookups;
  counters.layer_lookups = layer_lookups;
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  rusage usage = {};
  if (getrusage(RUSAGE_SELF, &usage) == 0) {
    counters.major_faults = usage.ru_majflt;
    counters.minor_faults = usage.ru_minflt;
  }
#endif
  std::ifstream io("/proc/self/io");
  std::string key;
  int64_t value = 0;
  while (io >> key >> value) {
    if (key == "read_bytes:") counters.read_bytes = value;
  }
  return counters;
}

void EmbeddingReplyIo::BeginReply(absl::Duration token_lookups,
                                  absl::Duration layer_lookups) {
  ReadSettings();
  start_ = Read(token_lookups, layer_lookups);
}

void EmbeddingReplyIo::EndReply(absl::Duration token_lookups,
                                absl::Duration layer_lookups) {
  if (!start_.has_value()) return;
  const Counters end = Read(token_lookups, layer_lookups);
  std::string read = "unknown";
  if (start_->read_bytes.has_value() && end.read_bytes.has_value()) {
    read = absl::StrCat(*end.read_bytes - *start_->read_bytes);
  }
  Log(absl::StrFormat(
      "Decode report: ple_random=%d ple_prefetch=%d, %d major and %d minor "
      "faults, %s bytes read, embedding lookup %.1f ms token and %.1f ms "
      "per-layer",
      random_, prefetch_, end.major_faults - start_->major_faults,
      end.minor_faults - start_->minor_faults, read,
      absl::ToDoubleMilliseconds(end.token_lookups - start_->token_lookups),
      absl::ToDoubleMilliseconds(end.layer_lookups - start_->layer_lookups)));
  start_.reset();
}

}  // namespace litert::lm
