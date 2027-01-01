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

#include "runtime/executor/draft_width.h"

#include <atomic>
#include <cmath>
#include <string>

#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif

#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl

namespace litert::lm {
namespace {

std::atomic<int> g_draft_guesses = 0;

}  // namespace

void SetDraftGuesses(int guesses) {
  g_draft_guesses = guesses == 1 || guesses == 3 ? guesses : 0;
}

int GetDraftGuesses() {
#if defined(__ANDROID__)
  char value[PROP_VALUE_MAX] = {0};
  __system_property_get("debug.hypr.draft", value);
  const absl::string_view property(value);
  if (property == "1") return 1;
  if (property == "3") return 3;
  if (property == "auto") return 0;
#endif
  return g_draft_guesses;
}

void DraftWidthPolicy::Observe(int drafted, int accepted) {
  if (drafted < 1) return;
  const double weight = 1 - std::pow(0.5, 1 / kHalfLifeRounds);
  acceptance_ += weight * ((accepted > 0 ? 1.0 : 0.0) - acceptance_);
  if (acceptance_ < kNarrowBelow) {
    narrow_ = true;
  } else if (acceptance_ > kWideAbove) {
    narrow_ = false;
  }
}

void DraftWidthStats::Add(int width, int accepted, double round_ms) {
  const bool narrow = width == 2;
  if (narrow) {
    ++narrow_rounds;
    narrow_ms += round_ms;
    sequence += accepted > 0 ? 'y' : 'n';
  } else {
    ++wide_rounds;
    wide_ms += round_ms;
    sequence += static_cast<char>('0' + (accepted < 10 ? accepted : 9));
  }
  if (narrow != last_narrow) ++changes;
  last_narrow = narrow;
}

std::string DraftWidthStats::Summary() const {
  return absl::StrFormat(
      "MTP widths: width 2 %d rounds of %.1f ms, width 4 %d rounds of %.1f "
      "ms, %d changes",
      narrow_rounds, narrow_rounds > 0 ? narrow_ms / narrow_rounds : 0.0,
      wide_rounds, wide_rounds > 0 ? wide_ms / wide_rounds : 0.0, changes);
}

std::string DraftWidthStats::Sequence() const {
  return "MTP sequence: " + sequence;
}

}  // namespace litert::lm
