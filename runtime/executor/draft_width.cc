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

#include <algorithm>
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

bool DraftWidthPolicy::narrow() const {
  // Both widths have to be timed once.
  if (narrow_time_.ms == 0 && rounds_ >= kCalibrateAfter) return true;
  return narrow_ && narrow_in_a_row_ < kProbeEvery;
}

void DraftWidthPolicy::Time::Add(double round_ms) {
  if (cold < kColdRounds) {
    ++cold;
    return;
  }
  if (ms == 0) {
    ms = round_ms;
    return;
  }
  // One round that something else slowed down doesn't move the average far.
  const double sample = std::clamp(round_ms, 0.5 * ms, 1.5 * ms);
  ms += (1 - std::pow(0.5, 1 / kTimeHalfLife)) * (sample - ms);
}

double DraftWidthPolicy::TimeRatio() const {
  if (narrow_time_.ms == 0 || wide_time_.ms == 0) return kPriorTimeRatio;
  return std::clamp(narrow_time_.ms / wide_time_.ms, kMinTimeRatio, 1.0);
}

void DraftWidthPolicy::Observe(bool narrow, int drafted, int accepted,
                               double round_ms) {
  if (drafted < 1) return;
  (narrow ? narrow_time_ : wide_time_).Add(round_ms);
  narrow_in_a_row_ = narrow ? narrow_in_a_row_ + 1 : 0;
  // A plain mean over the first rounds, and a running average after them.
  const auto weight = [](double half_life, int count) {
    return std::max(1 - std::pow(0.5, 1 / half_life),
                    1.0 / (kStartWeight + count));
  };
  ++rounds_;
  acceptance_ += weight(kAcceptanceHalfLife, rounds_) *
                 ((accepted > 0 ? 1.0 : 0.0) - acceptance_);
  if (!narrow && accepted > 0) {
    ++hits_;
    extra_ += weight(kHitHalfLife, hits_) * (accepted - extra_);
  }
  const double narrow_rate = (1 + acceptance_) / TimeRatio();
  const double wide_rate = 1 + acceptance_ * extra_;
  if (narrow_rate > wide_rate * (1 + kMargin)) {
    narrow_ = true;
  } else if (wide_rate > narrow_rate * (1 + kMargin)) {
    narrow_ = false;
  }
}

void DraftWidthPolicy::NewChat() {
  const Time narrow_time = narrow_time_;
  const Time wide_time = wide_time_;
  *this = DraftWidthPolicy();
  narrow_time_ = narrow_time;
  wide_time_ = wide_time;
}

void DraftWidthPolicy::NewModels() {
  narrow_time_.cold = 0;
  wide_time_.cold = 0;
}

DraftTestHooks& GetDraftTestHooks() {
  static DraftTestHooks* hooks = new DraftTestHooks();
  return *hooks;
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
  std::string summary = absl::StrFormat(
      "MTP widths: width 2 %d rounds of %.1f ms, width 4 %d rounds of %.1f "
      "ms, %d changes",
      narrow_rounds, narrow_rounds > 0 ? narrow_ms / narrow_rounds : 0.0,
      wide_rounds, wide_rounds > 0 ? wide_ms / wide_rounds : 0.0, changes);
  if (!policy.empty()) summary += ", " + policy;
  return summary;
}

std::string DraftWidthStats::Sequence() const {
  return "MTP sequence: " + sequence;
}

}  // namespace litert::lm
