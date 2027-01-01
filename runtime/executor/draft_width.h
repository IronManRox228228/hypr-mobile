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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_DRAFT_WIDTH_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_DRAFT_WIDTH_H_

// How many tokens a speculative round guesses. A verify pass of width 4 takes
// three drafts and one of width 2 takes one; the narrow pass is cheaper, and
// is the faster choice while few drafts are accepted. The tokens of a greedy
// reply are the same either way.

#include <string>

namespace litert::lm {

// The guesses per round that the app asks for: 1, 3, or 0 to choose while
// running. Other values count as 0. Applies from the next round of every
// drafter in the process.
void SetDraftGuesses(int guesses);

// What SetDraftGuesses() was given, unless the Android system property
// debug.hypr.draft is "1", "3" or "auto", which overrides it.
int GetDraftGuesses();

// Chooses the width while running, from a running average of how often the
// first draft of a round is accepted. Only the first draft counts, as a narrow
// round has no other.
class DraftWidthPolicy {
 public:
  // The narrow width is chosen below the first and left above the second.
  static constexpr double kNarrowBelow = 0.55;
  static constexpr double kWideAbove = 0.65;
  static constexpr double kHalfLifeRounds = 16;
  // The average at the start of a chat, which starts wide.
  static constexpr double kStart = 0.6;

  bool narrow() const { return narrow_; }
  double first_draft_acceptance() const { return acceptance_; }

  // Takes in a round that drafted `drafted` tokens and accepted the first
  // `accepted` of them.
  void Observe(int drafted, int accepted);

 private:
  double acceptance_ = kStart;
  bool narrow_ = false;
};

// The rounds of one reply, by width.
struct DraftWidthStats {
  // Adds a round of a verify pass of width `width`.
  void Add(int width, int accepted, double round_ms);

  // Two lines for the log, or none without a round: the rounds and their mean
  // time at each width with the number of changes, and the rounds in order.
  // In that order, a digit is the accepted drafts of a wide round, and `n` or
  // `y` is a narrow round that rejected or accepted its draft.
  std::string Summary() const;
  std::string Sequence() const;

  int narrow_rounds = 0;
  int wide_rounds = 0;
  double narrow_ms = 0;
  double wide_ms = 0;
  int changes = 0;
  // Whether the last round was narrow, kept from reply to reply.
  bool last_narrow = false;
  std::string sequence;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_DRAFT_WIDTH_H_
