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

#include <functional>
#include <string>

namespace litert::lm {

// The guesses per round that the app asks for: 1, 3, or 0 to choose while
// running. Other values count as 0. Applies from the next round of every
// drafter in the process.
void SetDraftGuesses(int guesses);

// What SetDraftGuesses() was given, unless the Android system property
// debug.hypr.draft is "1", "3" or "auto", which overrides it.
int GetDraftGuesses();

// Chooses the width while running: the one that is expected to emit more tokens
// per millisecond.
//
// The time of a round at each width is a running average of the measured ones.
// A wide round is expected to emit 1 + p * e tokens and a narrow one 1 + p,
// where p is how often the first draft of a round is accepted, which rounds of
// either width show, and e is how many drafts a wide round accepts when it
// accepts the first, which only wide rounds show. So that e and the wide time
// don't go stale, every `kProbeEvery` narrow rounds are followed by a wide one.
class DraftWidthPolicy {
 public:
  // A width is left when the other one is expected to be faster by this much.
  static constexpr double kMargin = 0.03;
  // In rounds, in rounds that accepted the first draft, and in rounds.
  static constexpr double kAcceptanceHalfLife = 16;
  static constexpr double kHitHalfLife = 8;
  static constexpr double kTimeHalfLife = 8;
  // The first rounds of a width after its model is loaded are slow and are not
  // timed.
  static constexpr int kColdRounds = 3;
  static constexpr int kProbeEvery = 16;
  // The narrow time over the wide one before both are measured, and the range
  // that the measured ratio is held to.
  static constexpr double kPriorTimeRatio = 0.8;
  static constexpr double kMinTimeRatio = 0.65;
  // Narrow rounds are tried after this many rounds if none was timed.
  static constexpr int kCalibrateAfter = 8;
  // p and e at the start of a chat, which count as `kStartWeight` rounds.
  static constexpr double kStartAcceptance = 0.6;
  static constexpr double kStartExtra = 1.8;
  static constexpr int kStartWeight = 2;

  // Whether the next round should be narrow.
  bool narrow() const;

  double first_draft_acceptance() const { return acceptance_; }
  double drafts_after_a_hit() const { return extra_; }
  // 0 until the width has been timed.
  double narrow_ms() const { return narrow_time_.ms; }
  double wide_ms() const { return wide_time_.ms; }

  // Takes in a round of `round_ms` that drafted `drafted` tokens, accepted the
  // first `accepted` of them, and was narrow or not.
  void Observe(bool narrow, int drafted, int accepted, double round_ms);

  // Starts the acceptance anew, for a new chat. The times stay.
  void NewChat();

  // The models were loaded again, so their first rounds are slow again.
  void NewModels();

 private:
  struct Time {
    void Add(double round_ms);
    double ms = 0;
    int cold = 0;
  };

  double TimeRatio() const;

  double acceptance_ = kStartAcceptance;
  double extra_ = kStartExtra;
  int rounds_ = 0;
  int hits_ = 0;
  bool narrow_ = false;
  int narrow_in_a_row_ = 0;
  Time narrow_time_;
  Time wide_time_;
};

// Replaces parts of the drafter for tests. Empty and 0 change nothing.
struct DraftTestHooks {
  // Applied to each drafted token before it is verified, to make the drafter
  // wrong.
  std::function<int(int)> draft;
  // The times that the policy is told, in place of the measured ones.
  double narrow_ms = 0;
  double wide_ms = 0;
};
DraftTestHooks& GetDraftTestHooks();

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
  // What the policy knew at the end of the reply, or empty.
  std::string policy;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_DRAFT_WIDTH_H_
