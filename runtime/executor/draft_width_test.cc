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

#include <string>

#include <gtest/gtest.h>

namespace litert::lm {
namespace {

// Runs `rounds` rounds at the width that the policy chooses, of 80 and 100 ms,
// in which every draft is right or the first one is wrong. Returns how many
// were narrow.
int Rounds(DraftWidthPolicy& policy, int rounds, bool right) {
  int narrow_rounds = 0;
  for (int i = 0; i < rounds; ++i) {
    const bool narrow = policy.narrow();
    const int drafted = narrow ? 1 : 3;
    policy.Observe(narrow, drafted, right ? drafted : 0, narrow ? 80 : 100);
    narrow_rounds += narrow;
  }
  return narrow_rounds;
}

TEST(DraftWidthPolicyTest, TimesBothWidthsAndThenTakesTheFasterOne) {
  DraftWidthPolicy policy;
  EXPECT_FALSE(policy.narrow());
  // All drafts right: a few narrow rounds to time them, and otherwise wide.
  const int narrow = Rounds(policy, 60, /*right=*/true);
  EXPECT_EQ(narrow, DraftWidthPolicy::kColdRounds + 1);
  EXPECT_EQ(policy.narrow_ms(), 80);
  EXPECT_EQ(policy.wide_ms(), 100);
  EXPECT_FALSE(policy.narrow());
}

TEST(DraftWidthPolicyTest, FollowsTheAcceptanceAndLooksAtWideNowAndThen) {
  DraftWidthPolicy policy;
  Rounds(policy, 60, /*right=*/true);
  // All drafts wrong: narrow, but for one round in every kProbeEvery.
  Rounds(policy, 100, /*right=*/false);
  const int narrow = Rounds(policy, 10 * (DraftWidthPolicy::kProbeEvery + 1),
                            /*right=*/false);
  EXPECT_EQ(narrow, 10 * DraftWidthPolicy::kProbeEvery);
  // Right again: back to wide.
  Rounds(policy, 60, /*right=*/true);
  EXPECT_FALSE(policy.narrow());
}

TEST(DraftWidthPolicyTest, DoesNotTimeTheRoundsAfterALoad) {
  DraftWidthPolicy policy;
  for (int i = 0; i < DraftWidthPolicy::kColdRounds; ++i) {
    policy.Observe(false, 3, 3, 500);
  }
  EXPECT_EQ(policy.wide_ms(), 0);
  policy.Observe(false, 3, 3, 100);
  policy.NewModels();
  policy.Observe(false, 3, 3, 500);
  EXPECT_EQ(policy.wide_ms(), 100);
  policy.NewChat();
  EXPECT_EQ(policy.wide_ms(), 100);
  EXPECT_EQ(policy.first_draft_acceptance(),
            DraftWidthPolicy::kStartAcceptance);
}

TEST(DraftWidthPolicyTest, IgnoresRoundsWithoutADraft) {
  DraftWidthPolicy policy;
  policy.Observe(false, 0, 0, 100);
  EXPECT_EQ(policy.first_draft_acceptance(),
            DraftWidthPolicy::kStartAcceptance);
}

TEST(DraftGuessesTest, OtherValuesChooseWhileRunning) {
  SetDraftGuesses(1);
  EXPECT_EQ(GetDraftGuesses(), 1);
  SetDraftGuesses(2);
  EXPECT_EQ(GetDraftGuesses(), 0);
}

TEST(DraftWidthStatsTest, KeepsTheRoundsInOrder) {
  DraftWidthStats stats;
  stats.Add(4, 3, 10);
  stats.Add(2, 0, 6);
  stats.Add(2, 1, 8);
  stats.Add(4, 0, 12);
  EXPECT_EQ(stats.Sequence(), "MTP sequence: 3ny0");
  EXPECT_EQ(stats.Summary(),
            "MTP widths: width 2 2 rounds of 7.0 ms, width 4 2 rounds of 11.0 "
            "ms, 2 changes");
}

}  // namespace
}  // namespace litert::lm
