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

TEST(DraftWidthPolicyTest, StartsWideAndFollowsTheAcceptance) {
  DraftWidthPolicy policy;
  EXPECT_FALSE(policy.narrow());
  int rounds = 0;
  while (!policy.narrow() && rounds < 100) {
    policy.Observe(3, 0);
    ++rounds;
  }
  EXPECT_EQ(rounds, 3);
  rounds = 0;
  while (policy.narrow() && rounds < 100) {
    policy.Observe(1, 1);
    ++rounds;
  }
  EXPECT_LT(rounds, 16);
  EXPECT_GT(policy.first_draft_acceptance(), DraftWidthPolicy::kWideAbove);
}

TEST(DraftWidthPolicyTest, IgnoresRoundsWithoutADraft) {
  DraftWidthPolicy policy;
  policy.Observe(0, 0);
  EXPECT_EQ(policy.first_draft_acceptance(), DraftWidthPolicy::kStart);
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
