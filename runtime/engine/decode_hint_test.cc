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

#include "runtime/engine/decode_hint.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/time/time.h"  // from @com_google_absl

namespace litert::lm {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;

std::vector<int> Tids(const std::vector<TaskThread>& threads) {
  std::vector<int> tids;
  for (const TaskThread& thread : threads) tids.push_back(thread.tid);
  return tids;
}

// Writes a task folder as /proc/self/task has it.
std::string FakeTaskDir(const std::string& name,
                        const std::vector<TaskThread>& threads) {
  const std::filesystem::path dir =
      std::filesystem::path(::testing::TempDir()) / name;
  std::filesystem::remove_all(dir);
  for (const TaskThread& thread : threads) {
    const std::filesystem::path task = dir / std::to_string(thread.tid);
    std::filesystem::create_directories(task);
    std::ofstream(task / "comm") << thread.name << "\n";
  }
  return dir.string();
}

TEST(WorkerScanTest, FindsNewThreadsWithTheName) {
  const std::vector<TaskThread> before = ListThreads(
      FakeTaskDir("before", {{10, "main"}, {11, "hypr-xnn-0"}}));
  const std::vector<TaskThread> after = ListThreads(
      FakeTaskDir("after", {{10, "main"},
                            {11, "hypr-xnn-0"},
                            {30, "hypr-xnn-0"},
                            {12, "hypr-xnn-0"},
                            {20, "Jit thread pool"}}));

  EXPECT_THAT(Tids(NewThreadsNamed(before, after, "hypr-xnn-0")),
              ElementsAre(12, 30));
}

TEST(WorkerScanTest, SkipsEntriesWithoutAName) {
  const std::string dir = FakeTaskDir("partial", {{10, "main"}});
  std::filesystem::create_directories(std::filesystem::path(dir) / "11");
  std::filesystem::create_directories(std::filesystem::path(dir) / "self");

  EXPECT_THAT(Tids(ListThreads(dir)), ElementsAre(10));
  EXPECT_THAT(ListThreads(dir + "/missing"), IsEmpty());
}

// Writes the stat files of a task folder, with `ticks` split between user and
// system time.
std::string FakeStats(const std::string& name,
                      const std::vector<std::pair<int, int>>& ticks) {
  const std::string dir = FakeTaskDir(name, {});
  for (const auto& [tid, used] : ticks) {
    const std::filesystem::path task =
        std::filesystem::path(dir) / std::to_string(tid);
    std::filesystem::create_directories(task);
    std::ofstream(task / "stat")
        << tid << " (a ) name) S 1 2 3 4 5 6 7 8 9 10 " << used - used / 3
        << " " << used / 3 << " 0 0 20 0 30 0\n";
  }
  return dir;
}

std::vector<int> Busy(const std::string& dir, const std::vector<int>& tids) {
  return BusyThreads(ReadThreadTimes(dir, tids));
}

TEST(ThreadTimeTest, ReadsUserAndSystemTimeAfterTheName) {
  const std::vector<ThreadTime> times =
      ReadThreadTimes(FakeStats("times", {{10, 1272}}), {10});

  ASSERT_EQ(times.size(), 1);
  EXPECT_EQ(times[0].ticks, 1272);
}

TEST(ThreadTimeTest, LeavesOutAnIdleThread) {
  const std::string dir =
      FakeStats("idle", {{10, 1266}, {11, 1272}, {12, 1258}, {13, 43}});

  EXPECT_THAT(Busy(dir, {10, 11, 12, 13}), ElementsAre(10, 11, 12));
}

TEST(ThreadTimeTest, KeepsAllThatAreAsBusyAsEachOther) {
  const std::string dir =
      FakeStats("equal", {{10, 50}, {11, 50}, {12, 50}, {13, 50}});

  EXPECT_THAT(Busy(dir, {10, 11, 12, 13}), ElementsAre(10, 11, 12, 13));
}

TEST(ThreadTimeTest, KeepsNoneBeforeAnyHasRun) {
  const std::string dir = FakeStats("unused", {{10, 0}, {11, 0}, {12, 0}});

  EXPECT_THAT(Busy(dir, {10, 11, 12}), IsEmpty());
}

TEST(ThreadTimeTest, LeavesOutAThreadThatHasEnded) {
  const std::string dir = FakeStats("ended", {{10, 90}, {12, 80}});

  const std::vector<ThreadTime> times = ReadThreadTimes(dir, {10, 11, 12});

  ASSERT_EQ(times.size(), 3);
  EXPECT_FALSE(times[1].ticks.has_value());
  EXPECT_THAT(BusyThreads(times), ElementsAre(10, 12));
}

TEST(WorkerCountTest, OneFewerThanTheThreads) {
  EXPECT_TRUE(HasExpectedWorkers(3, 4));
  EXPECT_FALSE(HasExpectedWorkers(0, 4));
  EXPECT_FALSE(HasExpectedWorkers(6, 4));
  EXPECT_FALSE(HasExpectedWorkers(0, 0));
}

TEST(HintPropertyTest, OnOnlyWhenOne) {
  EXPECT_TRUE(IsHintRequested("1"));
  EXPECT_FALSE(IsHintRequested(""));
  EXPECT_FALSE(IsHintRequested("0"));
  EXPECT_FALSE(IsHintRequested("on"));
}

TEST(HintPropertyTest, TargetDefaultsTo50Milliseconds) {
  EXPECT_EQ(HintTarget(""), absl::Milliseconds(50));
  EXPECT_EQ(HintTarget("soon"), absl::Milliseconds(50));
  EXPECT_EQ(HintTarget("0"), absl::Milliseconds(50));
  EXPECT_EQ(HintTarget("-5"), absl::Milliseconds(50));
  EXPECT_EQ(HintTarget("nan"), absl::Milliseconds(50));
  EXPECT_EQ(HintTarget("30"), absl::Milliseconds(30));
  EXPECT_EQ(HintTarget("62.5"), absl::Microseconds(62500));
}

TEST(DecodeHintSessionTest, ReportsTheTimeOfEachTokenAndCloses) {
  absl::Time now = absl::UnixEpoch();
  std::vector<int64_t> reported;
  int closed = 0;
  {
    DecodeHintSession session(
        [&](int64_t nanos) {
          reported.push_back(nanos);
          return 0;
        },
        [&] { ++closed; }, [&] { return now; });
    now += absl::Milliseconds(70);
    session.OnDecodeStep(1);
    now += absl::Milliseconds(80);
    session.OnDecodeStep(2);
    now += absl::Milliseconds(5);
    session.OnDecodeStep(0);
    EXPECT_EQ(closed, 0);
  }

  EXPECT_THAT(reported, ElementsAre(70000000, 40000000));
  EXPECT_EQ(closed, 1);
}

}  // namespace
}  // namespace litert::lm
