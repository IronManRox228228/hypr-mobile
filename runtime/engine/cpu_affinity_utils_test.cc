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

#include "runtime/engine/cpu_affinity_utils.h"

#include <cstdint>
#include <filesystem>  // NOLINT
#include <fstream>
#include <optional>
#include <set>
#include <string>
#include <thread>  // NOLINT
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace litert::lm {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;

std::vector<std::optional<int64_t>> Values(std::vector<int64_t> values) {
  return std::vector<std::optional<int64_t>>(values.begin(), values.end());
}

const std::vector<int> kAllEight = {0, 1, 2, 3, 4, 5, 6, 7};

CpuReadings ThisPhone() {
  return {Values({228, 228, 228, 228, 1024, 1024, 1024, 1024}),
          Values({2000000, 2000000, 2000000, 2000000, 2500000, 2500000,
                  2500000, 2500000})};
}

TEST(SelectFastCoresTest, PicksTheBigCluster) {
  EXPECT_THAT(SelectFastCores(ThisPhone(), kAllEight, 4).cores,
              ElementsAre(4, 5, 6, 7));
}

TEST(SelectFastCoresTest, KeepsMiddleAndPrimeCores) {
  CpuReadings readings{
      Values({300, 300, 300, 800, 800, 800, 800, 1024}), {}};
  EXPECT_THAT(SelectFastCores(readings, kAllEight, 4).cores,
              ElementsAre(3, 4, 5, 6, 7));
}

TEST(SelectFastCoresTest, DoesNothingWithFewerFastCoresThanThreads) {
  CpuReadings readings{
      Values({250, 250, 250, 250, 250, 250, 1024, 1024}), {}};
  EXPECT_THAT(SelectFastCores(readings, kAllEight, 4).cores, IsEmpty());
  EXPECT_THAT(SelectFastCores(readings, kAllEight, 2).cores,
              ElementsAre(6, 7));
}

TEST(SelectFastCoresTest, DoesNothingWhenAllCoresAreEqual) {
  CpuReadings by_capacity{
      Values({1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024}), {}};
  EXPECT_THAT(SelectFastCores(by_capacity, kAllEight, 4).cores, IsEmpty());
  CpuReadings by_frequency{
      {}, Values({3000, 3000, 3000, 3000, 3000, 3000, 3000, 3000})};
  EXPECT_THAT(SelectFastCores(by_frequency, kAllEight, 4).cores, IsEmpty());
}

TEST(SelectFastCoresTest, DoesNothingWithoutReadings) {
  const CoreSelection selection = SelectFastCores({}, kAllEight, 4);
  EXPECT_THAT(selection.cores, IsEmpty());
  EXPECT_FALSE(selection.reason.empty());

  // One allowed core that cannot be judged is enough.
  CpuReadings partial = ThisPhone();
  partial.capacity[5] = std::nullopt;
  partial.max_freq[5] = std::nullopt;
  EXPECT_THAT(SelectFastCores(partial, kAllEight, 4).cores, IsEmpty());
}

TEST(SelectFastCoresTest, FallsBackToMaxFrequencyAndDropsTheSlowestTier) {
  CpuReadings readings = ThisPhone();
  readings.capacity.clear();
  EXPECT_THAT(SelectFastCores(readings, kAllEight, 4).cores,
              ElementsAre(4, 5, 6, 7));
}

TEST(SelectFastCoresTest, StaysInsideTheAllowedCores) {
  EXPECT_THAT(SelectFastCores(ThisPhone(), {2, 3, 4, 5, 6, 7}, 4).cores,
              ElementsAre(4, 5, 6, 7));
  EXPECT_THAT(SelectFastCores(ThisPhone(), {0, 1, 2, 3, 4, 5}, 4).cores,
              IsEmpty());
  // Already confined to fast cores, so there is nothing to change.
  EXPECT_THAT(SelectFastCores(ThisPhone(), {4, 5, 6, 7}, 4).cores, IsEmpty());
}

TEST(ReadCpuReadingsTest, ReadsSysfsAndLeavesMissingFilesEmpty) {
  const std::filesystem::path root =
      std::filesystem::path(::testing::TempDir()) / "cpu_readings";
  std::filesystem::create_directories(root / "cpu0" / "cpufreq");
  std::filesystem::create_directories(root / "cpu1");
  std::ofstream(root / "cpu0" / "cpu_capacity") << "228\n";
  std::ofstream(root / "cpu0" / "cpufreq" / "cpuinfo_max_freq") << "2000000\n";

  const CpuReadings readings = ReadCpuReadings(root.string(), 2);

  EXPECT_THAT(readings.capacity,
              ElementsAre(std::optional<int64_t>(228), std::nullopt));
  EXPECT_THAT(readings.max_freq,
              ElementsAre(std::optional<int64_t>(2000000), std::nullopt));
}

#if defined(__linux__)
TEST(IsPinRequestedTest, OnlyWhenThePropertyIsOne) {
  EXPECT_TRUE(IsPinRequested("1"));
  EXPECT_FALSE(IsPinRequested(""));
  EXPECT_FALSE(IsPinRequested("0"));
  EXPECT_FALSE(IsPinRequested("true"));
}

TEST(ScopedCpuAffinityTest, PinsNewThreadsAndRestoresTheCaller) {
  const std::vector<int> before = GetCallerCpus();
  ASSERT_FALSE(before.empty());
  const int core = before.front();
  {
    ScopedCpuAffinity pin({core});
    ASSERT_TRUE(pin.active());
    EXPECT_THAT(GetCallerCpus(), ElementsAre(core));
    std::vector<int> child;
    std::thread([&child] { child = GetCallerCpus(); }).join();
    EXPECT_THAT(child, ElementsAre(core));
    EXPECT_THAT(ScopedCpuAffinity::PinnedCores(), ElementsAre(core));
    EXPECT_EQ(ScopedCpuAffinity::UnpinnedCores(),
              std::set<int>(before.begin(), before.end()));
  }
  EXPECT_EQ(GetCallerCpus(), before);
  EXPECT_THAT(ScopedCpuAffinity::PinnedCores(), IsEmpty());
  EXPECT_THAT(ScopedCpuAffinity::UnpinnedCores(), IsEmpty());
}

TEST(ScopedCpuAffinityTest, DoesNothingWithoutCores) {
  const std::vector<int> before = GetCallerCpus();
  ScopedCpuAffinity pin({});
  EXPECT_FALSE(pin.active());
  EXPECT_EQ(GetCallerCpus(), before);
}
#endif  // defined(__linux__)

}  // namespace
}  // namespace litert::lm
