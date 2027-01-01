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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_ENGINE_CPU_AFFINITY_UTILS_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_ENGINE_CPU_AFFINITY_UTILS_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl

namespace litert::lm {

// Checks if the device is a Google Pixel with a supported Tensor SoC.
bool IsPixelTensorDevice();

// Returns the hardcoded performance zero indexed core IDs for the detected
// Pixel Tensor SoC.
std::vector<int> GetPixelPerformanceCores();

// Sets the CPU affinity to the given cores for the current thread and any child
// threads it creates. This informs the scheduler which cores the thread
// should be run on. The scheduler will then attempt to run the thread on
// these cores most of the time.
absl::Status SetCpuAffinity(const std::vector<int>& cpu_affinity_cores);

// What the kernel says about each CPU, indexed by CPU number. An entry is empty
// when its file cannot be read.
struct CpuReadings {
  std::vector<std::optional<int64_t>> capacity;  // cpuN/cpu_capacity
  // cpuN/cpufreq/cpuinfo_max_freq
  std::vector<std::optional<int64_t>> max_freq;
};

struct CoreSelection {
  // Empty when the threads should be left alone.
  std::vector<int> cores;
  // Why `cores` is empty, or what the choice was based on.
  std::string reason;
};

// Picks the fast cores among `allowed_cores`.
//
// With capacities, a fast core has at least 40% of the highest capacity.
// Maximum frequencies are much closer together than capacities (2.0 and
// 2.5 GHz on a chip whose capacities are 228 and 1024), so no ratio works for
// them. Instead the cores of the lowest maximum frequency are dropped, which
// removes the little cluster.
//
// No cores are returned when an allowed core has no reading, when every allowed
// core is fast, or when there are fewer fast cores than `thread_count`.
CoreSelection SelectFastCores(const CpuReadings& readings,
                              const std::vector<int>& allowed_cores,
                              int thread_count);

// Reads the files of CPUs 0 to `num_cpus` - 1 under `cpu_dir`, which is
// /sys/devices/system/cpu on a device.
CpuReadings ReadCpuReadings(const std::string& cpu_dir, int num_cpus);

// The CPUs the calling thread may run on. Empty when unknown.
std::vector<int> GetCallerCpus();

// Pins the calling thread to `cores` for the lifetime of the object, and then
// restores what it had. Threads created meanwhile inherit the pinning and keep
// it. Does nothing if `cores` is empty or the platform has no affinity.
class ScopedCpuAffinity {
 public:
  explicit ScopedCpuAffinity(const std::vector<int>& cores);
  ~ScopedCpuAffinity();

  ScopedCpuAffinity(const ScopedCpuAffinity&) = delete;
  ScopedCpuAffinity& operator=(const ScopedCpuAffinity&) = delete;

  bool active() const { return active_; }

  // The cores the calling thread is pinned to by a live object, and the ones it
  // had before. Both are empty when there is none. A thread pool that creates
  // its threads later uses them to set its own threads' affinity.
  static std::set<int> PinnedCores();
  static std::set<int> UnpinnedCores();

 private:
  bool active_ = false;
  std::set<int> outer_pinned_;
  std::set<int> outer_unpinned_;
  std::vector<int> previous_;
};

// Whether the value of debug.hypr.pin asks for pinning.
bool IsPinRequested(absl::string_view property);

// Pins the calling thread to the fast cores of an Android device for as long as
// the returned object lives, and logs what it chose or why it did nothing.
// This is off unless the system property debug.hypr.pin is set to 1. The log
// line appears under the tag HYPR.
std::unique_ptr<ScopedCpuAffinity> PinToFastCores(int thread_count);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_ENGINE_CPU_AFFINITY_UTILS_H_
