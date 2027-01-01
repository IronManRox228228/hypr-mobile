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

#if defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif  // defined(__linux__)

#if defined(__ANDROID__)
#include <android/log.h>
#include <sys/system_properties.h>
#include <sys/types.h>

#include <cerrno>
#include <cstring>
#endif  // defined(__ANDROID__)

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl

namespace litert::lm {

namespace {

// The pinning of the calling thread by the innermost ScopedCpuAffinity.
thread_local std::set<int> pinned_cores;
thread_local std::set<int> unpinned_cores;

#if defined(__linux__)
bool SetCallerCpus(const std::vector<int>& cores) {
  cpu_set_t mask;
  CPU_ZERO(&mask);
  for (int cpu : cores) {
    CPU_SET(cpu, &mask);
  }
  return sched_setaffinity(0, sizeof(mask), &mask) == 0;
}
#endif  // defined(__linux__)

std::optional<int64_t> ReadNumber(const std::string& path) {
  std::ifstream file(path);
  int64_t value = 0;
  if (!(file >> value) || value <= 0) {
    return std::nullopt;
  }
  return value;
}

// Whether every one of `cores` has a value.
bool Covers(const std::vector<std::optional<int64_t>>& values,
            const std::vector<int>& cores) {
  return !cores.empty() &&
         std::all_of(cores.begin(), cores.end(), [&values](int cpu) {
           return cpu >= 0 && static_cast<size_t>(cpu) < values.size() &&
                  values[cpu].has_value();
         });
}

}  // namespace

CoreSelection SelectFastCores(const CpuReadings& readings,
                              const std::vector<int>& allowed_cores,
                              int thread_count) {
  const bool by_capacity = Covers(readings.capacity, allowed_cores);
  if (!by_capacity && !Covers(readings.max_freq, allowed_cores)) {
    return {{}, "cannot read the capacity or the maximum frequency of the CPUs"};
  }
  const auto& values = by_capacity ? readings.capacity : readings.max_freq;

  int64_t highest = 0;
  int64_t lowest = 0;
  for (const auto& value : values) {
    if (!value.has_value()) continue;
    highest = std::max(highest, *value);
    lowest = lowest == 0 ? *value : std::min(lowest, *value);
  }

  std::vector<int> fast;
  for (int cpu : allowed_cores) {
    const int64_t value = *values[cpu];
    if (by_capacity ? value * 5 >= highest * 2
                    : value > lowest || highest == lowest) {
      fast.push_back(cpu);
    }
  }

  const std::string basis = by_capacity ? "capacity" : "maximum frequency";
  if (fast.size() == allowed_cores.size()) {
    return {{}, absl::StrCat("every allowed core is fast by ", basis)};
  }
  if (fast.empty() || static_cast<int>(fast.size()) < thread_count) {
    return {{},
            absl::StrCat("only ", fast.size(), " fast cores by ", basis,
                         " for ", thread_count, " threads")};
  }
  return {std::move(fast), absl::StrCat("chosen by ", basis)};
}

CpuReadings ReadCpuReadings(const std::string& cpu_dir, int num_cpus) {
  CpuReadings readings;
  for (int cpu = 0; cpu < num_cpus; ++cpu) {
    const std::string dir = absl::StrCat(cpu_dir, "/cpu", cpu);
    readings.capacity.push_back(
        ReadNumber(absl::StrCat(dir, "/cpu_capacity")));
    readings.max_freq.push_back(
        ReadNumber(absl::StrCat(dir, "/cpufreq/cpuinfo_max_freq")));
  }
  return readings;
}

std::vector<int> GetCallerCpus() {
  std::vector<int> cores;
#if defined(__linux__)
  cpu_set_t mask;
  CPU_ZERO(&mask);
  if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
      if (CPU_ISSET(cpu, &mask)) cores.push_back(cpu);
    }
  }
#endif  // defined(__linux__)
  return cores;
}

ScopedCpuAffinity::ScopedCpuAffinity(const std::vector<int>& cores) {
#if defined(__linux__)
  if (cores.empty()) return;
  previous_ = GetCallerCpus();
  if (previous_.empty() || !SetCallerCpus(cores)) return;
  active_ = true;
  outer_pinned_ = pinned_cores;
  outer_unpinned_ = unpinned_cores;
  pinned_cores = std::set<int>(cores.begin(), cores.end());
  unpinned_cores = std::set<int>(previous_.begin(), previous_.end());
#endif  // defined(__linux__)
}

ScopedCpuAffinity::~ScopedCpuAffinity() {
#if defined(__linux__)
  if (!active_) return;
  if (!SetCallerCpus(previous_)) {
    ABSL_LOG(WARNING) << "Failed to restore the CPU affinity.";
  }
  pinned_cores = outer_pinned_;
  unpinned_cores = outer_unpinned_;
#endif  // defined(__linux__)
}

std::set<int> ScopedCpuAffinity::PinnedCores() { return pinned_cores; }

std::set<int> ScopedCpuAffinity::UnpinnedCores() { return unpinned_cores; }

bool IsPinRequested(absl::string_view property) { return property == "1"; }

std::unique_ptr<ScopedCpuAffinity> PinToFastCores(int thread_count) {
  CoreSelection selection;
#if defined(__ANDROID__)
  char property[PROP_VALUE_MAX] = {0};
  __system_property_get("debug.hypr.pin", property);
  if (!IsPinRequested(property)) {
    selection.reason = "debug.hypr.pin is not set to 1";
  } else {
    selection = SelectFastCores(
        ReadCpuReadings("/sys/devices/system/cpu",
                        static_cast<int>(sysconf(_SC_NPROCESSORS_CONF))),
        GetCallerCpus(), thread_count);
  }
#else
  selection.reason = "not an Android device";
#endif  // defined(__ANDROID__)
  auto pin = std::make_unique<ScopedCpuAffinity>(selection.cores);
  const std::string message =
      pin->active()
          ? absl::StrCat("CPU workers pinned to cores ",
                         absl::StrJoin(selection.cores, ","), ", ",
                         selection.reason, ".")
          : absl::StrCat("CPU workers not pinned: ",
                         selection.cores.empty() ? selection.reason
                                                 : "setting affinity failed",
                         ".");
  ABSL_LOG(INFO) << message;
#if defined(__ANDROID__)
  // The app's native log level hides the line above.
  __android_log_write(ANDROID_LOG_INFO, "HYPR", message.c_str());
#endif  // defined(__ANDROID__)
  return pin;
}

#if defined(__ANDROID__)

namespace {

enum class PixelSoc {
  kUnknown,
  kTensorG3,
  kTensorG4,
  kTensorG5,
  kTensorG6,
};

// Defines the CPU cores to use for a given Pixel SoC.
struct TensorCoreAffinity {
  PixelSoc soc;            // The Pixel SoC identifier.
  std::vector<int> cores;  // The CPU cores to use for affinity.
};

// Cores are mid and big cores to optimize performance.
const TensorCoreAffinity kTensorAffinities[] = {
    {PixelSoc::kTensorG3, {4, 5, 6, 7, 8}},
    {PixelSoc::kTensorG4, {4, 5, 6, 7}},
    {PixelSoc::kTensorG5, {2, 3, 4, 5, 6, 7}},
    {PixelSoc::kTensorG6, {2, 3, 4, 5, 6, 7}},
};

// Queries Android system properties to identify the current Pixel SoC.
// The result is cached to avoid repeated property lookups.
PixelSoc GetCurrentPixelSoc() {
  static const PixelSoc soc = []() {
    char manufacturer[PROP_VALUE_MAX] = {0};
    char soc_model[PROP_VALUE_MAX] = {0};
    __system_property_get("ro.soc.manufacturer", manufacturer);
    __system_property_get("ro.soc.model", soc_model);

    if (absl::string_view(manufacturer) != "Google") {
      return PixelSoc::kUnknown;
    }

    absl::string_view soc_str(soc_model);
    if (soc_str == "Tensor G3") return PixelSoc::kTensorG3;
    if (soc_str == "Tensor G4") return PixelSoc::kTensorG4;
    if (soc_str == "Tensor G5") return PixelSoc::kTensorG5;
    if (soc_str == "Tensor G6") return PixelSoc::kTensorG6;
    return PixelSoc::kUnknown;
  }();
  return soc;
}

}  // namespace

bool IsPixelTensorDevice() {
  return GetCurrentPixelSoc() != PixelSoc::kUnknown;
}

std::vector<int> GetPixelPerformanceCores() {
  PixelSoc soc = GetCurrentPixelSoc();
  for (const auto& affinity : kTensorAffinities) {
    if (soc == affinity.soc) {
      return affinity.cores;
    }
  }
  return {};
}

absl::Status SetCpuAffinity(const std::vector<int>& cpu_affinity_cores) {
  if (cpu_affinity_cores.empty()) {
    ABSL_LOG(WARNING) << "CPU affinity cores are empty, skipping CPU affinity "
                         "setting.";
    return absl::OkStatus();
  }

  cpu_set_t mask;
  CPU_ZERO(&mask);
  for (int cpu : cpu_affinity_cores) {
    CPU_SET(cpu, &mask);
  }
  if (sched_setaffinity(0, sizeof(mask), &mask) != 0) {
    return absl::InternalError(
        absl::StrCat("Failed to set CPU affinity: ", strerror(errno)));
  }

  ABSL_VLOG(1) << "Successfully set CPU affinity.";
  return absl::OkStatus();
}

#else

bool IsPixelTensorDevice() { return false; }

std::vector<int> GetPixelPerformanceCores() { return {}; }

absl::Status SetCpuAffinity(const std::vector<int>& cpu_affinity_cores) {
  return absl::OkStatus();
}
#endif  // defined(__ANDROID__)

}  // namespace litert::lm
