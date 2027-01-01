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

#if defined(__linux__)
#include <sys/prctl.h>
#include <unistd.h>
#endif  // defined(__linux__)

#if defined(__ANDROID__)
#include <android/log.h>
#include <dlfcn.h>
#include <sys/system_properties.h>
#endif  // defined(__ANDROID__)

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>  // NOLINT
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <system_error>  // NOLINT
#include <utility>
#include <vector>

#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl

namespace litert::lm {
namespace {

constexpr double kDefaultTargetMillis = 50;
constexpr char kTaskDir[] = "/proc/self/task";

// The workers of the latest engine, and what was expected of them.
struct Workers {
  std::mutex mutex;
  std::vector<int> tids;
  int number_of_threads = 0;
};

Workers& GetWorkers() {
  static Workers* workers = new Workers();
  return *workers;
}

void StoreWorkers(std::vector<int> tids, int number_of_threads) {
  Workers& workers = GetWorkers();
  std::lock_guard<std::mutex> lock(workers.mutex);
  workers.tids = std::move(tids);
  workers.number_of_threads = number_of_threads;
}

void LogHypr(const std::string& message) {
  ABSL_LOG(INFO) << message;
#if defined(__ANDROID__)
  // The app's native log level hides the line above.
  __android_log_write(ANDROID_LOG_INFO, "HYPR", message.c_str());
#endif  // defined(__ANDROID__)
}

std::string Describe(const std::vector<TaskThread>& threads) {
  std::string text;
  for (const TaskThread& thread : threads) {
    absl::StrAppend(&text, " ", thread.tid, " (", thread.name, ")");
  }
  return text;
}

}  // namespace

std::vector<TaskThread> ListThreads(const std::string& task_dir) {
  std::vector<TaskThread> threads;
  std::error_code error;
  std::filesystem::directory_iterator entry(task_dir, error);
  for (; !error && entry != std::filesystem::directory_iterator();
       entry.increment(error)) {
    TaskThread thread;
    if (!absl::SimpleAtoi(entry->path().filename().string(), &thread.tid)) {
      continue;
    }
    std::ifstream comm(entry->path() / "comm");
    if (!std::getline(comm, thread.name)) continue;
    threads.push_back(std::move(thread));
  }
  std::sort(threads.begin(), threads.end(),
            [](const TaskThread& a, const TaskThread& b) {
              return a.tid < b.tid;
            });
  return threads;
}

std::vector<TaskThread> NewThreadsNamed(const std::vector<TaskThread>& before,
                                        const std::vector<TaskThread>& after,
                                        absl::string_view name) {
  std::set<int> old_tids;
  for (const TaskThread& thread : before) old_tids.insert(thread.tid);
  std::vector<TaskThread> found;
  for (const TaskThread& thread : after) {
    if (thread.name == name && !old_tids.contains(thread.tid)) {
      found.push_back(thread);
    }
  }
  return found;
}

std::vector<ThreadTime> ReadThreadTimes(const std::string& task_dir,
                                        const std::vector<int>& tids) {
  std::vector<ThreadTime> times;
  for (const int tid : tids) {
    ThreadTime time;
    time.tid = tid;
    std::ifstream file(absl::StrCat(task_dir, "/", tid, "/stat"));
    std::string line;
    // The name, in parentheses, can hold spaces and parentheses itself, so
    // the fields are counted from the last one.
    if (std::getline(file, line) && line.rfind(')') != std::string::npos) {
      std::istringstream fields(line.substr(line.rfind(')') + 1));
      std::string skipped;
      // State to cmajflt, the 3rd to the 13th field of the line.
      for (int i = 0; i < 11; ++i) fields >> skipped;
      int64_t user = 0;
      int64_t system = 0;
      if (fields >> user >> system) time.ticks = user + system;
    }
    times.push_back(time);
  }
  return times;
}

std::vector<int> BusyThreads(const std::vector<ThreadTime>& times) {
  int64_t busiest = 0;
  for (const ThreadTime& time : times) {
    busiest = std::max(busiest, time.ticks.value_or(0));
  }
  std::vector<int> busy;
  if (busiest <= 0) return busy;
  for (const ThreadTime& time : times) {
    if (time.ticks.value_or(0) * 2 >= busiest) busy.push_back(time.tid);
  }
  return busy;
}

bool HasExpectedWorkers(int worker_count, int number_of_threads) {
  return number_of_threads > 0 && worker_count == number_of_threads - 1;
}

bool IsHintRequested(absl::string_view property) { return property == "1"; }

absl::Duration HintTarget(absl::string_view property) {
  double millis = 0;
  if (!absl::SimpleAtod(property, &millis) ||
      !(millis > 0 && millis <= 10000)) {
    millis = kDefaultTargetMillis;
  }
  return absl::Microseconds(millis * 1000);
}

ScopedWorkerDiscovery::ScopedWorkerDiscovery(int number_of_threads)
    : number_of_threads_(number_of_threads) {
  StoreWorkers({}, 0);
#if defined(__linux__)
  if (number_of_threads_ <= 0) return;
  // A thread name holds 15 characters.
  static std::atomic<int> count = 0;
  char old_name[16] = {0};
  if (prctl(PR_GET_NAME, old_name) != 0) return;
  const std::string name = absl::StrCat("hypr-xnn-", count++ % 100000);
  before_ = ListThreads(kTaskDir);
  if (prctl(PR_SET_NAME, name.c_str()) != 0) return;
  old_name_ = old_name;
  name_ = name;
#endif  // defined(__linux__)
}

ScopedWorkerDiscovery::~ScopedWorkerDiscovery() { RestoreName(); }

void ScopedWorkerDiscovery::RestoreName() {
#if defined(__linux__)
  if (!name_.empty()) prctl(PR_SET_NAME, old_name_.c_str());
#endif  // defined(__linux__)
  name_.clear();
}

void ScopedWorkerDiscovery::Finish() {
  if (name_.empty()) return;
  const std::string name = name_;
  RestoreName();
  const std::vector<TaskThread> after = ListThreads(kTaskDir);
  const std::vector<TaskThread> workers = NewThreadsNamed(before_, after, name);
  std::vector<int> tids;
  for (const TaskThread& worker : workers) tids.push_back(worker.tid);
  LogHypr(absl::StrCat("Decode workers: found ", tids.size(), ", expected ",
                       number_of_threads_ - 1, ":", Describe(workers)));
  StoreWorkers(std::move(tids), number_of_threads_);
}

DecodeHintSession::DecodeHintSession(std::function<int(int64_t)> report,
                                     std::function<void()> close,
                                     std::function<absl::Time()> now)
    : report_(std::move(report)),
      close_(std::move(close)),
      now_(std::move(now)),
      last_(now_()) {}

DecodeHintSession::~DecodeHintSession() {
  close_();
  LogHypr(absl::StrFormat(
      "Hint session ended: %d reports, %d failed, %.1f ms per token on average",
      reports_, failures_,
      reports_ > 0 ? total_nanos_ / 1e6 / reports_ : 0.0));
}

void DecodeHintSession::OnDecodeStep(int tokens) {
  const absl::Time now = now_();
  const absl::Duration step = now - last_;
  last_ = now;
  if (tokens <= 0) return;
  const int64_t nanos = absl::ToInt64Nanoseconds(step) / tokens;
  if (nanos <= 0) return;
  ++reports_;
  total_nanos_ += nanos;
  if (report_(nanos) != 0) ++failures_;
}

std::unique_ptr<DecodeHintSession> StartDecodeHint() {
#if defined(__ANDROID__)
  char property[PROP_VALUE_MAX] = {0};
  __system_property_get("debug.hypr.hint", property);
  if (!IsHintRequested(property)) return nullptr;

  std::vector<int> found;
  int number_of_threads = 0;
  {
    Workers& workers = GetWorkers();
    std::lock_guard<std::mutex> lock(workers.mutex);
    found = workers.tids;
    number_of_threads = workers.number_of_threads;
  }
  // Read once for each reply: the times grow as the model is used.
  const std::vector<ThreadTime> times = ReadThreadTimes(kTaskDir, found);
  const std::vector<int> busy = BusyThreads(times);
  if (!HasExpectedWorkers(busy.size(), number_of_threads)) {
    std::string used;
    for (const ThreadTime& time : times) {
      absl::StrAppend(&used, " ", time.tid, " (",
                      time.ticks.has_value() ? absl::StrCat(*time.ticks)
                                             : std::string("ended"),
                      ")");
    }
    LogHypr(absl::StrCat("No hint session: ", busy.size(),
                         " busy decode workers for ", number_of_threads,
                         " threads. CPU ticks:", used));
    return nullptr;
  }
  std::vector<int32_t> tids(busy.begin(), busy.end());
  tids.push_back(gettid());

  // APerformanceHint came with Android 13 (API 33).
  struct Api {
    void* (*get_manager)();
    void* (*create_session)(void*, const int32_t*, size_t, int64_t);
    int (*report)(void*, int64_t);
    void (*close_session)(void*);
  };
  static const Api api = [] {
    Api api = {};
    void* library = android_get_device_api_level() >= 33
                        ? dlopen("libandroid.so", RTLD_NOW)
                        : nullptr;
    if (library == nullptr) return api;
    api.get_manager = reinterpret_cast<decltype(api.get_manager)>(
        dlsym(library, "APerformanceHint_getManager"));
    api.create_session = reinterpret_cast<decltype(api.create_session)>(
        dlsym(library, "APerformanceHint_createSession"));
    api.report = reinterpret_cast<decltype(api.report)>(
        dlsym(library, "APerformanceHint_reportActualWorkDuration"));
    api.close_session = reinterpret_cast<decltype(api.close_session)>(
        dlsym(library, "APerformanceHint_closeSession"));
    return api;
  }();
  if (api.get_manager == nullptr || api.create_session == nullptr ||
      api.report == nullptr || api.close_session == nullptr) {
    LogHypr("No hint session: this Android version has no native hint API.");
    return nullptr;
  }

  char target_property[PROP_VALUE_MAX] = {0};
  __system_property_get("debug.hypr.hint_ms", target_property);
  const absl::Duration target = HintTarget(target_property);
  void* manager = api.get_manager();
  void* session =
      manager == nullptr
          ? nullptr
          : api.create_session(manager, tids.data(), tids.size(),
                               absl::ToInt64Nanoseconds(target));
  if (session == nullptr) {
    LogHypr("No hint session: the system did not create one.");
    return nullptr;
  }
  std::string threads;
  for (int32_t tid : tids) absl::StrAppend(&threads, " ", tid);
  LogHypr(absl::StrFormat(
      "Hint session started: target %.1f ms per token, threads%s",
      absl::ToDoubleMilliseconds(target), threads));
  return std::make_unique<DecodeHintSession>(
      [session](int64_t nanos) { return api.report(session, nanos); },
      [session] { api.close_session(session); }, [] { return absl::Now(); });
#else
  return nullptr;
#endif  // defined(__ANDROID__)
}

}  // namespace litert::lm
