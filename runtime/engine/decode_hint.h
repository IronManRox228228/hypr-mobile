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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_ENGINE_DECODE_HINT_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_ENGINE_DECODE_HINT_H_

// Android's performance hint for the threads that decode, behind the system
// property debug.hypr.hint. The XNNPACK workers are found by a thread name they
// inherit from the thread that creates the engine, as nothing hands out their
// ids. Everything is logged under the tag HYPR.

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "runtime/executor/prefill_report.h"

namespace litert::lm {

struct TaskThread {
  int tid = 0;
  std::string name;
};

// The threads listed under `task_dir`, which is /proc/self/task on a device,
// ordered by id. A thread whose name cannot be read is left out.
std::vector<TaskThread> ListThreads(const std::string& task_dir);

// The threads of `after` that are called `name` and are not in `before`.
std::vector<TaskThread> NewThreadsNamed(const std::vector<TaskThread>& before,
                                        const std::vector<TaskThread>& after,
                                        absl::string_view name);

// A thread and the CPU time it has used, or nullopt when it cannot be read, as
// for a thread that has ended.
struct ThreadTime {
  int tid = 0;
  std::optional<int64_t> ticks;
};

// The user and system time, in clock ticks, of each of `tids` under
// `task_dir`.
std::vector<ThreadTime> ReadThreadTimes(const std::string& task_dir,
                                        const std::vector<int>& tids);

// The threads of `times` that have used at least half as much CPU time as the
// busiest of them. The name scan also finds threads that took no part in the
// kernels. None, while none has used any time.
std::vector<int> BusyThreads(const std::vector<ThreadTime>& times);

// A CPU kernel pool of `number_of_threads` adds one thread fewer than that, as
// the thread that decodes takes a share itself.
bool HasExpectedWorkers(int worker_count, int number_of_threads);

// Whether the value of debug.hypr.hint turns the hint on.
bool IsHintRequested(absl::string_view property);

// The target time per token that the value of debug.hypr.hint_ms asks for.
absl::Duration HintTarget(absl::string_view property);

// Gives the calling thread a name of its own while an engine is created, so
// that the threads it starts meanwhile can be told from the others.
class ScopedWorkerDiscovery {
 public:
  // `number_of_threads` is that of the CPU backend, or 0 for an engine that
  // decodes elsewhere, which has no workers to find.
  explicit ScopedWorkerDiscovery(int number_of_threads);
  // Restores the name and forgets the workers, unless Finish() stored them.
  ~ScopedWorkerDiscovery();

  ScopedWorkerDiscovery(const ScopedWorkerDiscovery&) = delete;
  ScopedWorkerDiscovery& operator=(const ScopedWorkerDiscovery&) = delete;

  // Call when the engine has been created. Restores the name, and stores and
  // logs the workers.
  void Finish();

 private:
  void RestoreName();

  int number_of_threads_;
  std::string name_;
  std::string old_name_;
  std::vector<TaskThread> before_;
};

// One hint session, for the decode of one reply. It is closed when destroyed.
class DecodeHintSession : public DecodeStepListener {
 public:
  // `report` takes the time per token in nanoseconds and returns 0 on success.
  DecodeHintSession(std::function<int(int64_t)> report,
                    std::function<void()> close,
                    std::function<absl::Time()> now);
  ~DecodeHintSession() override;

  void OnDecodeStep(int tokens) override;

 private:
  std::function<int(int64_t)> report_;
  std::function<void()> close_;
  std::function<absl::Time()> now_;
  absl::Time last_;
  int reports_ = 0;
  int failures_ = 0;
  int64_t total_nanos_ = 0;
};

// Reads the two properties and, when asked for, opens a hint session for the
// calling thread and the workers. Returns null when the hint is off, the
// workers are not the expected ones, or the device has no hint sessions. Call
// it on the thread that decodes, just before the decode.
std::unique_ptr<DecodeHintSession> StartDecodeHint();

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_ENGINE_DECODE_HINT_H_
