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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_CONTEXT_LADDER_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_CONTEXT_LADDER_H_

// A model whose context length is a magic number is compiled for one length,
// and every step costs in proportion to that length, however few tokens are in
// it. The context ladder runs a chat on a model compiled for a short length and
// moves it to one compiled for a longer length as the chat grows, up to the
// limit that the user set.

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <thread>  // NOLINT
#include <vector>

#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/log_hypr.h"
#include "runtime/executor/narrow_verify.h"

namespace litert::lm {

struct LadderStep {
  // Tokens that the model of this step holds.
  int length;
  // The model of the next step is built ahead of time once fewer than this
  // many of them are free.
  int early_margin;
};

// The steps below the limit of the user, which is always the last step.
inline constexpr LadderStep kContextLadder[] = {{1024, 124}, {2048, 148}};

// Tokens to write that a step has to have room for after a prompt, so that an
// ordinary short reply does not end up moving to the next step.
inline constexpr int kLadderPromptRoom = 256;

// Free tokens that a decode or verify step needs. It covers the drafted tokens
// and the verified one, and the width of the verify pass. With fewer, the chat
// moves to the next step before the step runs.
inline constexpr int kLadderStepHeadroom = 16;

struct LadderSettings {
  bool enabled = false;
  // Whether the next step is built in the background before it is needed.
  bool early = true;
};

// On Android, the ladder is on unless the system property debug.hypr.ladder is
// "0", and builds ahead unless debug.hypr.ladder_early is "0". Elsewhere it is
// off.
LadderSettings ReadLadderSettings();

// Replaces what ReadLadderSettings() returns, and runs `before_build` at the
// start of every build of a step, on the thread that builds. A build fails with
// the error that `before_build` returns. `std::nullopt` and nullptr restore the
// default.
void SetContextLadderForTesting(
    std::optional<LadderSettings> settings,
    std::function<absl::Status(int length)> before_build = nullptr);

// What the compiled models of one step live on.
struct LadderRuntime;

struct LadderInstance {
  LadderInstance() = default;
  LadderInstance(const LadderInstance&) = delete;
  // A default move assignment would destroy the old runtime before the models
  // that live on it.
  LadderInstance& operator=(const LadderInstance&) = delete;

  // Declared before the models, so that it is destroyed after them.
  std::shared_ptr<LadderRuntime> runtime;
  std::unique_ptr<litert::CompiledModel> model;
  // Null when the step was built without the MTP drafter.
  std::unique_ptr<litert::CompiledModel> drafter;
  int length = 0;
  double build_ms = 0;
  // Anonymous resident memory right after the build.
  int64_t rss_anon_kb = 0;
};

// Builds the compiled models of the steps. All methods are called from the
// thread that runs the executor.
class ContextLadder {
 public:
  struct Taken {
    std::unique_ptr<LadderInstance> instance;
    // Whether it was built ahead of time.
    bool prepared = false;
    // How long the caller waited for the build.
    double wait_ms = 0;
  };

  // Returns null when the ladder does not apply: it is off, the backend is not
  // the CPU, the limit is not above the first step, or the model's context
  // length is not a magic number. `resources` has to outlive the ladder, and no
  // model of `resources` that the ladder compiles may be compiled elsewhere:
  // compilation writes the length into the model's bytes.
  static std::unique_ptr<ContextLadder> Create(
      const LlmExecutorSettings& executor_settings, ModelResources* resources);

  // Waits for a build that is running.
  ~ContextLadder();

  ContextLadder(const ContextLadder&) = delete;
  ContextLadder& operator=(const ContextLadder&) = delete;

  int limit() const { return limit_; }

  // The shortest step that holds `tokens`, or the limit.
  int LengthFor(int tokens) const;

  // The step to build ahead of time for a chat of `in_use` tokens at a step of
  // `length`, or 0.
  int EarlyLength(int length, int in_use) const;

  // Starts building the step of `length` on a background thread. Does nothing
  // while another build is held, or if building `length` failed before.
  void StartBuild(int length, bool with_drafter);

  // Drops the step built ahead of time if the chat, now of `in_use` tokens at
  // a step of `length`, is no longer near the end of that step. It is freed
  // once its build is done, without waiting for it.
  void DropIfShrunk(int length, int in_use);

  // Drops the step built ahead of time.
  void Drop();

  // The length of the step that is built or being built ahead of time and not
  // dropped, or 0.
  int pending_length() const;

  // Whether Take(pending_length()) returns without waiting.
  bool pending_ready() const;

  // Waits until the build ahead of time, if any, has finished.
  void WaitForBuildForTesting();

  // The step of `length`: the one built ahead of time if it has that length,
  // waiting for it if need be, or else one built now.
  absl::StatusOr<Taken> Take(int length, bool with_drafter);

  // The width-2 verify model for the step of `runtime`, of `length`: the one
  // that the step was built with, or else one compiled now.
  absl::StatusOr<std::unique_ptr<NarrowVerifyModel>> TakeNarrowVerify(
      LadderRuntime& runtime, int length);

  // Compiles the MTP drafter for the step of `runtime`, which was built
  // without it.
  absl::StatusOr<std::unique_ptr<litert::CompiledModel>> CompileDrafter(
      LadderRuntime& runtime, int length);

 private:
  using Job =
      absl::AnyInvocable<absl::StatusOr<std::unique_ptr<LadderInstance>>()>;

  struct Pending {
    int length = 0;
    bool dropped = false;
    std::atomic<bool> done = false;
    absl::StatusOr<std::unique_ptr<LadderInstance>> result =
        absl::UnknownError("The build did not run.");
    // Gives the build its caller's priority, once the caller waits for it.
    std::function<void()> hurry;
    std::thread thread;
  };

  ContextLadder(const LlmExecutorSettings& executor_settings,
                ModelResources* resources, bool early);

  // Does what a build reads of the model resources, and returns what is left,
  // which any thread can run.
  absl::StatusOr<Job> Prepare(int length, bool with_drafter);

  // Frees a dropped build that has finished.
  void Reap();

  LlmExecutorSettings executor_settings_;
  ModelResources* resources_;
  const int limit_;
  const bool early_;
  // The length whose build failed last, which is not built ahead again.
  int failed_length_ = 0;
  std::unique_ptr<Pending> pending_;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_CONTEXT_LADDER_H_
