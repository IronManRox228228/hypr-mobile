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

#include "runtime/executor/context_ladder.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <dirent.h>
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif

#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "litert/cc/litert_buffer_ref.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_environment_options.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/engine/cpu_affinity_utils.h"
#include "runtime/executor/draft_width.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_executor_settings_utils.h"
#include "runtime/executor/llm_litert_mtp_drafter.h"
#include "runtime/executor/magic_number_configs_helper.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/logging.h"
#include "runtime/util/memory_mapped_file.h"
#include "runtime/util/status_macros.h"  // IWYU pragma: keep

namespace litert::lm {

struct LadderRuntime {
  // The bytes that the models of this step are compiled from, which nothing
  // else sees: compilation writes the context length into them.
  std::unique_ptr<MemoryMappedFile> model_file;
  std::unique_ptr<MemoryMappedFile> drafter_file;
  // Holds what the environment options point into.
  MagicNumberConfigsHelper helper;
  std::optional<litert::Environment> env;
  // Built with the step, and taken by the drafter that verifies on it.
  // Declared last, so that it is destroyed before the environment.
  std::unique_ptr<NarrowVerifyModel> narrow;
};

namespace {

constexpr absl::string_view kBuildThreadName = "hypr-build";

struct TestOverrides {
  std::optional<LadderSettings> settings;
  std::function<absl::Status(int)> before_build;
};

TestOverrides& GetTestOverrides() {
  static TestOverrides* overrides = new TestOverrides();
  return *overrides;
}

#if defined(__ANDROID__)
bool IsPropertyOff(const char* name) {
  char value[PROP_VALUE_MAX] = {0};
  __system_property_get(name, value);
  return absl::string_view(value) == "0";
}
#endif

// Whether dimension `length` is one that the environment replaces.
bool IsMagicLength(int64_t length) {
  if (length < 11 || length % 2 == 0) return false;
  for (int64_t i = 3; i * i <= length; i += 2) {
    if (length % i == 0) return false;
  }
  return true;
}

// Whether the decode signature has a mask over a context length that the
// environment replaces, and one output candidate.
bool HasReplaceableContextLength(ModelResources& resources) {
  auto model =
      resources.GetTFLiteModel(proto::LlmMetadata::TF_LITE_PREFILL_DECODE);
  if (!model.ok()) return false;
  auto signature = (*model)->FindSignature("decode");
  if (!signature) return false;
  bool has_magic_mask = false;
  for (absl::string_view name : signature->InputNames()) {
    if (!absl::StrContains(name, "mask")) continue;
    auto tensor = signature->InputTensor(name);
    if (!tensor) return false;
    auto type = tensor->RankedTensorType();
    if (!type || type->Layout().Rank() == 0) return false;
    if (IsMagicLength(
            type->Layout().Dimensions()[type->Layout().Rank() - 1])) {
      has_magic_mask = true;
    }
  }
  for (absl::string_view name : signature->OutputNames()) {
    if (!absl::StrContains(name, "logits")) continue;
    auto tensor = signature->OutputTensor(name);
    if (!tensor) return false;
    auto type = tensor->RankedTensorType();
    if (!type || type->Layout().Rank() == 0 ||
        type->Layout().Dimensions()[0] != 1) {
      return false;
    }
  }
  return has_magic_mask;
}

std::vector<EnvironmentOptions::Option> EnvironmentOptionsFor(
    LadderRuntime& runtime, ModelResources& resources,
    const LlmExecutorSettings& settings) {
  std::vector<EnvironmentOptions::Option> options =
      runtime.helper.GetLiteRtEnvOptions(resources, settings);
  options.push_back(litert::EnvironmentOptions::Option{
      litert::EnvironmentOptions::Tag::kAutoRegisterAccelerators,
      static_cast<int64_t>(
          litert::HwAcceleratorSet(litert::HwAccelerators::kCpu).value)});
  if (auto severity = GetMinLogSeverity()) {
    options.push_back(litert::EnvironmentOptions::Option{
        litert::EnvironmentOptions::Tag::kMinLoggerSeverity,
        static_cast<int64_t>(ToLiteRtLogSeverityInt8(*severity))});
  }
  return options;
}

absl::StatusOr<std::unique_ptr<litert::CompiledModel>> Compile(
    litert::Environment& env, MemoryMappedFile& file,
    litert::Options& options) {
  LITERT_ASSIGN_OR_RETURN(
      auto model,
      litert::CompiledModel::Create(
          env,
          litert::BufferRef<uint8_t>(static_cast<uint8_t*>(file.data()),
                                     file.length()),
          options));
  return std::make_unique<litert::CompiledModel>(std::move(model));
}

// The CPUs and the priority of the thread that starts a build, which the
// threads that the build creates get back.
struct ThreadPlacement {
  std::vector<int> cpus;
  // The CPUs for the build thread. Empty to leave it alone.
  std::vector<int> build_cpus;
  int nice = 0;
};

#if defined(__linux__)

constexpr int kBuildNiceIncrement = 10;

bool SetTidCpus(pid_t tid, const std::vector<int>& cpus) {
  cpu_set_t set;
  CPU_ZERO(&set);
  for (int cpu : cpus) CPU_SET(cpu, &set);
  return sched_setaffinity(tid, sizeof(set), &set) == 0;
}

// Whether a thread that lowered its priority may raise it again, which an
// unprivileged process is not sure to be allowed.
bool CanRestorePriority() {
  static const bool can = [] {
    bool result = false;
    std::thread probe([&result] {
      const int nice = getpriority(PRIO_PROCESS, 0);
      result = setpriority(PRIO_PROCESS, 0, nice + kBuildNiceIncrement) == 0 &&
               setpriority(PRIO_PROCESS, 0, nice) == 0;
    });
    probe.join();
    return result;
  }();
  return can;
}

ThreadPlacement ReadThreadPlacement() {
  ThreadPlacement placement;
  placement.cpus = GetCallerCpus();
  placement.nice = getpriority(PRIO_PROCESS, 0);
  if (!placement.cpus.empty()) {
    const int num_cpus = sysconf(_SC_NPROCESSORS_CONF);
    const CoreSelection fast = SelectFastCores(
        ReadCpuReadings("/sys/devices/system/cpu", num_cpus), placement.cpus,
        /*thread_count=*/1);
    if (!fast.cores.empty()) {
      for (int cpu : placement.cpus) {
        if (std::find(fast.cores.begin(), fast.cores.end(), cpu) ==
            fast.cores.end()) {
          placement.build_cpus.push_back(cpu);
        }
      }
    }
  }
  return placement;
}

// Names the calling thread, and moves it out of the way of the threads that
// decode.
void EnterBuildThread(const ThreadPlacement& placement) {
  pthread_setname_np(pthread_self(), std::string(kBuildThreadName).c_str());
  if (!placement.build_cpus.empty()) SetTidCpus(0, placement.build_cpus);
  if (CanRestorePriority()) {
    setpriority(PRIO_PROCESS, 0, placement.nice + kBuildNiceIncrement);
  }
}

// Gives the build thread and the threads it created, which have its name and
// inherit its placement, the placement of the thread that started the build.
// The thread pool of the new model would otherwise stay on the slow cores.
void RestoreBuildThreads(const ThreadPlacement& placement) {
  DIR* dir = opendir("/proc/self/task");
  if (dir == nullptr) return;
  while (dirent* entry = readdir(dir)) {
    const pid_t tid = atoi(entry->d_name);
    if (tid <= 0) continue;
    const std::string path =
        absl::StrCat("/proc/self/task/", entry->d_name, "/comm");
    FILE* file = fopen(path.c_str(), "r");
    if (file == nullptr) continue;
    char name[32] = {0};
    const bool read = fgets(name, sizeof(name), file) != nullptr;
    fclose(file);
    if (!read) continue;
    name[strcspn(name, "\n")] = '\0';
    if (kBuildThreadName != name) continue;
    if (!placement.cpus.empty()) SetTidCpus(tid, placement.cpus);
    setpriority(PRIO_PROCESS, tid, placement.nice);
  }
  closedir(dir);
}

#else

ThreadPlacement ReadThreadPlacement() { return {}; }
void EnterBuildThread(const ThreadPlacement& placement) {}
void RestoreBuildThreads(const ThreadPlacement& placement) {}

#endif  // defined(__linux__)

}  // namespace

LadderSettings ReadLadderSettings() {
  if (GetTestOverrides().settings.has_value()) {
    return *GetTestOverrides().settings;
  }
  LadderSettings settings;
#if defined(__ANDROID__)
  settings.enabled = !IsPropertyOff("debug.hypr.ladder");
  settings.early = !IsPropertyOff("debug.hypr.ladder_early");
#endif
  return settings;
}

void SetContextLadderForTesting(
    std::optional<LadderSettings> settings,
    std::function<absl::Status(int length)> before_build) {
  GetTestOverrides().settings = settings;
  GetTestOverrides().before_build = std::move(before_build);
}

std::unique_ptr<ContextLadder> ContextLadder::Create(
    const LlmExecutorSettings& executor_settings, ModelResources* resources) {
  const LadderSettings settings = ReadLadderSettings();
  if (!settings.enabled || resources == nullptr ||
      executor_settings.GetBackend() != Backend::CPU ||
      executor_settings.GetMaxNumTokens() <=
          static_cast<uint32_t>(kContextLadder[0].length)) {
    return nullptr;
  }
  const auto& advanced = executor_settings.GetAdvancedSettings();
  if (advanced.has_value() &&
      (!advanced->configure_magic_numbers || advanced->enable_profiling)) {
    return nullptr;
  }
  if (!HasReplaceableContextLength(*resources)) {
    LogHypr("context ladder off: the model has one context length");
    return nullptr;
  }
  auto mapping = resources->MapTFLiteModelPrivately(
      proto::LlmMetadata::TF_LITE_PREFILL_DECODE);
  if (!mapping.ok()) {
    LogHypr(absl::StrCat("context ladder off: ", mapping.status().message()));
    return nullptr;
  }
  return absl::WrapUnique(
      new ContextLadder(executor_settings, resources, settings.early));
}

ContextLadder::ContextLadder(const LlmExecutorSettings& executor_settings,
                             ModelResources* resources, bool early)
    : executor_settings_(executor_settings),
      resources_(resources),
      limit_(executor_settings.GetMaxNumTokens()),
      early_(early) {}

ContextLadder::~ContextLadder() {
  if (pending_ != nullptr && pending_->thread.joinable()) {
    pending_->thread.join();
  }
}

int ContextLadder::LengthFor(int tokens) const {
  for (const LadderStep& step : kContextLadder) {
    if (step.length < limit_ && tokens <= step.length) {
      return step.length;
    }
  }
  return limit_;
}

int ContextLadder::EarlyLength(int length, int in_use) const {
  if (!early_ || length >= limit_) {
    return 0;
  }
  for (const LadderStep& step : kContextLadder) {
    if (step.length == length && in_use >= length - step.early_margin) {
      return LengthFor(length + 1);
    }
  }
  return 0;
}

absl::StatusOr<ContextLadder::Job> ContextLadder::Prepare(int length,
                                                          bool with_drafter) {
  LlmExecutorSettings settings = executor_settings_;
  settings.SetMaxNumTokens(length);

  auto runtime = std::make_shared<LadderRuntime>();
  ABSL_ASSIGN_OR_RETURN(
      runtime->model_file,
      resources_->MapTFLiteModelPrivately(
          proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  auto env_options = EnvironmentOptionsFor(*runtime, *resources_, settings);

  ABSL_ASSIGN_OR_RETURN(
      auto litert_model,
      resources_->GetTFLiteModel(proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  LITERT_ASSIGN_OR_RETURN(auto decode_signature,
                          litert_model->FindSignature("decode"));
  ABSL_ASSIGN_OR_RETURN(
      ModelSignatures signatures,
      GetModelSignaturesFromInputOutputNames(decode_signature.InputNames(),
                                             decode_signature.OutputNames()));
  ABSL_ASSIGN_OR_RETURN(
      auto options,
      CreateCompilationOptions(
          settings,
          settings.GetActivationDataType().value_or(ActivationDataType::FLOAT16),
          &signatures, /*cache_suffix=*/std::nullopt, resources_));
  ABSL_RETURN_IF_ERROR(SetExternalWeightOptions(
      *resources_, proto::LlmMetadata::TF_LITE_PREFILL_DECODE, options));

  std::optional<litert::Options> drafter_options;
  if (with_drafter) {
    ABSL_ASSIGN_OR_RETURN(
        runtime->drafter_file,
        resources_->MapTFLiteModelPrivately(
            proto::LlmMetadata::TF_LITE_MTP_DRAFTER));
    ABSL_ASSIGN_OR_RETURN(
        drafter_options,
        CreateMtpDrafterCompilationOptions(*resources_, settings));
  }

  // The width-2 verify model, if rounds may use one. A step does without it
  // rather than fail.
  std::unique_ptr<MemoryMappedFile> narrow_file;
  std::optional<litert::Options> narrow_options;
  if (with_drafter && GetDraftGuesses() != 3) {
    auto file = resources_->MapTFLiteModelPrivately(
        proto::LlmMetadata::TF_LITE_PREFILL_DECODE);
    auto made = CreateNarrowVerifyOptions(*resources_, settings);
    if (file.ok() && made.ok()) {
      narrow_file = *std::move(file);
      narrow_options = *std::move(made);
    }
  }

  return Job([runtime = std::move(runtime),
              narrow_file = std::move(narrow_file),
              narrow_options = std::move(narrow_options),
              env_options = std::move(env_options),
              options = std::move(options),
              drafter_options = std::move(drafter_options), length,
              before_build = GetTestOverrides().before_build]() mutable
                 -> absl::StatusOr<std::unique_ptr<LadderInstance>> {
    const absl::Time start = absl::Now();
    if (before_build) {
      ABSL_RETURN_IF_ERROR(before_build(length));
    }
    LITERT_ASSIGN_OR_RETURN(auto env, litert::Environment::Create(
                                          litert::EnvironmentOptions(
                                              env_options)));
    runtime->env.emplace(std::move(env));
    auto instance = std::make_unique<LadderInstance>();
    instance->runtime = runtime;
    instance->length = length;
    ABSL_ASSIGN_OR_RETURN(
        instance->model,
        Compile(*runtime->env, *runtime->model_file, options));
    if (drafter_options.has_value()) {
      ABSL_ASSIGN_OR_RETURN(instance->drafter,
                            Compile(*runtime->env, *runtime->drafter_file,
                                    *drafter_options));
    }
    if (narrow_options.has_value()) {
      // After the models that the step cannot do without.
      auto narrow = CompileNarrowVerifyModel(
          *runtime->env, std::move(narrow_file), *narrow_options);
      if (narrow.ok()) {
        runtime->narrow = *std::move(narrow);
      } else {
        LogHypr(absl::StrCat("width-2 verify not built for ", length, ": ",
                             narrow.status().message()));
      }
    }
    instance->build_ms = absl::ToDoubleMilliseconds(absl::Now() - start);
    instance->rss_anon_kb = ReadRssAnonKb();
    return instance;
  });
}

void ContextLadder::StartBuild(int length, bool with_drafter) {
  Reap();
  if (pending_ != nullptr || length == failed_length_) {
    return;
  }
  auto job = Prepare(length, with_drafter);
  if (!job.ok()) {
    failed_length_ = length;
    LogHypr(absl::StrCat("context build of ", length,
                         " failed: ", job.status().message()));
    return;
  }
  pending_ = std::make_unique<Pending>();
  pending_->length = length;
  const ThreadPlacement placement = ReadThreadPlacement();
  pending_->hurry = [placement] { RestoreBuildThreads(placement); };
  pending_->thread = std::thread(
      [pending = pending_.get(), job = *std::move(job), placement]() mutable {
        EnterBuildThread(placement);
        pending->result = job();
        // The job holds the runtime, which the instance alone should own.
        job = nullptr;
        RestoreBuildThreads(placement);
        pending->done = true;
      });
}

void ContextLadder::Reap() {
  if (pending_ == nullptr || !pending_->done) {
    return;
  }
  if (!pending_->result.ok()) {
    failed_length_ = pending_->length;
    LogHypr(absl::StrCat("context build of ", pending_->length,
                         " failed: ", pending_->result.status().message()));
  } else if (!pending_->dropped) {
    return;
  }
  pending_->thread.join();
  pending_.reset();
}

void ContextLadder::DropIfShrunk(int length, int in_use) {
  if (pending_ != nullptr && (pending_->length <= length ||
                              EarlyLength(length, in_use) == 0)) {
    pending_->dropped = true;
  }
  Reap();
}

void ContextLadder::Drop() {
  if (pending_ != nullptr) {
    pending_->dropped = true;
  }
  Reap();
}

int ContextLadder::pending_length() const {
  return pending_ != nullptr && !pending_->dropped ? pending_->length : 0;
}

bool ContextLadder::pending_ready() const {
  return pending_length() != 0 && pending_->done;
}

void ContextLadder::WaitForBuildForTesting() {
  while (pending_ != nullptr && !pending_->done) {
    absl::SleepFor(absl::Milliseconds(1));
  }
}

absl::StatusOr<ContextLadder::Taken> ContextLadder::Take(int length,
                                                         bool with_drafter) {
  Taken taken;
  auto failed = [length](const absl::Status& status) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Could not build the model for a context of ", length,
                     " tokens: ", status.message()));
  };
  if (pending_ != nullptr) {
    const absl::Time start = absl::Now();
    const bool wanted = !pending_->dropped && pending_->length == length;
    if (!pending_->done) pending_->hurry();
    pending_->thread.join();
    taken.wait_ms = absl::ToDoubleMilliseconds(absl::Now() - start);
    std::unique_ptr<Pending> pending = std::move(pending_);
    if (wanted) {
      if (!pending->result.ok()) {
        failed_length_ = length;
        return failed(pending->result.status());
      }
      taken.instance = *std::move(pending->result);
      taken.prepared = true;
    }
  }
  if (taken.instance == nullptr) {
    auto job = Prepare(length, with_drafter);
    if (!job.ok()) return failed(job.status());
    auto instance = (*job)();
    if (!instance.ok()) return failed(instance.status());
    taken.instance = *std::move(instance);
  }
  if (with_drafter && taken.instance->drafter == nullptr) {
    auto drafter = CompileDrafter(*taken.instance->runtime, length);
    if (!drafter.ok()) return failed(drafter.status());
    taken.instance->drafter = *std::move(drafter);
  }
  failed_length_ = 0;
  return taken;
}

absl::StatusOr<std::unique_ptr<NarrowVerifyModel>>
ContextLadder::TakeNarrowVerify(LadderRuntime& runtime, int length) {
  if (runtime.narrow != nullptr) {
    return std::move(runtime.narrow);
  }
  LlmExecutorSettings settings = executor_settings_;
  settings.SetMaxNumTokens(length);
  RET_CHECK(runtime.env.has_value());
  return BuildNarrowVerifyModel(*runtime.env, *resources_, settings);
}

absl::StatusOr<std::unique_ptr<litert::CompiledModel>>
ContextLadder::CompileDrafter(LadderRuntime& runtime, int length) {
  LlmExecutorSettings settings = executor_settings_;
  settings.SetMaxNumTokens(length);
  ABSL_ASSIGN_OR_RETURN(
      runtime.drafter_file,
      resources_->MapTFLiteModelPrivately(
          proto::LlmMetadata::TF_LITE_MTP_DRAFTER));
  ABSL_ASSIGN_OR_RETURN(
      auto options, CreateMtpDrafterCompilationOptions(*resources_, settings));
  RET_CHECK(runtime.env.has_value());
  return Compile(*runtime.env, *runtime.drafter_file, options);
}

}  // namespace litert::lm
