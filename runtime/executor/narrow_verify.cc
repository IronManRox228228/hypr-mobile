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

#include "runtime/executor/narrow_verify.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "litert/cc/litert_buffer_ref.h"  // from @litert
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_executor_settings_utils.h"
#include "runtime/executor/log_hypr.h"
#include "runtime/executor/verify_width_patch.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/memory_mapped_file.h"
#include "runtime/util/status_macros.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

std::atomic<bool> g_fail_for_testing = false;

}  // namespace

void SetNarrowVerifyFailureForTesting(bool fail) { g_fail_for_testing = fail; }

absl::StatusOr<litert::Options> CreateNarrowVerifyOptions(
    ModelResources& resources, const LlmExecutorSettings& executor_settings) {
  LlmExecutorSettings settings = executor_settings;
  settings.SetSelectedSignatures({"verify"});
  ABSL_ASSIGN_OR_RETURN(
      auto options,
      CreateCompilationOptions(
          settings,
          settings.GetActivationDataType().value_or(ActivationDataType::FLOAT16),
          /*signatures=*/std::nullopt, /*cache_suffix=*/std::nullopt,
          &resources));
  ABSL_RETURN_IF_ERROR(SetExternalWeightOptions(
      resources, proto::LlmMetadata::TF_LITE_PREFILL_DECODE, options));
  return options;
}

absl::StatusOr<std::unique_ptr<NarrowVerifyModel>> CompileNarrowVerifyModel(
    litert::Environment& env, std::unique_ptr<MemoryMappedFile> file,
    litert::Options& options) {
  if (g_fail_for_testing) {
    return absl::ResourceExhaustedError("out of memory");
  }
  const absl::Time start = absl::Now();
  const int64_t rss_before = ReadRssAnonKb();
  auto narrow = std::make_unique<NarrowVerifyModel>();
  narrow->file = std::move(file);
  uint8_t* data = static_cast<uint8_t*>(narrow->file->data());
  const std::string error =
      PatchVerifyWidth(data, narrow->file->length(), kNarrowVerifyWidth);
  if (!error.empty()) {
    return absl::FailedPreconditionError(
        absl::StrCat("Could not rewrite verify to width 2: ", error));
  }
  LITERT_ASSIGN_OR_RETURN(
      auto model,
      litert::CompiledModel::Create(
          env, litert::BufferRef<uint8_t>(data, narrow->file->length()),
          options));
  narrow->model = std::make_unique<litert::CompiledModel>(std::move(model));
  narrow->build_ms = absl::ToDoubleMilliseconds(absl::Now() - start);
  narrow->memory_kb = ReadRssAnonKb() - rss_before;
  LogHypr(absl::StrCat("width-2 verify built in ",
                       static_cast<int>(narrow->build_ms), " ms, ",
                       narrow->memory_kb / 1024, " MB more RssAnon"));
  return narrow;
}

absl::StatusOr<std::unique_ptr<NarrowVerifyModel>> BuildNarrowVerifyModel(
    litert::Environment& env, ModelResources& resources,
    const LlmExecutorSettings& executor_settings) {
  ABSL_ASSIGN_OR_RETURN(auto file,
                        resources.MapTFLiteModelPrivately(
                            proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  ABSL_ASSIGN_OR_RETURN(
      auto options, CreateNarrowVerifyOptions(resources, executor_settings));
  return CompileNarrowVerifyModel(env, std::move(file), options);
}

}  // namespace litert::lm
