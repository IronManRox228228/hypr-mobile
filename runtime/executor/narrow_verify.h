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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NARROW_VERIFY_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NARROW_VERIFY_H_

// A second compiled model of the base model that has only the "verify"
// signature, at width 2. It shares the KV cache and the weight cache with the
// model that it is next to.

#include <cstdint>
#include <memory>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/util/memory_mapped_file.h"

namespace litert::lm {

inline constexpr int kNarrowVerifyWidth = 2;

struct NarrowVerifyModel {
  // The rewritten bytes that the model is compiled from, which nothing else
  // sees. Declared first, so that it is destroyed last.
  std::unique_ptr<MemoryMappedFile> file;
  std::unique_ptr<litert::CompiledModel> model;
  double build_ms = 0;
  // How much the anonymous resident memory of the process grew. 0 when
  // unknown.
  int64_t memory_kb = 0;
};

// The options that the narrow model is compiled with.
absl::StatusOr<litert::Options> CreateNarrowVerifyOptions(
    ModelResources& resources, const LlmExecutorSettings& executor_settings);

// Rewrites the private mapping `file` of the base model to a verify width of 2
// and compiles it. Logs what it cost under the tag HYPR.
absl::StatusOr<std::unique_ptr<NarrowVerifyModel>> CompileNarrowVerifyModel(
    litert::Environment& env, std::unique_ptr<MemoryMappedFile> file,
    litert::Options& options);

// The two above on a new private mapping of the base model of `resources`.
absl::StatusOr<std::unique_ptr<NarrowVerifyModel>> BuildNarrowVerifyModel(
    litert::Environment& env, ModelResources& resources,
    const LlmExecutorSettings& executor_settings);

// Makes every later build fail, as running out of memory would.
void SetNarrowVerifyFailureForTesting(bool fail);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NARROW_VERIFY_H_
