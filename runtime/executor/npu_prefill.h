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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NPU_PREFILL_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NPU_PREFILL_H_

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/prefill_report.h"

namespace litert::lm {

// Layers of the KV cache. The NPU graph reads the cache of all but the last one
// and writes new entries for all of them.
constexpr int kNpuPrefillLayers = 15;
// Bytes of one row of the position table: cos 512, sin 512, local_cos 256 and
// local_sin 256.
constexpr int kNpuRopeRowBytes = 1536;

// The KV cache tensors of the CPU executor that hold its state at the moment.
// All entries must be set.
struct CpuCache {
  std::array<litert::TensorBuffer*, kNpuPrefillLayers> keys = {};
  std::array<litert::TensorBuffer*, kNpuPrefillLayers> values = {};
};

// One run of the NPU prefill graph, so that tests can stand in for the NPU.
class NpuPrefillRunner {
 public:
  virtual ~NpuPrefillRunner() = default;

  // The buffer of an input or output of the graph, or null if it has none.
  virtual litert::TensorBuffer* Input(absl::string_view name) = 0;
  virtual litert::TensorBuffer* Output(absl::string_view name) = 0;

  virtual absl::Status Run() = 0;
};

// Reads blocks of up to 128 prompt tokens on the NPU, keeps its own copy of the
// KV cache, and writes the new entries into the CPU's cache.
class NpuPrefill {
 public:
  // Loads and compiles the NPU graph. `cpu_model` is the model that the CPU
  // executor decodes with; the NPU graph has to match its KV cache. The message
  // of a returned error is short and can be shown to a user. The details are
  // logged.
  static absl::StatusOr<std::unique_ptr<NpuPrefill>> Create(
      const NpuPrefillOptions& options, litert::Environment& env,
      const litert::Model* cpu_model);

  // `rope` is the position table, one row of kNpuRopeRowBytes per position.
  static std::unique_ptr<NpuPrefill> CreateForTesting(
      std::unique_ptr<NpuPrefillRunner> runner, std::vector<int8_t> rope);

  // Overwrites positions [0, `count`) of the NPU's cache with the CPU's. Only
  // the first 2048 positions fit.
  absl::Status Refresh(const CpuCache& cpu, int count);

  // Reads the block of `count` tokens at positions `start`.. from the first
  // `count` rows of the embeddings, and adds its entries to both caches.
  absl::Status RunBlock(const litert::TensorBuffer& embeddings,
                        const litert::TensorBuffer& per_layer_embeddings,
                        int start, int count, CpuCache& cpu);

 private:
  NpuPrefill(std::unique_ptr<NpuPrefillRunner> runner,
             std::vector<int8_t> rope)
      : runner_(std::move(runner)), rope_(std::move(rope)) {}

  std::unique_ptr<NpuPrefillRunner> runner_;
  std::vector<int8_t> rope_;
};

// What an executor with the NPU option set keeps between prompts: the NPU while
// it works, why it does not, and the report of the prompt being read.
class NpuPrefillSession {
 public:
  // `npu` is null if it could not be set up, for the reason `off_reason`.
  NpuPrefillSession(std::unique_ptr<NpuPrefill> npu, std::string off_reason)
      : npu_(std::move(npu)), off_reason_(std::move(off_reason)) {}

  // Starts a prompt.
  void BeginPrefill(bool has_media, bool has_lora, int batch);

  // Whether a block of the current prompt at `position` can still go to the
  // NPU, so the prompt should be cut into blocks that it can take.
  bool MayUseNpu(int position) const;

  // Reads the block on the NPU and returns true. Otherwise returns false and
  // the caller has to read it on the CPU, from the same embeddings. The first
  // NPU block of a prompt, or after a CPU block, first copies positions
  // [0, `start`) of the CPU cache, which must be final at that moment.
  bool TryRunBlock(const litert::TensorBuffer& embeddings,
                   const litert::TensorBuffer& per_layer_embeddings, int start,
                   int count, CpuCache& cpu);

  // Records a block that the CPU read.
  void AddCpuBlock(int count, double ms);

  // The report of the current prompt so far.
  const PrefillReport& report() const { return report_; }

 private:
  void SetReason(const std::string& reason);

  std::unique_ptr<NpuPrefill> npu_;
  // Why `npu_` is null.
  std::string off_reason_;
  PrefillReport report_;
  bool has_media_ = false;
  bool has_lora_ = false;
  int batch_ = 1;
  // Whether the NPU's cache lacks positions that the CPU cache has.
  bool needs_refresh_ = true;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NPU_PREFILL_H_
