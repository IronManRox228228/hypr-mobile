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

#include "runtime/executor/npu_prefill.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl

namespace litert::lm {

// Not implemented yet.
absl::StatusOr<std::unique_ptr<NpuPrefill>> NpuPrefill::Create(
    const NpuPrefillOptions& options, litert::Environment& env,
    const litert::Model* cpu_model) {
  return absl::UnimplementedError("");
}

std::unique_ptr<NpuPrefill> NpuPrefill::CreateForTesting(
    std::unique_ptr<NpuPrefillRunner> runner, std::vector<int8_t> rope) {
  return std::unique_ptr<NpuPrefill>(
      new NpuPrefill(std::move(runner), std::move(rope)));
}

absl::Status NpuPrefill::Refresh(const CpuCache& cpu, int count) {
  return absl::UnimplementedError("");
}

absl::Status NpuPrefill::RunBlock(
    const litert::TensorBuffer& embeddings,
    const litert::TensorBuffer& per_layer_embeddings, int start, int count,
    CpuCache& cpu) {
  return absl::UnimplementedError("");
}

void NpuPrefillSession::BeginPrefill(bool has_media, bool has_lora,
                                     int batch) {}

bool NpuPrefillSession::MayUseNpu(int position) const { return false; }

bool NpuPrefillSession::TryRunBlock(
    const litert::TensorBuffer& embeddings,
    const litert::TensorBuffer& per_layer_embeddings, int start, int count,
    CpuCache& cpu) {
  return false;
}

void NpuPrefillSession::AddCpuBlock(int count, double ms) {}

}  // namespace litert::lm
