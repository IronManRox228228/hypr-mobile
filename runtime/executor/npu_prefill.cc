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

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <fstream>
#include <memory>
#include <string>
#include <system_error>  // NOLINT: Required for std::error_code.
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/options/litert_mediatek_options.h"  // from @litert
#include "runtime/executor/npu_prefill_util.h"
#include "runtime/util/status_macros.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

using ::litert::TensorBuffer;
using ::litert::TensorBufferScopedLock;
using npu_prefill::kBlock;
using npu_prefill::kNpuContext;

constexpr int kCachedLayers = kNpuPrefillLayers - 1;
constexpr int kEmbeddingDim = 1536;
constexpr int kPerLayerDim = 35 * 256;
constexpr int kMaskWidth = kNpuContext + kBlock;
constexpr char kSignature[] = "prefill_128";

int LayerDim(int layer) {
  return layer == 4 || layer == 9 || layer == 14 ? 512 : 256;
}

// The part of an error message that is shown to the user.
std::string Short(absl::string_view message) {
  message = message.substr(0, message.find('\n'));
  constexpr size_t kMaxLength = 80;
  if (message.size() <= kMaxLength) return std::string(message);
  return absl::StrCat(message.substr(0, kMaxLength), "...");
}

// A locked tensor buffer viewed as elements of type T.
template <typename T>
struct Locked {
  TensorBufferScopedLock lock;
  absl::Span<T> data;
};

template <typename T>
absl::StatusOr<Locked<T>> Lock(TensorBuffer* buffer,
                               TensorBuffer::LockMode mode, size_t elements) {
  if (buffer == nullptr) {
    return absl::InternalError("A tensor buffer is missing.");
  }
  LITERT_ASSIGN_OR_RETURN(const size_t bytes, buffer->PackedSize());
  if (bytes != elements * sizeof(T)) {
    return absl::InternalError(absl::StrCat("A tensor has ", bytes,
                                            " bytes, expected ",
                                            elements * sizeof(T), "."));
  }
  LITERT_ASSIGN_OR_RETURN(auto lock_and_addr,
                          TensorBufferScopedLock::Create(*buffer, mode));
  return Locked<T>{std::move(lock_and_addr.first),
                   absl::MakeSpan(static_cast<T*>(lock_and_addr.second),
                                  elements)};
}

// Positions in a CPU cache tensor of `dim` channels.
absl::StatusOr<int> CpuContext(TensorBuffer* buffer, int dim) {
  if (buffer == nullptr) {
    return absl::InternalError("A CPU cache tensor is missing.");
  }
  LITERT_ASSIGN_OR_RETURN(const size_t bytes, buffer->PackedSize());
  if (bytes == 0 || bytes % dim != 0) {
    return absl::InternalError("A CPU cache tensor has an unexpected size.");
  }
  return static_cast<int>(bytes / dim);
}

// Copies the first `count` rows of `source`, which has one row of `row` floats
// per token, into the block's input and zeroes the rest of it.
absl::Status CopyRows(const TensorBuffer& source, TensorBuffer* input, int row,
                      int count) {
  LITERT_ASSIGN_OR_RETURN(TensorBuffer from, source.Duplicate());
  LITERT_ASSIGN_OR_RETURN(const size_t bytes, from.PackedSize());
  const size_t wanted = static_cast<size_t>(count) * row * sizeof(float);
  if (bytes < wanted) {
    return absl::InternalError("The embeddings are smaller than the block.");
  }
  ABSL_ASSIGN_OR_RETURN(
      auto in, Lock<float>(&from, TensorBuffer::LockMode::kRead,
                           bytes / sizeof(float)));
  ABSL_ASSIGN_OR_RETURN(
      auto out, Lock<float>(input, TensorBuffer::LockMode::kWrite,
                            static_cast<size_t>(kBlock) * row));
  std::memcpy(out.data.data(), in.data.data(), wanted);
  std::memset(out.data.data() + static_cast<size_t>(count) * row, 0,
              (kBlock - count) * row * sizeof(float));
  return absl::OkStatus();
}

#if !defined(LITERT_DISABLE_NPU)

class LiteRtNpuPrefillRunner : public NpuPrefillRunner {
 public:
  using Buffers = absl::flat_hash_map<absl::string_view, TensorBuffer>;

  LiteRtNpuPrefillRunner(std::unique_ptr<litert::Model> model,
                         litert::CompiledModel compiled, Buffers inputs,
                         Buffers outputs)
      : model_(std::move(model)),
        compiled_(std::move(compiled)),
        inputs_(std::move(inputs)),
        outputs_(std::move(outputs)) {}

  TensorBuffer* Input(absl::string_view name) override {
    auto it = inputs_.find(name);
    return it == inputs_.end() ? nullptr : &it->second;
  }

  TensorBuffer* Output(absl::string_view name) override {
    auto it = outputs_.find(name);
    return it == outputs_.end() ? nullptr : &it->second;
  }

  absl::Status Run() override {
    LITERT_RETURN_IF_ERROR(compiled_.Run(kSignature, inputs_, outputs_));
    return absl::OkStatus();
  }

 private:
  // The model has to outlive the compiled model, which outlives the buffers.
  // The buffer maps are keyed by names that the model owns.
  std::unique_ptr<litert::Model> model_;
  litert::CompiledModel compiled_;
  Buffers inputs_;
  Buffers outputs_;
};

// What a tensor of the NPU graph has to look like.
struct ExpectedTensor {
  std::string name;
  litert::ElementType type;
  std::vector<int> shape;
};

std::vector<ExpectedTensor> ExpectedInputs() {
  using litert::ElementType;
  std::vector<ExpectedTensor> tensors = {
      {"embeddings", ElementType::Float32, {1, kBlock, kEmbeddingDim}},
      {"per_layer_embeddings", ElementType::Float32, {1, kBlock, 35, 256}},
      {"mask_global", ElementType::Int8, {1, 1, kBlock, kMaskWidth}},
      {"mask_local", ElementType::Int8, {1, 1, kBlock, kMaskWidth}},
      {"pos_emb_cos", ElementType::Int8, {1, kBlock, 1, 512}},
      {"pos_emb_sin", ElementType::Int8, {1, kBlock, 1, 512}},
      {"pos_emb_local_cos", ElementType::Int8, {1, kBlock, 1, 256}},
      {"pos_emb_local_sin", ElementType::Int8, {1, kBlock, 1, 256}},
  };
  for (int layer = 0; layer < kCachedLayers; ++layer) {
    const int dim = LayerDim(layer);
    tensors.push_back({absl::StrCat("kv_cache_k_", layer), ElementType::Int8,
                       {1, 1, dim, kNpuContext}});
    tensors.push_back({absl::StrCat("kv_cache_v_", layer), ElementType::Int8,
                       {1, 1, kNpuContext, dim}});
  }
  return tensors;
}

std::vector<ExpectedTensor> ExpectedOutputs() {
  std::vector<ExpectedTensor> tensors;
  for (int layer = 0; layer < kNpuPrefillLayers; ++layer) {
    const int dim = LayerDim(layer);
    tensors.push_back({absl::StrCat("kv_slice_k_", layer),
                       litert::ElementType::Int8, {1, 1, dim, kBlock}});
    tensors.push_back({absl::StrCat("kv_slice_v_", layer),
                       litert::ElementType::Int8, {1, 1, kBlock, dim}});
  }
  return tensors;
}

bool HasShape(const litert::SimpleTensor& tensor,
              const ExpectedTensor& expected) {
  auto type = tensor.RankedTensorType();
  if (!type || type->ElementType() != expected.type) return false;
  const auto dims = type->Layout().Dimensions();
  return std::equal(dims.begin(), dims.end(), expected.shape.begin(),
                    expected.shape.end());
}

bool HasScale(const litert::SimpleTensor& tensor, float scale, int zero_point) {
  if (tensor.QTypeId() != litert::QuantizationTypeId::PerTensor) return false;
  const auto q = tensor.PerTensorQuantization();
  return q.zero_point == zero_point && std::fabs(q.scale - scale) < 1e-4f;
}

bool SameQuantization(const litert::SimpleTensor& a,
                      const litert::SimpleTensor& b) {
  if (a.QTypeId() != litert::QuantizationTypeId::PerTensor ||
      b.QTypeId() != litert::QuantizationTypeId::PerTensor) {
    return false;
  }
  const auto qa = a.PerTensorQuantization();
  const auto qb = b.PerTensorQuantization();
  return qa.scale == qb.scale && qa.zero_point == qb.zero_point;
}

// Checks every tensor of the NPU graph, and its KV cache against the one of the
// model that the CPU decodes with. The error message says what differs.
absl::Status CheckTensors(const litert::Model& npu_model,
                          const litert::Model& cpu_model) {
  LITERT_ASSIGN_OR_RETURN(auto npu, npu_model.FindSignature(kSignature));
  LITERT_ASSIGN_OR_RETURN(auto cpu, cpu_model.FindSignature("decode"));
  const std::vector<ExpectedTensor> inputs = ExpectedInputs();
  const std::vector<ExpectedTensor> outputs = ExpectedOutputs();
  if (npu.InputNames().size() != inputs.size() ||
      npu.OutputNames().size() != outputs.size()) {
    return absl::FailedPreconditionError("unexpected number of tensors");
  }
  for (const ExpectedTensor& expected : inputs) {
    auto tensor = npu.InputTensor(expected.name);
    if (!tensor || !HasShape(*tensor, expected)) {
      return absl::FailedPreconditionError(
          absl::StrCat("unexpected input ", expected.name));
    }
    // The masks and position tables are computed for these scales.
    if ((absl::StartsWith(expected.name, "mask_") &&
         !HasScale(*tensor, 100.0f / 255.0f, 127)) ||
        (absl::StartsWith(expected.name, "pos_emb_") &&
         !HasScale(*tensor, 1.0f / 127.5f, 0))) {
      return absl::FailedPreconditionError(
          absl::StrCat("unexpected quantization of ", expected.name));
    }
  }
  for (const ExpectedTensor& expected : outputs) {
    auto tensor = npu.OutputTensor(expected.name);
    if (!tensor || !HasShape(*tensor, expected)) {
      return absl::FailedPreconditionError(
          absl::StrCat("unexpected output ", expected.name));
    }
  }
  for (int layer = 0; layer < kNpuPrefillLayers; ++layer) {
    for (const bool is_key : {true, false}) {
      const std::string suffix =
          absl::StrCat(is_key ? "k_" : "v_", layer);
      const std::string cache_name = absl::StrCat("kv_cache_", suffix);
      auto slice = npu.OutputTensor(absl::StrCat("kv_slice_", suffix));
      auto cpu_cache = cpu.InputTensor(cache_name);
      if (!slice || !cpu_cache) {
        return absl::FailedPreconditionError(
            absl::StrCat("the model has no ", cache_name));
      }
      auto type = cpu_cache->RankedTensorType();
      if (!type || type->ElementType() != litert::ElementType::Int8) {
        return absl::FailedPreconditionError(
            absl::StrCat(cache_name, " of the model is not int8"));
      }
      const auto dims = type->Layout().Dimensions();
      if (dims.size() != 4 || dims[is_key ? 3 : 2] != LayerDim(layer) ||
          !SameQuantization(*slice, *cpu_cache)) {
        return absl::FailedPreconditionError(
            absl::StrCat(cache_name, " differs from the model"));
      }
      if (layer < kCachedLayers) {
        auto npu_cache = npu.InputTensor(cache_name);
        if (!npu_cache || !SameQuantization(*npu_cache, *cpu_cache)) {
          return absl::FailedPreconditionError(
              absl::StrCat(cache_name, " differs from the model"));
        }
      }
    }
  }
  return absl::OkStatus();
}

// Allocates a zeroed buffer for one input or output of the compiled graph. The
// copies here expect packed tensors, so a padded buffer is an error.
absl::StatusOr<TensorBuffer> CreateBuffer(litert::CompiledModel& compiled,
                                          const ExpectedTensor& tensor,
                                          bool is_input) {
  LITERT_ASSIGN_OR_RETURN(
      TensorBuffer buffer,
      is_input ? compiled.CreateInputBuffer(kSignature, tensor.name)
               : compiled.CreateOutputBuffer(kSignature, tensor.name));
  size_t bytes = tensor.type == litert::ElementType::Float32 ? 4 : 1;
  for (int d : tensor.shape) bytes *= d;
  LITERT_ASSIGN_OR_RETURN(const size_t packed, buffer.PackedSize());
  if (packed != bytes) {
    return absl::InternalError(absl::StrCat(tensor.name, " has ", packed,
                                            " bytes, expected ", bytes));
  }
  if (is_input) {
    LITERT_ASSIGN_OR_RETURN(
        auto lock_and_addr,
        TensorBufferScopedLock::Create(buffer,
                                       TensorBuffer::LockMode::kWrite));
    std::memset(lock_and_addr.second, 0, bytes);
  }
  return buffer;
}

// Logs `status` and returns the error to show to the user.
absl::Status Failed(absl::string_view what, absl::string_view detail) {
  ABSL_LOG(ERROR) << "NPU prefill is off: " << what << ": " << detail;
  return absl::UnavailableError(absl::StrCat(what, ": ", Short(detail)));
}

absl::Status Failed(absl::string_view what) {
  ABSL_LOG(ERROR) << "NPU prefill is off: " << what;
  return absl::UnavailableError(what);
}

absl::StatusOr<std::unique_ptr<NpuPrefillRunner>> CreateRunner(
    const NpuPrefillOptions& options, litert::Environment& env,
    const litert::Model& cpu_model) {
  auto model_or = litert::Model::CreateFromFile(env, options.model_path);
  if (!model_or) {
    return Failed("NPU model file is damaged", model_or.Error().Message());
  }
  auto model = std::make_unique<litert::Model>(std::move(*model_or));
  if (absl::Status status = CheckTensors(*model, cpu_model); !status.ok()) {
    return Failed("NPU model file does not match", status.message());
  }

  litert::Options compile_options;
  // Without the CPU here, compiling fails if the NPU cannot take the whole
  // graph.
  compile_options.SetHardwareAccelerators(litert::HwAccelerators::kNpu);
  LITERT_ASSIGN_OR_RETURN(
      auto& mediatek,
      compile_options.GetOptions<::litert::mediatek::MediatekOptions>());
  mediatek.SetNeronSDKVersionType(
      ::litert::mediatek::MediatekOptions::NeronSDKVersion::kVersion9);
  mediatek.SetPerformanceMode(
      ::litert::mediatek::MediatekOptions::PerformanceMode::kSustainedSpeed);
  const absl::Time start = absl::Now();
  auto compiled_or =
      litert::CompiledModel::Create(env, model->Get(), compile_options);
  if (!compiled_or) {
    return Failed("NPU could not load the model",
                  absl::StrCat(compiled_or.Error().Message(), " (status ",
                               static_cast<int>(compiled_or.Error().Status()),
                               ", libraries in ", options.library_dir, ")"));
  }
  litert::CompiledModel compiled = std::move(*compiled_or);
  auto accelerated = compiled.IsNonCpuFullyAccelerated();
  if (!accelerated || !*accelerated) {
    return Failed("NPU cannot run the whole model");
  }

  LiteRtNpuPrefillRunner::Buffers inputs;
  LiteRtNpuPrefillRunner::Buffers outputs;
  LITERT_ASSIGN_OR_RETURN(auto signature, model->FindSignature(kSignature));
  // The map keys are views of names that live as long as the model.
  for (absl::string_view name : signature.InputNames()) {
    for (const ExpectedTensor& tensor : ExpectedInputs()) {
      if (tensor.name != name) continue;
      auto buffer = CreateBuffer(compiled, tensor, /*is_input=*/true);
      if (!buffer.ok()) {
        return Failed("NPU memory setup failed", buffer.status().message());
      }
      inputs.insert_or_assign(name, std::move(*buffer));
    }
  }
  for (absl::string_view name : signature.OutputNames()) {
    for (const ExpectedTensor& tensor : ExpectedOutputs()) {
      if (tensor.name != name) continue;
      auto buffer = CreateBuffer(compiled, tensor, /*is_input=*/false);
      if (!buffer.ok()) {
        return Failed("NPU memory setup failed", buffer.status().message());
      }
      outputs.insert_or_assign(name, std::move(*buffer));
    }
  }
  ABSL_LOG(INFO) << "NPU prefill graph loaded in " << (absl::Now() - start);
  return std::make_unique<LiteRtNpuPrefillRunner>(
      std::move(model), std::move(compiled), std::move(inputs),
      std::move(outputs));
}

#endif  // !defined(LITERT_DISABLE_NPU)

}  // namespace

absl::StatusOr<std::unique_ptr<NpuPrefill>> NpuPrefill::Create(
    const NpuPrefillOptions& options, litert::Environment& env,
    const litert::Model* cpu_model) {
  auto fail = [](absl::string_view reason, absl::string_view detail) {
    ABSL_LOG(ERROR) << "NPU prefill is off: " << reason << " (" << detail
                    << ")";
    return absl::UnavailableError(reason);
  };
  std::error_code error;
  const std::filesystem::path library =
      std::filesystem::path(options.library_dir) /
      "libLiteRtDispatch_MediaTek.so";
  const auto model_size =
      std::filesystem::file_size(options.model_path, error);
  if (error || model_size == 0) {
    return fail("NPU model file not found", options.model_path);
  }
  const auto rope_size = std::filesystem::file_size(options.rope_path, error);
  if (error) {
    return fail("NPU position file not found", options.rope_path);
  }
  constexpr size_t kRopeBytes =
      static_cast<size_t>(npu_prefill::kNpuContext) * kNpuRopeRowBytes;
  if (rope_size != kRopeBytes) {
    return fail("NPU position file has the wrong size",
                absl::StrCat(rope_size, " bytes, expected ", kRopeBytes));
  }
  std::vector<int8_t> rope(kRopeBytes);
  std::ifstream file(options.rope_path, std::ios::binary);
  if (!file.read(reinterpret_cast<char*>(rope.data()), rope.size())) {
    return fail("NPU position file cannot be read", options.rope_path);
  }
  if (cpu_model == nullptr) {
    return fail("this model cannot use the NPU", "no CPU model to compare");
  }
#if defined(LITERT_DISABLE_NPU)
  return fail("this build has no NPU support", "LITERT_DISABLE_NPU");
#else
  if (options.library_dir.empty() ||
      !std::filesystem::exists(library, error)) {
    return fail("NPU driver library is missing from the app",
                library.string());
  }
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<NpuPrefillRunner> runner,
                        CreateRunner(options, env, *cpu_model));
  return std::unique_ptr<NpuPrefill>(
      new NpuPrefill(std::move(runner), std::move(rope)));
#endif  // defined(LITERT_DISABLE_NPU)
}

std::unique_ptr<NpuPrefill> NpuPrefill::CreateForTesting(
    std::unique_ptr<NpuPrefillRunner> runner, std::vector<int8_t> rope) {
  return std::unique_ptr<NpuPrefill>(
      new NpuPrefill(std::move(runner), std::move(rope)));
}

absl::Status NpuPrefill::Refresh(const CpuCache& cpu, int count) {
  if (count < 0) {
    return absl::InvalidArgumentError("Negative number of positions.");
  }
  for (int layer = 0; layer < kCachedLayers; ++layer) {
    const int dim = LayerDim(layer);
    for (const bool is_key : {true, false}) {
      TensorBuffer* from = is_key ? cpu.keys[layer] : cpu.values[layer];
      ABSL_ASSIGN_OR_RETURN(const int context, CpuContext(from, dim));
      ABSL_ASSIGN_OR_RETURN(
          auto in, Lock<int8_t>(from, TensorBuffer::LockMode::kRead,
                                static_cast<size_t>(dim) * context));
      ABSL_ASSIGN_OR_RETURN(
          auto out,
          Lock<int8_t>(runner_->Input(absl::StrCat(
                           "kv_cache_", is_key ? "k_" : "v_", layer)),
                       TensorBuffer::LockMode::kReadWrite,
                       static_cast<size_t>(dim) * kNpuContext));
      npu_prefill::RefreshNpuFromCpu(
          in.data, {dim, context, is_key},
          std::min({count, context, kNpuContext}), out.data);
    }
  }
  return absl::OkStatus();
}

absl::Status NpuPrefill::RunBlock(const TensorBuffer& embeddings,
                                  const TensorBuffer& per_layer_embeddings,
                                  int start, int count, CpuCache& cpu) {
  if (start < 0 || count <= 0 || count > kBlock ||
      start > kNpuContext - count) {
    return absl::InvalidArgumentError(
        absl::StrCat("Cannot read ", count, " tokens at position ", start));
  }
  std::array<int, kNpuPrefillLayers> contexts;
  for (int layer = 0; layer < kNpuPrefillLayers; ++layer) {
    const int dim = LayerDim(layer);
    ABSL_ASSIGN_OR_RETURN(contexts[layer], CpuContext(cpu.keys[layer], dim));
    ABSL_ASSIGN_OR_RETURN(const int values,
                          CpuContext(cpu.values[layer], dim));
    if (values != contexts[layer] || start > contexts[layer] - count) {
      return absl::InvalidArgumentError("The block does not fit the cache.");
    }
  }

  ABSL_RETURN_IF_ERROR(CopyRows(embeddings, runner_->Input("embeddings"),
                                kEmbeddingDim, count));
  ABSL_RETURN_IF_ERROR(CopyRows(per_layer_embeddings,
                                runner_->Input("per_layer_embeddings"),
                                kPerLayerDim, count));
  for (const bool local : {false, true}) {
    ABSL_ASSIGN_OR_RETURN(
        auto mask,
        Lock<int8_t>(runner_->Input(local ? "mask_local" : "mask_global"),
                     TensorBuffer::LockMode::kWrite,
                     static_cast<size_t>(kBlock) * kMaskWidth));
    npu_prefill::FillMask(start, local, mask.data);
  }
  const struct {
    const char* name;
    int offset;
    int width;
  } tables[] = {{"pos_emb_cos", 0, 512},
                {"pos_emb_sin", 512, 512},
                {"pos_emb_local_cos", 1024, 256},
                {"pos_emb_local_sin", 1280, 256}};
  for (const auto& table : tables) {
    ABSL_ASSIGN_OR_RETURN(
        auto out, Lock<int8_t>(runner_->Input(table.name),
                               TensorBuffer::LockMode::kWrite,
                               static_cast<size_t>(kBlock) * table.width));
    for (int row = 0; row < kBlock; ++row) {
      // Padding rows past the table repeat its last position; no real token
      // sees them.
      const int position = std::min(start + row, kNpuContext - 1);
      std::memcpy(out.data.data() + static_cast<size_t>(row) * table.width,
                  rope_.data() +
                      static_cast<size_t>(position) * kNpuRopeRowBytes +
                      table.offset,
                  table.width);
    }
  }

  ABSL_RETURN_IF_ERROR(runner_->Run());

  for (int layer = 0; layer < kNpuPrefillLayers; ++layer) {
    const int dim = LayerDim(layer);
    for (const bool is_key : {true, false}) {
      const std::string suffix = absl::StrCat(is_key ? "k_" : "v_", layer);
      ABSL_ASSIGN_OR_RETURN(
          auto slice,
          Lock<int8_t>(runner_->Output(absl::StrCat("kv_slice_", suffix)),
                       TensorBuffer::LockMode::kRead,
                       static_cast<size_t>(dim) * kBlock));
      ABSL_ASSIGN_OR_RETURN(
          auto cache,
          Lock<int8_t>(is_key ? cpu.keys[layer] : cpu.values[layer],
                       TensorBuffer::LockMode::kReadWrite,
                       static_cast<size_t>(dim) * contexts[layer]));
      npu_prefill::CopySliceToCpu(slice.data, {dim, contexts[layer], is_key},
                                  start, count, cache.data);
      if (layer < kCachedLayers) {
        ABSL_ASSIGN_OR_RETURN(
            auto own,
            Lock<int8_t>(runner_->Input(absl::StrCat("kv_cache_", suffix)),
                         TensorBuffer::LockMode::kReadWrite,
                         static_cast<size_t>(dim) * kNpuContext));
        npu_prefill::CopySliceToNpu(slice.data, dim, is_key, start, count,
                                    own.data);
      }
    }
  }
  return absl::OkStatus();
}

void NpuPrefillSession::BeginPrefill(bool has_media, bool has_lora,
                                     int batch) {
  has_media_ = has_media;
  has_lora_ = has_lora;
  batch_ = batch;
  report_ = PrefillReport();
  // Since the last prompt the CPU cache may have gained decoded tokens, or
  // been rewound, replaced or restored.
  needs_refresh_ = true;
}

bool NpuPrefillSession::MayUseNpu(int position) const {
  return npu_ != nullptr && !has_media_ && !has_lora_ && batch_ == 1 &&
         position < npu_prefill::kNpuContext;
}

bool NpuPrefillSession::TryRunBlock(const TensorBuffer& embeddings,
                                    const TensorBuffer& per_layer_embeddings,
                                    int start, int count, CpuCache& cpu) {
  if (npu_ == nullptr) {
    SetReason(off_reason_);
    return false;
  }
  // Past the NPU's last position the prompt is no longer cut into its blocks,
  // so only the position is worth reporting.
  const std::string reason = npu_prefill::CpuReason(
      {start,
       start >= npu_prefill::kNpuContext
           ? std::min(count, npu_prefill::kBlock)
           : count,
       has_media_, has_lora_, batch_});
  if (!reason.empty()) {
    SetReason(reason);
    return false;
  }
  const absl::Time begin = absl::Now();
  absl::Status status;
  if (needs_refresh_) {
    status = npu_->Refresh(cpu, start);
  }
  if (status.ok()) {
    status = npu_->RunBlock(embeddings, per_layer_embeddings, start, count,
                            cpu);
  }
  if (!status.ok()) {
    ABSL_LOG(ERROR) << "NPU prefill failed, using the CPU until the engine is "
                       "created again: "
                    << status;
    off_reason_ = absl::StrCat("NPU failed: ", Short(status.message()));
    npu_.reset();
    SetReason(off_reason_);
    return false;
  }
  needs_refresh_ = false;
  report_.npu_tokens += count;
  report_.npu_ms += absl::ToDoubleMilliseconds(absl::Now() - begin);
  return true;
}

void NpuPrefillSession::AddCpuBlock(int count, double ms) {
  report_.cpu_tokens += count;
  report_.cpu_ms += ms;
  if (npu_ == nullptr) SetReason(off_reason_);
  // The NPU's cache does not have these positions.
  needs_refresh_ = true;
}

void NpuPrefillSession::SetReason(const std::string& reason) {
  if (report_.cpu_reason.empty()) report_.cpu_reason = reason;
}

}  // namespace litert::lm
