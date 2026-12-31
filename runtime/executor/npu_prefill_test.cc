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
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "runtime/executor/llm_executor_settings.h"

namespace litert::lm {
namespace {

using ::litert::TensorBuffer;
using ::litert::TensorBufferScopedLock;
using ::testing::HasSubstr;

// Positions of the CPU cache, more than the NPU's 2048.
constexpr int kCpuContext = 2304;

int LayerDim(int layer) {
  return layer == 4 || layer == 9 || layer == 14 ? 512 : 256;
}

// What the fake model computes for one channel of a cache entry. The CPU and
// the fake NPU agree, as the real ones do. `salt` tells apart different
// conversations that reuse a position.
int8_t Entry(int salt, int layer, bool is_key, int position, int channel) {
  return static_cast<int8_t>(salt + layer * 7 + (is_key ? 3 : 0) +
                             position * 13 + channel * 5);
}

litert::Environment& Env() {
  static litert::Environment* env = [] {
    auto created = litert::Environment::Create({});
    return new litert::Environment(std::move(*created));
  }();
  return *env;
}

TensorBuffer MakeBuffer(litert::ElementType type, std::vector<int> shape) {
  size_t bytes = type == litert::ElementType::Float32 ? 4 : 1;
  for (int d : shape) bytes *= d;
  litert::RankedTensorType tensor_type(
      type, litert::Layout(litert::Dimensions(shape.begin(), shape.end())));
  auto buffer = TensorBuffer::CreateManaged(
      Env(), litert::TensorBufferType::kHostMemory, tensor_type, bytes);
  EXPECT_TRUE(buffer.HasValue());
  {
    auto lock = TensorBufferScopedLock::Create(*buffer,
                                               TensorBuffer::LockMode::kWrite);
    std::fill_n(static_cast<char*>(lock->second), bytes, 0);
  }
  return std::move(*buffer);
}

template <typename T>
std::vector<T> Read(TensorBuffer& buffer) {
  auto lock =
      TensorBufferScopedLock::Create(buffer, TensorBuffer::LockMode::kRead);
  const T* data = static_cast<const T*>(lock->second);
  auto bytes = buffer.PackedSize();
  return std::vector<T>(data, data + *bytes / sizeof(T));
}

template <typename T>
void Write(TensorBuffer& buffer, size_t index, T value) {
  auto lock = TensorBufferScopedLock::Create(buffer,
                                             TensorBuffer::LockMode::kReadWrite);
  static_cast<T*>(lock->second)[index] = value;
}

// The index of a cache entry in a CPU tensor, or in an NPU tensor, which
// stores positions on the other axis.
size_t CpuIndex(int dim, bool is_key, int position, int channel) {
  return is_key ? static_cast<size_t>(position) * dim + channel
                : static_cast<size_t>(channel) * kCpuContext + position;
}
size_t NpuIndex(int dim, bool is_key, int position, int channel) {
  return is_key ? static_cast<size_t>(channel) * 2048 + position
                : static_cast<size_t>(position) * dim + channel;
}

struct CpuState {
  CpuState() {
    for (int layer = 0; layer < kNpuPrefillLayers; ++layer) {
      const int dim = LayerDim(layer);
      keys.push_back(MakeBuffer(litert::ElementType::Int8,
                                {1, 1, kCpuContext, dim}));
      values.push_back(MakeBuffer(litert::ElementType::Int8,
                                  {1, 1, dim, kCpuContext}));
    }
    for (int layer = 0; layer < kNpuPrefillLayers; ++layer) {
      cache.keys[layer] = &keys[layer];
      cache.values[layer] = &values[layer];
    }
  }

  // Writes the entries of positions [begin, end), as a CPU prefill or decode
  // of that conversation does.
  void Fill(int begin, int end, int salt = 0) {
    for (int layer = 0; layer < kNpuPrefillLayers; ++layer) {
      const int dim = LayerDim(layer);
      for (const bool is_key : {true, false}) {
        TensorBuffer& buffer = is_key ? keys[layer] : values[layer];
        auto lock = TensorBufferScopedLock::Create(
            buffer, TensorBuffer::LockMode::kReadWrite);
        int8_t* data = static_cast<int8_t*>(lock->second);
        for (int p = begin; p < end; ++p) {
          for (int c = 0; c < dim; ++c) {
            data[CpuIndex(dim, is_key, p, c)] = Entry(salt, layer, is_key, p, c);
          }
        }
      }
    }
  }

  // Returns the first position in [begin, end) with an entry that is not the
  // one of `salt`, or -1.
  int FirstWrong(int begin, int end, int salt = 0) {
    int wrong = end;
    for (int layer = 0; layer < kNpuPrefillLayers; ++layer) {
      const int dim = LayerDim(layer);
      for (const bool is_key : {true, false}) {
        const auto data =
            Read<int8_t>(is_key ? keys[layer] : values[layer]);
        for (int p = begin; p < wrong; ++p) {
          for (int c = 0; c < dim; ++c) {
            if (data[CpuIndex(dim, is_key, p, c)] !=
                Entry(salt, layer, is_key, p, c)) {
              wrong = p;
              break;
            }
          }
        }
      }
    }
    return wrong == end ? -1 : wrong;
  }

  std::vector<TensorBuffer> keys;
  std::vector<TensorBuffer> values;
  CpuCache cache;
};

// A position table whose rows hold their own position, so that the fake graph
// can tell where its block starts.
std::vector<int8_t> Rope() {
  std::vector<int8_t> rope(2048 * kNpuRopeRowBytes);
  for (int p = 0; p < 2048; ++p) {
    int8_t* row = rope.data() + p * kNpuRopeRowBytes;
    // Each table's columns get their own value.
    for (int i = 0; i < kNpuRopeRowBytes; ++i) {
      row[i] = static_cast<int8_t>((p + i / 256) % 100);
    }
    row[0] = static_cast<int8_t>(p % 128);
    row[1] = static_cast<int8_t>(p / 128);
  }
  return rope;
}

// Stands in for the NPU graph.
class FakeRunner : public NpuPrefillRunner {
 public:
  // What the graph was given in one run.
  struct Call {
    int start;
    // The first position before `start` at which the NPU's cache differs from
    // the conversation `salt`, or -1.
    int stale;
    std::vector<float> embeddings;
    std::vector<int8_t> mask_global;
    std::vector<int8_t> cos_row0;
    std::vector<int8_t> local_sin_row0;
  };

  FakeRunner() {
    Add("embeddings", litert::ElementType::Float32, {1, 128, 1536});
    Add("per_layer_embeddings", litert::ElementType::Float32,
        {1, 128, 35, 256});
    Add("mask_global", litert::ElementType::Int8, {1, 1, 128, 2176});
    Add("mask_local", litert::ElementType::Int8, {1, 1, 128, 2176});
    Add("pos_emb_cos", litert::ElementType::Int8, {1, 128, 1, 512});
    Add("pos_emb_sin", litert::ElementType::Int8, {1, 128, 1, 512});
    Add("pos_emb_local_cos", litert::ElementType::Int8, {1, 128, 1, 256});
    Add("pos_emb_local_sin", litert::ElementType::Int8, {1, 128, 1, 256});
    for (int layer = 0; layer < kNpuPrefillLayers; ++layer) {
      const int dim = LayerDim(layer);
      if (layer < kNpuPrefillLayers - 1) {
        Add(absl::StrCat("kv_cache_k_", layer), litert::ElementType::Int8,
            {1, 1, dim, 2048});
        Add(absl::StrCat("kv_cache_v_", layer), litert::ElementType::Int8,
            {1, 1, 2048, dim});
      }
      Add(absl::StrCat("kv_slice_k_", layer), litert::ElementType::Int8,
          {1, 1, dim, 128});
      Add(absl::StrCat("kv_slice_v_", layer), litert::ElementType::Int8,
          {1, 1, 128, dim});
    }
  }

  TensorBuffer* Input(absl::string_view name) override { return Find(name); }
  TensorBuffer* Output(absl::string_view name) override { return Find(name); }

  absl::Status Run() override {
    ++runs;
    if (runs == fail_at_run) {
      return absl::InternalError("the fake NPU is broken");
    }
    Call call;
    call.cos_row0 = Read<int8_t>(*Find("pos_emb_cos"));
    call.start = call.cos_row0[0] + 128 * call.cos_row0[1];
    call.cos_row0.resize(512);
    call.local_sin_row0 = Read<int8_t>(*Find("pos_emb_local_sin"));
    call.local_sin_row0.resize(256);
    call.embeddings = Read<float>(*Find("embeddings"));
    call.mask_global = Read<int8_t>(*Find("mask_global"));
    call.stale = FirstStale(call.start);
    calls.push_back(std::move(call));

    const int start = calls.back().start;
    for (int layer = 0; layer < kNpuPrefillLayers; ++layer) {
      const int dim = LayerDim(layer);
      for (const bool is_key : {true, false}) {
        TensorBuffer& slice = *Find(
            absl::StrCat("kv_slice_", is_key ? "k_" : "v_", layer));
        auto lock = TensorBufferScopedLock::Create(
            slice, TensorBuffer::LockMode::kWrite);
        int8_t* data = static_cast<int8_t*>(lock->second);
        for (int i = 0; i < 128; ++i) {
          for (int c = 0; c < dim; ++c) {
            data[is_key ? c * 128 + i : i * dim + c] =
                Entry(salt, layer, is_key, start + i, c);
          }
        }
      }
    }
    return absl::OkStatus();
  }

  // The conversation that the graph is reading.
  int salt = 0;
  // Which run fails, counting from 1.
  int fail_at_run = -1;
  int runs = 0;
  std::vector<Call> calls;

 private:
  void Add(const std::string& name, litert::ElementType type,
           std::vector<int> shape) {
    buffers_.emplace(name, MakeBuffer(type, std::move(shape)));
  }

  TensorBuffer* Find(absl::string_view name) {
    auto it = buffers_.find(std::string(name));
    return it == buffers_.end() ? nullptr : &it->second;
  }

  int FirstStale(int start) {
    int stale = start;
    for (int layer = 0; layer < kNpuPrefillLayers - 1; ++layer) {
      const int dim = LayerDim(layer);
      for (const bool is_key : {true, false}) {
        const auto data = Read<int8_t>(*Find(
            absl::StrCat("kv_cache_", is_key ? "k_" : "v_", layer)));
        for (int p = 0; p < stale; ++p) {
          for (int c = 0; c < dim; ++c) {
            if (data[NpuIndex(dim, is_key, p, c)] !=
                Entry(salt, layer, is_key, p, c)) {
              stale = p;
              break;
            }
          }
        }
      }
    }
    return stale == start ? -1 : stale;
  }

  std::map<std::string, TensorBuffer> buffers_;
};

class NpuPrefillSessionTest : public ::testing::Test {
 protected:
  NpuPrefillSessionTest()
      : embeddings_(
            MakeBuffer(litert::ElementType::Float32, {1, 128, 1536})),
        per_layer_(
            MakeBuffer(litert::ElementType::Float32, {1, 128, 35, 256})) {
    auto runner = std::make_unique<FakeRunner>();
    runner_ = runner.get();
    session_ = std::make_unique<NpuPrefillSession>(
        NpuPrefill::CreateForTesting(std::move(runner), Rope()), "");
  }

  // Reads `count` tokens at `start` the way the executor does: in blocks of up
  // to 128, on the NPU where it takes them and else on the CPU.
  void Prefill(int start, int count, bool has_media = false, int salt = 0) {
    session_->BeginPrefill(has_media, /*has_lora=*/false, /*batch=*/1);
    runner_salt(salt);
    for (int done = 0; done < count;) {
      const int block = std::min(128, count - done);
      if (!session_->TryRunBlock(embeddings_, per_layer_, start + done, block,
                                 cpu_.cache)) {
        cpu_.Fill(start + done, start + done + block, salt);
        session_->AddCpuBlock(block, 1.0);
      }
      done += block;
    }
  }

  void runner_salt(int salt) {
    if (runner_ != nullptr) runner_->salt = salt;
  }

  CpuState cpu_;
  TensorBuffer embeddings_;
  TensorBuffer per_layer_;
  FakeRunner* runner_;
  std::unique_ptr<NpuPrefillSession> session_;
};

TEST_F(NpuPrefillSessionTest, PromptsOfAnyLengthFillTheCpuCache) {
  int salt = 0;
  for (const int count : {1, 127, 128, 129, 700}) {
    SCOPED_TRACE(count);
    ++salt;
    Prefill(0, count, /*has_media=*/false, salt);
    EXPECT_EQ(cpu_.FirstWrong(0, count, salt), -1);
    EXPECT_EQ(session_->report().npu_tokens, count);
    EXPECT_EQ(session_->report().cpu_tokens, 0);
    EXPECT_EQ(session_->report().cpu_reason, "");
  }
}

TEST_F(NpuPrefillSessionTest, WritesNothingPastTheBlock) {
  cpu_.Fill(0, 400, /*salt=*/9);
  Prefill(0, 129);
  EXPECT_EQ(cpu_.FirstWrong(129, 400, /*salt=*/9), -1);
}

TEST_F(NpuPrefillSessionTest, BuildsTheGraphInputsOfABlock) {
  Write<float>(embeddings_, 0, 1.5f);
  Write<float>(embeddings_, 1536 * 3 - 1, 2.5f);
  Write<float>(embeddings_, 1536 * 3, 99.0f);
  Prefill(0, 3);
  ASSERT_EQ(runner_->calls.size(), 1);
  const FakeRunner::Call& call = runner_->calls[0];
  EXPECT_EQ(call.embeddings[0], 1.5f);
  EXPECT_EQ(call.embeddings[1536 * 3 - 1], 2.5f);
  // The rows past the block are zero.
  EXPECT_EQ(call.embeddings[1536 * 3], 0.0f);
  // Position 0 attends to itself and not to position 1.
  EXPECT_EQ(call.mask_global[2048], 127);
  EXPECT_EQ(call.mask_global[2049], -128);
  const std::vector<int8_t> rope = Rope();
  EXPECT_EQ(call.cos_row0,
            std::vector<int8_t>(rope.begin(), rope.begin() + 512));
  EXPECT_EQ(call.local_sin_row0,
            std::vector<int8_t>(rope.begin() + 1280, rope.begin() + 1536));
}

TEST_F(NpuPrefillSessionTest, SecondPromptSeesTheDecodedEntries) {
  Prefill(0, 300);
  EXPECT_EQ(runner_->calls.back().stale, -1);
  // The reply is decoded on the CPU.
  cpu_.Fill(300, 340);
  Prefill(340, 200);
  ASSERT_EQ(runner_->calls.size(), 5);
  EXPECT_EQ(runner_->calls[3].start, 340);
  EXPECT_EQ(runner_->calls[3].stale, -1);
  EXPECT_EQ(runner_->calls[4].stale, -1);
  EXPECT_EQ(cpu_.FirstWrong(0, 540), -1);
}

TEST_F(NpuPrefillSessionTest, AfterAStoppedReplySeesWhatTheCpuKept) {
  Prefill(0, 200);
  // A reply stopped half way: 25 entries are written and the last token is
  // still pending, so the next prompt starts with it at position 224.
  cpu_.Fill(200, 225);
  Prefill(224, 100);
  EXPECT_EQ(runner_->calls.back().start, 224);
  EXPECT_EQ(runner_->calls.back().stale, -1);
  EXPECT_EQ(cpu_.FirstWrong(0, 324), -1);
}

TEST_F(NpuPrefillSessionTest, ARestoredContextReplacesTheNpuCache) {
  Prefill(0, 300, /*has_media=*/false, /*salt=*/1);
  // Another conversation is restored into the CPU cache.
  cpu_.Fill(0, 200, /*salt=*/2);
  Prefill(200, 50, /*has_media=*/false, /*salt=*/2);
  EXPECT_EQ(runner_->calls.back().start, 200);
  EXPECT_EQ(runner_->calls.back().stale, -1);
  EXPECT_EQ(cpu_.FirstWrong(0, 250, /*salt=*/2), -1);
}

TEST_F(NpuPrefillSessionTest, CrossingTheNpuContextMovesToTheCpu) {
  cpu_.Fill(0, 1900);
  Prefill(1900, 300);
  // 1900 + 128 = 2028 fits, the next block does not.
  EXPECT_EQ(session_->report().npu_tokens, 128);
  EXPECT_EQ(session_->report().cpu_tokens, 172);
  EXPECT_EQ(session_->report().cpu_reason, "past the NPU's 2048 positions");
  EXPECT_EQ(cpu_.FirstWrong(0, 2200), -1);
  EXPECT_FALSE(session_->MayUseNpu(2048));
}

TEST_F(NpuPrefillSessionTest, ARunFailureFallsBackAndStaysOff) {
  runner_->fail_at_run = 2;
  Prefill(0, 400);
  EXPECT_EQ(session_->report().npu_tokens, 128);
  EXPECT_EQ(session_->report().cpu_tokens, 272);
  EXPECT_EQ(session_->report().cpu_reason,
            "NPU failed: the fake NPU is broken");
  EXPECT_EQ(cpu_.FirstWrong(0, 400), -1);
  EXPECT_FALSE(session_->MayUseNpu(400));
  runner_ = nullptr;  // Freed with the rest of the NPU.

  Prefill(400, 50);
  EXPECT_EQ(session_->report().npu_tokens, 0);
  EXPECT_EQ(session_->report().cpu_tokens, 50);
  EXPECT_THAT(session_->report().cpu_reason, HasSubstr("NPU failed"));
}

TEST_F(NpuPrefillSessionTest, MediaUsesTheCpuThenTextUsesTheNpu) {
  Prefill(0, 100, /*has_media=*/true);
  EXPECT_EQ(runner_->runs, 0);
  EXPECT_EQ(session_->report().cpu_tokens, 100);
  EXPECT_EQ(session_->report().cpu_reason,
            "the prompt has an image or audio");

  Prefill(100, 100);
  EXPECT_EQ(runner_->runs, 1);
  EXPECT_EQ(runner_->calls.back().stale, -1);
  EXPECT_EQ(session_->report().npu_tokens, 100);
  EXPECT_EQ(session_->report().cpu_reason, "");
}

TEST_F(NpuPrefillSessionTest, AnNpuThatDidNotStartGivesItsReason) {
  session_ = std::make_unique<NpuPrefillSession>(nullptr,
                                                 "NPU model file not found");
  runner_ = nullptr;
  Prefill(0, 10);
  EXPECT_FALSE(session_->MayUseNpu(0));
  EXPECT_EQ(session_->report().cpu_tokens, 10);
  EXPECT_EQ(session_->report().cpu_reason, "NPU model file not found");
}

class NpuPrefillCreateTest : public ::testing::Test {
 protected:
  std::string File(const std::string& name, size_t size) {
    const std::string path = absl::StrCat(::testing::TempDir(), "/", name);
    std::ofstream(path, std::ios::binary) << std::string(size, 'x');
    return path;
  }

  std::string Reason(const NpuPrefillOptions& options) {
    auto npu = NpuPrefill::Create(options, Env(), /*cpu_model=*/nullptr);
    return npu.ok() ? "" : std::string(npu.status().message());
  }
};

TEST_F(NpuPrefillCreateTest, BadFilesGiveAShortReason) {
  const std::string model = File("model.tflite", 100);
  const std::string rope = File("rope.bin", 2048 * 1536);
  EXPECT_EQ(Reason({"/no/such/file", rope, ""}), "NPU model file not found");
  EXPECT_EQ(Reason({model, "/no/such/file", ""}),
            "NPU position file not found");
  EXPECT_EQ(Reason({model, File("short.bin", 100), ""}),
            "NPU position file has the wrong size");
  EXPECT_EQ(Reason({model, rope, ""}), "this model cannot use the NPU");
}

}  // namespace
}  // namespace litert::lm
