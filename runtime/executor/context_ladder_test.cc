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

// Tests of the context ladder, on copies of the checksum fake LM whose context
// length of 64 is replaced with a magic number. The fake LM predicts a token
// from the sum and the number of the tokens in its KV cache, so a switch that
// loses or misplaces an entry changes what it predicts.

#include "runtime/executor/context_ladder.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <thread>  // NOLINT
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/debugging/failure_signal_handler.h"  // from @com_google_absl
#include "absl/debugging/symbolize.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/notification.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_buffer_ref.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_environment_options.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/constrained_decoding/fake_constraint.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampler_params_util.h"
#include "runtime/executor/draft_width.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/llm_executor_base.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_compiled_model_executor.h"
#include "runtime/executor/magic_number_configs_helper.h"
#include "runtime/executor/narrow_verify.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/memory_mapped_file.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"  // from @litert

namespace litert::lm {
namespace {

using ::testing::HasSubstr;
using ::testing::status::StatusIs;

// Prints where a crash happened.
const bool kSignalHandlerInstalled = [] {
  absl::InitializeSymbolizer("");
  absl::InstallFailureSignalHandler(absl::FailureSignalHandlerOptions());
  return true;
}();

constexpr char kTestdataDir[] = "litert_lm/runtime/testdata";
constexpr int kVocabSize = 32;
// The context length of the fake LM, and the magic number that replaces it.
constexpr int kFakeLmContextSize = 64;
constexpr int kMagicContextSize = 8209;
// Tokens that the fake drafter drafts per round.
constexpr int kNumDrafts = 3;

int FakeLmNextToken(absl::Span<const int> context) {
  const int sum = std::accumulate(context.begin(), context.end(), 0);
  return (sum + static_cast<int>(context.size()) - 1) % kVocabSize;
}

std::vector<int> Prompt(int size) {
  std::vector<int> tokens(size);
  for (int i = 0; i < size; ++i) tokens[i] = (7 * i + 2) % 29;
  return tokens;
}

// Writes a copy of the fake LM `file_name` whose context length is the magic
// number, and returns its path.
std::string WriteMagicModel(absl::string_view file_name) {
  const std::filesystem::path source =
      std::filesystem::path(::testing::SrcDir()) / kTestdataDir /
      std::string(file_name);
  std::ifstream in(source, std::ios::binary);
  std::vector<char> bytes((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
  EXPECT_FALSE(bytes.empty()) << source;
  const tflite::Model* model = tflite::GetModel(bytes.data());
  for (const tflite::SubGraph* subgraph : *model->subgraphs()) {
    for (const tflite::Tensor* tensor : *subgraph->tensors()) {
      for (const auto* shape : {tensor->shape(), tensor->shape_signature()}) {
        if (shape == nullptr) continue;
        auto* dims = const_cast<flatbuffers::Vector<int32_t>*>(shape);
        for (int i = 0; i < dims->size(); ++i) {
          if (dims->Get(i) == kFakeLmContextSize) {
            dims->Mutate(i, kMagicContextSize);
          }
        }
      }
      // Constants that hold the context length.
      const tflite::Buffer* buffer = model->buffers()->Get(tensor->buffer());
      if (tensor->type() != tflite::TensorType_INT32 ||
          buffer->data() == nullptr || buffer->data()->size() != 4) {
        continue;
      }
      auto* value = reinterpret_cast<int32_t*>(
          const_cast<uint8_t*>(buffer->data()->data()));
      if (*value == kFakeLmContextSize) *value = kMagicContextSize;
    }
  }
  const std::string path =
      (std::filesystem::path(::testing::TempDir()) /
       absl::StrCat("magic_", file_name))
          .string();
  std::ofstream(path, std::ios::binary).write(bytes.data(), bytes.size());
  return path;
}

// Serves the magic copies of the fake LM with embeddings input, its embedder
// and its drafter, and maps them privately as often as asked.
class MagicFakeLmResources : public ModelResources {
 public:
  static absl::StatusOr<std::unique_ptr<MagicFakeLmResources>> Create() {
    auto resources = absl::WrapUnique(new MagicFakeLmResources());
    resources->base_path_ = WriteMagicModel("checksum_fake_lm_mtp.tflite");
    resources->embedder_path_ =
        WriteMagicModel("checksum_fake_lm_embedder.tflite");
    resources->drafter_path_ =
        WriteMagicModel("checksum_fake_lm_mtp_drafter.tflite");
    ABSL_RETURN_IF_ERROR(resources->Load(resources->base_path_,
                                         resources->base_));
    ABSL_RETURN_IF_ERROR(resources->Load(resources->embedder_path_,
                                         resources->embedder_));
    ABSL_RETURN_IF_ERROR(resources->Load(resources->drafter_path_,
                                         resources->drafter_));
    return resources;
  }

  const std::string& base_path() const { return base_path_; }

  using ModelResources::HasTFLiteModel;
  bool HasTFLiteModel(proto::LlmMetadata::TfLiteModelType type) override {
    return type == proto::LlmMetadata::TF_LITE_PREFILL_DECODE ||
           type == proto::LlmMetadata::TF_LITE_EMBEDDER ||
           type == proto::LlmMetadata::TF_LITE_MTP_DRAFTER;
  }

  using ModelResources::GetTFLiteModel;
  absl::StatusOr<const Model*> GetTFLiteModel(
      proto::LlmMetadata::TfLiteModelType type) override {
    if (type == proto::LlmMetadata::TF_LITE_PREFILL_DECODE) return &*base_;
    if (type == proto::LlmMetadata::TF_LITE_EMBEDDER) return &*embedder_;
    if (type == proto::LlmMetadata::TF_LITE_MTP_DRAFTER) return &*drafter_;
    return absl::NotFoundError("The fake LM bundle has no such model.");
  }

  absl::StatusOr<std::unique_ptr<MemoryMappedFile>> MapTFLiteModelPrivately(
      proto::LlmMetadata::TfLiteModelType type) override {
    const std::string& path =
        type == proto::LlmMetadata::TF_LITE_MTP_DRAFTER ? drafter_path_
                                                        : base_path_;
    return MemoryMappedFile::Create(path);
  }

  absl::StatusOr<std::unique_ptr<Tokenizer>> GetTokenizer() override {
    return absl::UnimplementedError("The fake LM has no tokenizer.");
  }
  absl::StatusOr<const proto::LlmMetadata*> GetLlmMetadata() override {
    return absl::UnimplementedError("The fake LM has no LLM metadata.");
  }

 private:
  MagicFakeLmResources() = default;

  // Loads a model from bytes that compiling it can write the context length
  // into, as the bytes of a bundle are loaded.
  absl::Status Load(const std::string& path, std::optional<Model>& model) {
    ABSL_ASSIGN_OR_RETURN(auto file, MemoryMappedFile::Create(path));
    LITERT_ASSIGN_OR_RETURN(
        auto loaded,
        Model::CreateFromBuffer(litert::BufferRef<uint8_t>(
            static_cast<uint8_t*>(file->data()), file->length())));
    model.emplace(std::move(loaded));
    files_.push_back(std::move(file));
    return absl::OkStatus();
  }

  // Declared before the models, which refer to the mapped bytes.
  std::vector<std::unique_ptr<MemoryMappedFile>> files_;

  std::string base_path_;
  std::string embedder_path_;
  std::string drafter_path_;
  std::optional<Model> base_;
  std::optional<Model> embedder_;
  std::optional<Model> drafter_;
};

class ContextLadderTest : public ::testing::Test {
 protected:
  void TearDown() override {
    executor_.reset();
    SetContextLadderForTesting(std::nullopt);
    SetDraftGuesses(0);
    SetNarrowVerifyFailureForTesting(false);
    GetDraftTestHooks() = DraftTestHooks();
  }

  // (Re)creates `executor_` for a context of up to `limit` tokens.
  void CreateExecutor(
      int limit, LadderSettings ladder,
      std::function<absl::Status(int)> before_build = nullptr) {
    executor_.reset();
    context_.clear();
    logits_.clear();
    SetContextLadderForTesting(ladder, std::move(before_build));
    ASSERT_OK_AND_ASSIGN(resources_, MagicFakeLmResources::Create());
    ASSERT_OK_AND_ASSIGN(auto model_assets,
                         ModelAssets::Create(resources_->base_path()));
    ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                            model_assets, Backend::CPU));
    settings.SetCacheDir(":nocache");
    settings.SetMaxNumTokens(limit);
    CpuConfig cpu_config;
    cpu_config.number_of_threads = 1;
    settings.SetBackendConfig(cpu_config);
    // The environment that the engine would create, which the executor uses
    // when the ladder does not apply.
    helper_ = std::make_unique<MagicNumberConfigsHelper>();
    auto options = helper_->GetLiteRtEnvOptions(*resources_, settings);
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto env, Environment::Create(EnvironmentOptions(options)));
    env_ = std::make_unique<Environment>(std::move(env));
    ASSERT_OK_AND_ASSIGN(
        executor_, LlmLiteRtCompiledModelExecutorStatic::Create(settings, *env_,
                                                                *resources_));
    executor_->UpdatePostGraphRunCallback(
        [this](absl::string_view signature, int /*step*/, auto& buffers) {
          for (auto& [name, buffer] : buffers) {
            if (!absl::StrContains(name, "logits")) continue;
            auto lock = TensorBufferScopedLock::Create(
                buffer, TensorBuffer::LockMode::kRead);
            ASSERT_TRUE(lock.HasValue());
            auto size = buffer.PackedSize();
            ASSERT_TRUE(size.HasValue());
            logits_.push_back(
                std::string(static_cast<const char*>(lock->second), *size));
          }
        });

    RuntimeConfig runtime_config;
    runtime_config.sampler_params = GreedySamplerParams();
    ASSERT_OK_AND_ASSIGN(auto context, executor_->CreateNewContext(
                                           std::nullopt, runtime_config));
    ASSERT_OK(executor_->RestoreContext(std::move(context)));
  }

  absl::Status Prefill(absl::Span<const int> tokens) {
    LITERT_ASSIGN_OR_RETURN(
        auto tokens_buffer,
        CopyToTensorBuffer<int>(tokens, {1, static_cast<int>(tokens.size())}));
    ExecutorInputs inputs;
    inputs.SetTextData(ExecutorTextData(std::move(tokens_buffer)));
    absl::Status status = executor_->Prefill(inputs);
    if (status.ok()) {
      context_.insert(context_.end(), tokens.begin(), tokens.end());
    }
    return status;
  }

  // Runs one decode step, and expects the tokens that the fake LM predicts.
  absl::Status Step(SpeculativeDecodingMode mode) {
    ExecutorDecodeParams params;
    params.SetSpeculativeDecodingConfig({.mode = mode});
    auto output = executor_->Decode(params);
    if (!output.ok()) return output.status();
    for (int token : (*output)[0]) {
      EXPECT_EQ(token, FakeLmNextToken(context_))
          << "Context size: " << context_.size();
      context_.push_back(token);
    }
    EXPECT_EQ(*executor_->GetCurrentStep(), context_.size());
    return absl::OkStatus();
  }

  // Decodes until the context holds at least `size` tokens.
  void DecodeUntil(int size, SpeculativeDecodingMode mode =
                                 SpeculativeDecodingMode::kOff) {
    while (static_cast<int>(context_.size()) < size) {
      ASSERT_OK(Step(mode));
      if (::testing::Test::HasFailure()) return;
    }
  }

  // Decodes speculative rounds from a prompt of `prompt_size` tokens until the
  // context holds `size`, with the guesses per round that `guesses` returns for
  // each round. Returns the tokens of each round.
  std::vector<int> DecodeWithGuesses(int prompt_size, int size,
                                     std::function<int(int)> guesses) {
    std::vector<int> round_sizes;
    EXPECT_OK(Prefill(Prompt(prompt_size)));
    for (int round = 0; static_cast<int>(context_.size()) < size; ++round) {
      SetDraftGuesses(guesses(round));
      const int before = context_.size();
      EXPECT_OK(Step(SpeculativeDecodingMode::kOn));
      round_sizes.push_back(context_.size() - before);
      if (::testing::Test::HasFailure()) break;
    }
    return round_sizes;
  }

  // The logits of every verify and decode run, one row after the other.
  std::string LogitsRows() const {
    std::string rows;
    for (const std::string& logits : logits_) absl::StrAppend(&rows, logits);
    return rows;
  }

  // Makes every `every`-th drafted token wrong while `*wrong`, or no token if
  // `every` is 0.
  static void MakeTheDrafterWrong(int every, const bool* wrong = nullptr) {
    GetDraftTestHooks().draft = [every, wrong, count = 0](int token) mutable {
      if ((wrong != nullptr && !*wrong) || every == 0) return token;
      return ++count % every == 0 ? (token + 1) % kVocabSize : token;
    };
  }

  // The drafts of the rounds so far.
  int Drafted() const {
    const std::optional<ExecutorStats> stats = executor_->GetExecutorStats();
    return stats.has_value() ? stats->mtp_num_draft_tokens() : 0;
  }

  absl::Status NewChat() {
    context_.clear();
    return executor_->Reset();
  }

  std::unique_ptr<MagicNumberConfigsHelper> helper_;
  std::unique_ptr<Environment> env_;
  std::unique_ptr<MagicFakeLmResources> resources_;
  std::unique_ptr<LlmLiteRtCompiledModelExecutorStatic> executor_;
  std::vector<int> context_;
  // The logits of every decode and verify run.
  std::vector<std::string> logits_;
};

constexpr LadderSettings kOn = {.enabled = true, .early = true};
constexpr LadderSettings kOnDemand = {.enabled = true, .early = false};
constexpr LadderSettings kLadderOff = {.enabled = false, .early = false};

// The same tokens give the same bytes of logits at every context length, for
// decode and verify.
TEST_F(ContextLadderTest, LogitsAreBitIdenticalAtEveryLength) {
  std::vector<std::vector<std::string>> runs;
  for (int length : {1024, 2048, 4000}) {
    ASSERT_NO_FATAL_FAILURE(CreateExecutor(length, kLadderOff));
    ASSERT_EQ(executor_->context_length(), length);
    ASSERT_OK(Prefill(Prompt(600)));
    ASSERT_NO_FATAL_FAILURE(DecodeUntil(640));
    std::vector<int> draft;
    std::vector<int> context = context_;
    for (int i = 0; i < 8; ++i) {
      draft.push_back(FakeLmNextToken(context));
      context.push_back(draft.back());
    }
    ASSERT_OK(executor_->VerifyDraft(draft, ExecutorDecodeParams()).status());
    ASSERT_FALSE(logits_.empty());
    runs.push_back(logits_);
  }
  EXPECT_EQ(runs[0], runs[1]);
  EXPECT_EQ(runs[0], runs[2]);
}

TEST_F(ContextLadderTest, GrowsInTheMiddleOfAReply) {
  // One length, for the logits to compare with.
  ASSERT_NO_FATAL_FAILURE(CreateExecutor(4000, kLadderOff));
  ASSERT_OK(Prefill(Prompt(700)));
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(1100));
  const std::vector<std::string> expected = logits_;

  for (const LadderSettings& settings : {kOn, kOnDemand}) {
    SCOPED_TRACE(settings.early);
    ASSERT_NO_FATAL_FAILURE(CreateExecutor(4000, settings));
    ASSERT_EQ(executor_->context_length(), 1024);
    ASSERT_OK(Prefill(Prompt(700)));
    ASSERT_NO_FATAL_FAILURE(DecodeUntil(1100));
    EXPECT_EQ(executor_->context_length(), 2048);
    EXPECT_EQ(executor_->last_context_switch().from, 1024);
    EXPECT_EQ(executor_->last_context_switch().prepared, settings.early);
    // The switch comes just before the end of the context.
    EXPECT_GT(executor_->last_context_switch().in_use,
              1024 - kLadderStepHeadroom);
    EXPECT_LE(executor_->last_context_switch().in_use, 1024);
    EXPECT_EQ(logits_, expected);
  }
}

TEST_F(ContextLadderTest, GrowsInTheMiddleOfASpeculativeReply) {
  for (const LadderSettings& settings : {kOn, kOnDemand}) {
    SCOPED_TRACE(settings.early);
    ASSERT_NO_FATAL_FAILURE(CreateExecutor(4000, settings));
    ASSERT_OK(Prefill(Prompt(700)));
    ASSERT_NO_FATAL_FAILURE(
        DecodeUntil(1100, SpeculativeDecodingMode::kOn));
    EXPECT_EQ(executor_->context_length(), 2048);
    const std::optional<ExecutorStats> stats = executor_->GetExecutorStats();
    ASSERT_TRUE(stats.has_value());
    // The drafter kept its activations: it was primed once, and no draft was
    // wrong.
    EXPECT_EQ(stats->plain_steps(), 1);
    EXPECT_EQ(stats->mtp_num_accepted_tokens(), stats->mtp_num_draft_tokens());
  }
}

TEST_F(ContextLadderTest, PromptsAroundABoundary) {
  ASSERT_NO_FATAL_FAILURE(CreateExecutor(4000, kOn));
  const int boundary = 1024 - kLadderPromptRoom;
  for (const auto& [size, length] :
       {std::pair{boundary - 1, 1024}, std::pair{boundary, 1024},
        std::pair{boundary + 1, 2048}, std::pair{1024, 2048},
        std::pair{2048 - kLadderPromptRoom + 1, 4000}}) {
    SCOPED_TRACE(size);
    ASSERT_OK(NewChat());
    ASSERT_OK(Prefill(Prompt(size)));
    EXPECT_EQ(executor_->context_length(), length);
    ASSERT_NO_FATAL_FAILURE(DecodeUntil(size + 4));
  }
}

TEST_F(ContextLadderTest, GrowsBeforeAVerifyOfFourTokens) {
  ASSERT_NO_FATAL_FAILURE(CreateExecutor(4000, kOn));
  ASSERT_OK(Prefill(Prompt(700)));
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(1024 - kLadderStepHeadroom - 2));
  ASSERT_EQ(executor_->context_length(), 1024);
  std::vector<int> context = context_;
  std::vector<int> draft;
  for (int i = 0; i < 4; ++i) {
    draft.push_back(FakeLmNextToken(context));
    context.push_back(draft.back());
  }
  ASSERT_OK_AND_ASSIGN(auto result,
                       executor_->VerifyDraft(draft, ExecutorDecodeParams()));
  EXPECT_EQ(executor_->context_length(), 2048);
  EXPECT_EQ(result.num_accepted, 4);
  context_.insert(context_.end(), result.tokens.begin(), result.tokens.end());
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(context_.size() + 4));
}

TEST_F(ContextLadderTest, ShrinksOnANewChat) {
  ASSERT_NO_FATAL_FAILURE(CreateExecutor(4000, kOn));
  ASSERT_OK(Prefill(Prompt(1500)));
  ASSERT_EQ(executor_->context_length(), 2048);
  ASSERT_OK(NewChat());
  // Not before a prompt is read.
  EXPECT_EQ(executor_->context_length(), 2048);
  ASSERT_OK(Prefill(Prompt(20)));
  EXPECT_EQ(executor_->context_length(), 1024);
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(40));
}

TEST_F(ContextLadderTest, LimitBelowTheFirstStepHasOneLength) {
  ASSERT_NO_FATAL_FAILURE(CreateExecutor(1000, kOn));
  EXPECT_EQ(executor_->context_ladder(), nullptr);
  EXPECT_EQ(executor_->context_length(), 1000);
  ASSERT_OK(Prefill(Prompt(900)));
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(1000));
}

TEST_F(ContextLadderTest, LimitBetweenSteps) {
  ASSERT_NO_FATAL_FAILURE(CreateExecutor(1500, kOn));
  ASSERT_EQ(executor_->context_length(), 1024);
  ASSERT_OK(Prefill(Prompt(700)));
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(1500));
  EXPECT_EQ(executor_->context_length(), 1500);
}

TEST_F(ContextLadderTest, SwitchesAfterAReplyThatEndsNearTheEnd) {
  ASSERT_NO_FATAL_FAILURE(CreateExecutor(4000, kOn));
  ASSERT_OK(Prefill(Prompt(700)));
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(950));
  EXPECT_EQ(executor_->context_length(), 1024);
  executor_->context_ladder()->WaitForBuildForTesting();
  executor_->EndReply();
  EXPECT_EQ(executor_->context_length(), 2048);
  EXPECT_TRUE(executor_->last_context_switch().prepared);
  EXPECT_EQ(executor_->last_context_switch().in_use, 950);
  ASSERT_OK(Prefill(Prompt(20)));
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(1100));
}

// A reply that ends while the build runs, as a cancelled one does. The switch
// is made before the next prompt is read.
TEST_F(ContextLadderTest, ReplyEndsWhileTheBuildRuns) {
  absl::Notification release;
  ASSERT_NO_FATAL_FAILURE(CreateExecutor(4000, kOn, [&](int length) {
    if (length == 2048) release.WaitForNotification();
    return absl::OkStatus();
  }));
  ASSERT_OK(Prefill(Prompt(700)));
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(950));
  executor_->EndReply();
  EXPECT_EQ(executor_->context_length(), 1024);
  release.Notify();
  ASSERT_OK(Prefill(Prompt(20)));
  EXPECT_EQ(executor_->context_length(), 2048);
  EXPECT_TRUE(executor_->last_context_switch().prepared);
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(1100));
}

TEST_F(ContextLadderTest, NewChatWhileTheBuildRunsDropsIt) {
  absl::Notification release;
  ASSERT_NO_FATAL_FAILURE(CreateExecutor(4000, kOn, [&](int length) {
    if (length == 2048) release.WaitForNotification();
    return absl::OkStatus();
  }));
  ASSERT_OK(Prefill(Prompt(700)));
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(950));
  ASSERT_EQ(executor_->context_ladder()->pending_length(), 2048);
  ASSERT_OK(NewChat());
  EXPECT_EQ(executor_->context_ladder()->pending_length(), 0);
  ASSERT_OK(Prefill(Prompt(20)));
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(40));
  release.Notify();
  executor_->context_ladder()->WaitForBuildForTesting();
  executor_->EndReply();
  EXPECT_EQ(executor_->context_length(), 1024);
  // The next time the chat gets long, it is built again.
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(1100));
  EXPECT_EQ(executor_->context_length(), 2048);
}

TEST_F(ContextLadderTest, WaitsForABuildThatIsSlowerThanTheReply) {
  ASSERT_NO_FATAL_FAILURE(CreateExecutor(4000, kOn, [](int length) {
    if (length == 2048) absl::SleepFor(absl::Seconds(3));
    return absl::OkStatus();
  }));
  ASSERT_OK(Prefill(Prompt(700)));
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(1100));
  EXPECT_EQ(executor_->context_length(), 2048);
  EXPECT_TRUE(executor_->last_context_switch().prepared);
  EXPECT_GT(executor_->last_context_switch().wait_ms, 0);
}

TEST_F(ContextLadderTest, DestroyedWhileTheBuildRuns) {
  absl::Notification release;
  ASSERT_NO_FATAL_FAILURE(CreateExecutor(4000, kOn, [&](int length) {
    if (length == 2048) release.WaitForNotification();
    return absl::OkStatus();
  }));
  ASSERT_OK(Prefill(Prompt(700)));
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(950));
  std::thread releaser([&release] {
    absl::SleepFor(absl::Milliseconds(100));
    release.Notify();
  });
  executor_.reset();
  releaser.join();
}

TEST_F(ContextLadderTest, FailedBuildStopsTheReplyAndKeepsTheChat) {
  ASSERT_NO_FATAL_FAILURE(CreateExecutor(4000, kOn, [](int length) {
    return length == 2048 ? absl::ResourceExhaustedError("out of memory")
                          : absl::OkStatus();
  }));
  ASSERT_OK(Prefill(Prompt(700)));
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(1024 - kLadderStepHeadroom + 1));
  EXPECT_THAT(Step(SpeculativeDecodingMode::kOff),
              StatusIs(absl::StatusCode::kResourceExhausted,
                       HasSubstr("context of 2048 tokens")));
  EXPECT_EQ(executor_->context_length(), 1024);
  EXPECT_EQ(*executor_->GetCurrentStep(), context_.size());
  ASSERT_OK(NewChat());
  ASSERT_OK(Prefill(Prompt(20)));
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(40));
}

TEST_F(ContextLadderTest, RestoresAContextSavedAtAnotherLength) {
  ASSERT_NO_FATAL_FAILURE(CreateExecutor(4000, kOn));
  ASSERT_OK(Prefill(Prompt(100)));
  ASSERT_OK_AND_ASSIGN(auto short_context, executor_->CloneContext());
  const std::vector<int> short_tokens = context_;
  ASSERT_OK(NewChat());
  ASSERT_OK(Prefill(Prompt(1500)));
  ASSERT_OK_AND_ASSIGN(auto long_context, executor_->CloneContext());
  const std::vector<int> long_tokens = context_;

  ASSERT_OK(executor_->RestoreContext(std::move(short_context)));
  context_ = short_tokens;
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(110));

  ASSERT_OK(NewChat());
  ASSERT_OK(Prefill(Prompt(20)));
  ASSERT_EQ(executor_->context_length(), 1024);
  ASSERT_OK(executor_->RestoreContext(std::move(long_context)));
  context_ = long_tokens;
  EXPECT_EQ(executor_->context_length(), 2048);
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(1510));
}

// A checkpoint of the same chat, saved before the context grew.
TEST_F(ContextLadderTest, RestoresACheckpointSavedBeforeTheContextGrew) {
  ASSERT_NO_FATAL_FAILURE(CreateExecutor(4000, kOn));
  ASSERT_OK(Prefill(Prompt(700)));
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(800));
  ASSERT_OK_AND_ASSIGN(auto checkpoint, executor_->SaveContext());
  const std::vector<int> saved_tokens = context_;
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(1100));
  ASSERT_EQ(executor_->context_length(), 2048);

  ASSERT_OK(executor_->RestoreContext(std::move(checkpoint)));
  context_ = saved_tokens;
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(1100));
}

}  // namespace
// Rounds of one and of three guesses give the same tokens, and the same bytes
// of logits for each position.
TEST_F(ContextLadderTest, BothWidthsGiveTheSameTokensAndLogits) {
  std::vector<std::vector<int>> contexts;
  std::vector<std::string> rows;
  for (int guesses : {0, 1, 3}) {
    SCOPED_TRACE(guesses);
    ASSERT_NO_FATAL_FAILURE(CreateExecutor(1024, kLadderOff));
    const std::vector<int> rounds = DecodeWithGuesses(
        20, 100, [guesses](int) { return guesses; });
    // The first round follows the decode step that primes the drafter.
    ASSERT_GT(rounds.size(), 2);
    EXPECT_EQ(rounds[1], guesses == 1 ? 2 : 4);
    contexts.push_back({context_.begin(), context_.begin() + 100});
    rows.push_back(LogitsRows());
  }
  EXPECT_EQ(contexts[1], contexts[0]);
  EXPECT_EQ(contexts[2], contexts[0]);
  const size_t common =
      std::min({rows[0].size(), rows[1].size(), rows[2].size()});
  ASSERT_GT(common, 60 * kVocabSize * sizeof(float));
  EXPECT_TRUE(rows[1].substr(0, common) == rows[0].substr(0, common));
  EXPECT_TRUE(rows[2].substr(0, common) == rows[0].substr(0, common));
}

TEST_F(ContextLadderTest, ChangesTheWidthInTheMiddleOfAReplyThatGrows) {
  for (const LadderSettings& settings : {kOn, kOnDemand}) {
    SCOPED_TRACE(settings.early);
    ASSERT_NO_FATAL_FAILURE(CreateExecutor(4000, settings));
    const std::vector<int> rounds = DecodeWithGuesses(
        700, 1100, [](int round) { return round / 3 % 2 == 0 ? 3 : 1; });
    EXPECT_EQ(executor_->context_length(), 2048);
    EXPECT_THAT(rounds, ::testing::Contains(2));
    EXPECT_THAT(rounds, ::testing::Contains(4));
    const std::optional<ExecutorStats> stats = executor_->GetExecutorStats();
    ASSERT_TRUE(stats.has_value());
    // No draft was wrong, also not after a change of the width.
    EXPECT_EQ(stats->mtp_num_accepted_tokens(), stats->mtp_num_draft_tokens());
  }
}

TEST_F(ContextLadderTest, StaysWideWhenTheNarrowModelCannotBeBuilt) {
  SetNarrowVerifyFailureForTesting(true);
  ASSERT_NO_FATAL_FAILURE(CreateExecutor(4000, kOn));
  const std::vector<int> rounds =
      DecodeWithGuesses(700, 1100, [](int) { return 1; });
  ASSERT_GT(rounds.size(), 2);
  EXPECT_EQ(rounds[1], 4);
  EXPECT_EQ(executor_->context_length(), 2048);
}

TEST_F(ContextLadderTest, ConstrainedRepliesAreTheSameAtBothWidths) {
  // Not what the fake LM would write, so that the constraint decides.
  std::vector<int> forced(40);
  for (int i = 0; i < 40; ++i) forced[i] = (3 * i + 1) % kVocabSize;
  std::vector<std::vector<int>> replies;
  for (int guesses : {1, 3}) {
    SCOPED_TRACE(guesses);
    ASSERT_NO_FATAL_FAILURE(CreateExecutor(1024, kLadderOff));
    SetDraftGuesses(guesses);
    FakeConstraint constraint(forced, kVocabSize);
    ASSERT_OK_AND_ASSIGN(auto decoder,
                         ConstrainedDecoder::CreateForHost(&constraint));
    ASSERT_OK(Prefill(Prompt(20)));
    std::vector<int> reply;
    while (reply.size() < 30) {
      ExecutorDecodeParams params;
      params.SetSpeculativeDecodingConfig(
          {.mode = SpeculativeDecodingMode::kOn});
      params.SetConstrainedDecoder(decoder.get());
      ASSERT_OK_AND_ASSIGN(auto output, executor_->Decode(params));
      reply.insert(reply.end(), output[0].begin(), output[0].end());
    }
    reply.resize(30);
    replies.push_back(reply);
  }
  EXPECT_EQ(replies[0], replies[1]);
  EXPECT_EQ(replies[0],
            std::vector<int>(forced.begin(), forced.begin() + 30));
}

// A drafter that is wrong now and then gives the same replies at both widths,
// across a change of the context length.
TEST_F(ContextLadderTest, WrongDraftsAreRejectedAtBothWidths) {
  std::vector<std::vector<int>> replies;
  for (int guesses : {0, 1, 3}) {
    for (int every : {2, 5}) {
      SCOPED_TRACE(::testing::Message() << guesses << " " << every);
      ASSERT_NO_FATAL_FAILURE(CreateExecutor(4000, kOn));
      MakeTheDrafterWrong(every);
      // Step() expects the tokens of the fake LM.
      DecodeWithGuesses(900, 1100, [guesses](int) { return guesses; });
      EXPECT_EQ(executor_->context_length(), 2048);
      const std::optional<ExecutorStats> stats = executor_->GetExecutorStats();
      ASSERT_TRUE(stats.has_value());
      EXPECT_LT(stats->mtp_num_accepted_tokens(),
                stats->mtp_num_draft_tokens());
      replies.push_back({context_.begin(), context_.begin() + 1100});
    }
  }
  for (const std::vector<int>& reply : replies) EXPECT_EQ(reply, replies[0]);
}

// Left to itself, the width goes narrow while the drafter is wrong and wide
// again when it is right.
TEST_F(ContextLadderTest, ChangesTheWidthByItself) {
  ASSERT_NO_FATAL_FAILURE(CreateExecutor(1024, kLadderOff));
  GetDraftTestHooks().narrow_ms = 80;
  GetDraftTestHooks().wide_ms = 100;
  bool wrong = false;
  MakeTheDrafterWrong(1, &wrong);
  ASSERT_OK(Prefill(Prompt(20)));
  // Returns the share of the rounds that drafted one token.
  auto narrow_share = [this](int rounds) {
    int narrow = 0;
    for (int i = 0; i < rounds; ++i) {
      const int before = Drafted();
      EXPECT_OK(Step(SpeculativeDecodingMode::kOn));
      narrow += Drafted() - before == 1;
    }
    return static_cast<double>(narrow) / rounds;
  };
  EXPECT_LT(narrow_share(30), 0.3);
  wrong = true;
  // The wide rounds accepted all three, so the first draft has to be rarely
  // right before one guess is the faster choice.
  narrow_share(90);
  EXPECT_GT(narrow_share(30), 0.8);
  wrong = false;
  narrow_share(30);
  EXPECT_LT(narrow_share(30), 0.3);
}

TEST_F(ContextLadderTest, RewindsAtWidthTwo) {
  ASSERT_NO_FATAL_FAILURE(CreateExecutor(1024, kLadderOff));
  SetDraftGuesses(1);
  MakeTheDrafterWrong(3);
  ASSERT_OK(Prefill(Prompt(20)));
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(60, SpeculativeDecodingMode::kOn));
  ASSERT_OK_AND_ASSIGN(auto checkpoint, executor_->SaveContext());
  const std::vector<int> saved_tokens = context_;
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(90, SpeculativeDecodingMode::kOn));
  // By moving the step, into the decoded tokens and into the prompt.
  for (int step : {75, 10}) {
    SCOPED_TRACE(step);
    ASSERT_OK(executor_->SetCurrentStep(step));
    context_.resize(step);
    ASSERT_OK(Prefill({2, 6}));
    ASSERT_NO_FATAL_FAILURE(
        DecodeUntil(step + 20, SpeculativeDecodingMode::kOn));
  }
  // To a checkpoint.
  ASSERT_OK(executor_->RestoreContext(std::move(checkpoint)));
  context_ = saved_tokens;
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(90, SpeculativeDecodingMode::kOn));
}

// A cancelled reply stops between two rounds, and the chat or the next one goes
// on from there.
TEST_F(ContextLadderTest, GoesOnAfterACancelledReplyAtWidthTwo) {
  ASSERT_NO_FATAL_FAILURE(CreateExecutor(1024, kLadderOff));
  SetDraftGuesses(1);
  MakeTheDrafterWrong(3);
  ASSERT_OK(Prefill(Prompt(20)));
  executor_->BeginReply();
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(31, SpeculativeDecodingMode::kOn));
  executor_->EndReply();
  // The next message of the same chat.
  ASSERT_OK(Prefill({2, 6, 4}));
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(60, SpeculativeDecodingMode::kOn));
  ASSERT_OK(NewChat());
  ASSERT_OK(Prefill(Prompt(25)));
  ASSERT_NO_FATAL_FAILURE(DecodeUntil(50, SpeculativeDecodingMode::kOn));
}

// Sampled rounds of width 2 sample, with the session's random state.
TEST_F(ContextLadderTest, SampledRepliesAtWidthTwo) {
  auto reply = [this](int seed) {
    std::vector<int> tokens;
    CreateExecutor(1024, kLadderOff);
    if (::testing::Test::HasFatalFailure()) return tokens;
    SetDraftGuesses(1);
    EXPECT_OK(Prefill(Prompt(20)));
    EXPECT_OK(executor_->GetRuntimeConfig().status());
    RuntimeConfig config = *executor_->GetRuntimeConfig();
    proto::SamplerParameters sampler_params;
    sampler_params.set_type(proto::SamplerParameters::TOP_P);
    sampler_params.set_k(4);
    sampler_params.set_p(1.0f);
    // High, so that the four tokens are close to equally likely.
    sampler_params.set_temperature(1000.0f);
    config.sampler_params = sampler_params;
    EXPECT_OK(executor_->UpdateRuntimeConfig(config));
    RandomState random_state = RandomState::FromSeed(seed);
    while (tokens.size() < 30) {
      ExecutorDecodeParams params;
      params.SetSpeculativeDecodingConfig(
          {.mode = SpeculativeDecodingMode::kOn});
      params.SetRandomState(&random_state);
      const int drafted = Drafted();
      auto output = executor_->Decode(params);
      EXPECT_OK(output.status());
      if (!output.ok()) break;
      // A round of width 2 drafts one token.
      EXPECT_LE(Drafted() - drafted, 1);
      tokens.insert(tokens.end(), (*output)[0].begin(), (*output)[0].end());
    }
    return tokens;
  };
  const std::vector<int> first = reply(7);
  EXPECT_EQ(reply(7), first);
  EXPECT_NE(reply(8), first);
}

}  // namespace litert::lm
