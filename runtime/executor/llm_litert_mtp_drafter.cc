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

#include "runtime/executor/llm_litert_mtp_drafter.h"

#include <functional>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/options/litert_gpu_options.h"  // from @litert
#include "runtime/components/constrained_decoding/constrained_decoder.h"
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/random_state.h"
#include "runtime/components/sampling_uniforms.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert/state.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_executor_settings_utils.h"
#include "runtime/executor/llm_litert_verifier.h"
#include "runtime/executor/log_hypr.h"
#include "runtime/executor/mtp_draft_proposer.h"
#include "runtime/executor/nvidia_mtp_drafter_support.h"
#include "runtime/executor/sequential_mtp_draft_proposer.h"
#include "runtime/executor/state_interface.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/status_macros.h"

namespace litert::lm {

namespace {

constexpr bool kEnableMtpDrafterLogs = false;

#define MTP_DRAFTER_LOG() \
  ABSL_LOG_IF(INFO, kEnableMtpDrafterLogs) << "MTP Drafter - "

constexpr absl::string_view kVerifySignatureRunner = "verify";

// Creates the proposer for the drafter model of `params`. This is the one
// place that lists the kinds of drafter model.
absl::StatusOr<std::unique_ptr<MtpDraftProposer>> CreateDraftProposer(
    const MtpDraftProposerParams& params) {
  return SequentialMtpDraftProposer::Create(params);
}

}  // namespace

absl::Status UpdateCompilationOptions(
    const LlmExecutorSettings& executor_settings,
    litert::Options& compilation_options) {
  switch (executor_settings.GetBackend()) {
    case Backend::GPU: {
      LITERT_ASSIGN_OR_RETURN(auto& gpu_compilation_options,
                              compilation_options.GetGpuOptions());
      gpu_compilation_options.AddExternalTensorPattern("kv_cache_");
      gpu_compilation_options.AddBufferStorageTensorPattern("kv_cache_");
      gpu_compilation_options.AddExternalTensorPattern("param_tensor");
      gpu_compilation_options.AddBufferStorageTensorPattern("param_tensor");
      break;
    }
    case Backend::CPU:
    case Backend::NPU: {
      break;
    }
    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "Unsupported backend: ", executor_settings.GetBackend()));
  }

  return absl::OkStatus();
}
void MtpAcceptanceCounts::Add(int drafted, int accepted) {
  ++rounds;
  if (static_cast<int>(accepted_rounds.size()) <= drafted) {
    accepted_rounds.resize(drafted + 1);
    reached.resize(drafted);
    passed.resize(drafted);
  }
  ++accepted_rounds[accepted];
  for (int i = 0; i < drafted && i <= accepted; ++i) {
    ++reached[i];
    if (i < accepted) ++passed[i];
  }
}

std::string MtpAcceptanceCounts::ToString() const {
  std::vector<int> counts(accepted_rounds.size());
  for (int k = 0; k < counts.size(); ++k) counts[k] = k;
  std::string line = absl::StrCat(
      "MTP acceptance: rounds ", rounds, ", accepted ",
      absl::StrJoin(counts, "/"), " drafts: ",
      absl::StrJoin(accepted_rounds, " "));
  for (int i = 0; i < reached.size(); ++i) {
    absl::StrAppendFormat(
        &line, "%s draft %d: %d of %d (%.1f%%)", i == 0 ? ";" : ",", i + 1,
        passed[i], reached[i],
        reached[i] > 0 ? 100.0 * passed[i] / reached[i] : 0.0);
  }
  return line;
}

std::optional<std::string> LlmLiteRtMtpDrafter::TakeReplyAcceptance() {
  if (reply_acceptance_.rounds == 0) return std::nullopt;
  std::string line = reply_acceptance_.ToString();
  reply_acceptance_ = MtpAcceptanceCounts();
  return line;
}

LlmLiteRtMtpDrafter::~LlmLiteRtMtpDrafter() {
  ABSL_VLOG(1) << "Num drafted tokens: " << num_drafted_tokens_;
  ABSL_VLOG(1) << "Num verified tokens: " << num_verified_tokens_;
  if (num_drafted_tokens_ > 0) {
    ABSL_LOG(INFO) << "MTP Drafter - Success rate: "
                   << static_cast<double>(num_verified_tokens_) /
                          num_drafted_tokens_;
  }
  if (total_acceptance_.rounds > 0) {
    ABSL_LOG(INFO) << "MTP Drafter - " << total_acceptance_.ToString();
  }
}

absl::StatusOr<litert::Options> CreateMtpDrafterCompilationOptions(
    ModelResources& resources, const LlmExecutorSettings& executor_settings) {
  ActivationDataType activation_data_type =
      executor_settings.GetActivationDataType().value_or(
          ActivationDataType::FLOAT16);
  auto cache_suffix = std::string(ExecutorSettingsBase::GetCacheModelName(
      ExecutorSettingsBase::CacheModel::kMtpDrafter));
  // The selected signatures name signatures of the base model. The drafter
  // model has its own, and compiles all of them.
  LlmExecutorSettings drafter_settings = executor_settings;
  drafter_settings.SetSelectedSignatures({});
  ABSL_ASSIGN_OR_RETURN(
      auto compilation_options,
      CreateCompilationOptions(drafter_settings, activation_data_type,
                               /*signatures=*/std::nullopt,
                               /*cache_suffix=*/cache_suffix, &resources));
  ABSL_RETURN_IF_ERROR(
      UpdateCompilationOptions(executor_settings, compilation_options));
  ABSL_RETURN_IF_ERROR(SetExternalWeightOptions(
      resources, proto::LlmMetadata::TF_LITE_MTP_DRAFTER, compilation_options));
  return compilation_options;
}

absl::Status LlmLiteRtMtpDrafter::AdoptRoundState(
    LlmLiteRtMtpDrafter& previous) {
  num_drafted_tokens_ = previous.num_drafted_tokens_;
  num_verified_tokens_ = previous.num_verified_tokens_;
  last_round_stats_ = previous.last_round_stats_;
  total_acceptance_ = std::move(previous.total_acceptance_);
  reply_acceptance_ = std::move(previous.reply_acceptance_);
  width_policy_ = previous.width_policy_;
  width_policy_.NewModels();
  width_stats_ = std::move(previous.width_stats_);
  previous.width_stats_ = DraftWidthStats();
  // So that `previous` does not report the counters as its own.
  previous.num_drafted_tokens_ = 0;
  previous.num_verified_tokens_ = 0;
  previous.total_acceptance_ = MtpAcceptanceCounts();
  previous.reply_acceptance_ = MtpAcceptanceCounts();
  const int row = previous.last_verified_token_id_idx_;
  if (row < 0) {
    last_verified_token_id_idx_ = row;
    return absl::OkStatus();
  }
  LlmLiteRtVerifier& last = previous.last_verifier_ != nullptr
                                ? *previous.last_verifier_
                                : *previous.verifier_;
  ABSL_ASSIGN_OR_RETURN(TensorBuffer * from,
                        last.GetOutputBuffer("activations"));
  ABSL_ASSIGN_OR_RETURN(TensorBuffer * to,
                        verifier_->GetOutputBuffer("activations"));
  LITERT_ASSIGN_OR_RETURN(const size_t size, from->PackedSize());
  LITERT_ASSIGN_OR_RETURN(const size_t to_size, to->PackedSize());
  // The row of the pending token becomes the first one of the wide verifier,
  // whichever width it came from.
  const size_t row_size = size / last.width();
  RET_CHECK_EQ(to_size / verifier_->width(), row_size);
  last_verified_token_id_idx_ = 0;
  last_verifier_ = verifier_.get();
  LITERT_ASSIGN_OR_RETURN(
      auto from_lock,
      TensorBufferScopedLock::Create(*from, TensorBuffer::LockMode::kRead));
  LITERT_ASSIGN_OR_RETURN(
      auto to_lock,
      TensorBufferScopedLock::Create(*to, TensorBuffer::LockMode::kWrite));
  std::memcpy(to_lock.second,
              static_cast<const char*>(from_lock.second) + row * row_size,
              row_size);
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<LlmLiteRtMtpDrafter>>
LlmLiteRtMtpDrafter::Create(
    Environment& env, ModelResources& resources,
    const LlmExecutorSettings& executor_settings, CompiledModel& base_model,
    EmbeddingLookupManager& embedding_manager,
    std::optional<std::reference_wrapper<EmbeddingLookupManager>> ple_manager,
    const proto::ExecutorMetadata* executor_metadata,
    LlmLiteRtVerifier::PassRunner verify_pass_runner) {
  ABSL_ASSIGN_OR_RETURN(
      auto compilation_options,
      CreateMtpDrafterCompilationOptions(resources, executor_settings));
  ABSL_ASSIGN_OR_RETURN(
      auto model,
      resources.GetTFLiteModel(proto::LlmMetadata::TF_LITE_MTP_DRAFTER));
  ABSL_RETURN_IF_ERROR(AddNvidiaSharedValueCacheOptions(
      executor_settings.GetBackend(), *model, base_model, compilation_options));
  LITERT_ASSIGN_OR_RETURN(
      auto compiled_model,
      CompiledModel::Create(env, model->Get(), compilation_options));
  ABSL_ASSIGN_OR_RETURN(
      auto base_model_desc,
      resources.GetTFLiteModel(proto::LlmMetadata::TF_LITE_PREFILL_DECODE));

  return Create(env, std::move(compiled_model), executor_settings, base_model,
                *base_model_desc, embedding_manager, ple_manager,
                executor_metadata, std::move(verify_pass_runner));
}

absl::StatusOr<std::unique_ptr<LlmLiteRtMtpDrafter>>
LlmLiteRtMtpDrafter::Create(
    Environment& env, CompiledModel mtp_drafter_model,
    const LlmExecutorSettings& executor_settings, CompiledModel& base_model,
    const Model& base_model_desc, EmbeddingLookupManager& embedding_manager,
    std::optional<std::reference_wrapper<EmbeddingLookupManager>> ple_manager,
    const proto::ExecutorMetadata* executor_metadata,
    LlmLiteRtVerifier::PassRunner verify_pass_runner) {
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<LlmLiteRtVerifier> verifier,
      LlmLiteRtVerifier::Create(
          env, base_model, kVerifySignatureRunner, executor_settings,
          &embedding_manager,
          ple_manager.has_value() ? &ple_manager->get() : nullptr,
          executor_metadata, std::move(verify_pass_runner)));
  // The verify pass covers the pending token and the drafted tokens.
  if (verifier->width() < 2) {
    return absl::InvalidArgumentError(absl::StrCat(
        "MTP drafting needs a verify signature of width 2 or more, got ",
        verifier->width(), "."));
  }
  {
    ABSL_ASSIGN_OR_RETURN(TensorBuffer * verifier_activations,
                          verifier->GetOutputBuffer("activations"));
    LITERT_ASSIGN_OR_RETURN(auto verifier_activations_type,
                            verifier_activations->TensorType());
    if (verifier_activations_type.ElementType() != ElementType::Float32) {
      return absl::InvalidArgumentError(
          "Unsupported verifier activations type: must be float32");
    }
  }

  // The proposer keeps a reference to the drafter model, so the model moves to
  // its final address first.
  auto drafter_model =
      std::make_unique<CompiledModel>(std::move(mtp_drafter_model));
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<MtpDraftProposer> proposer,
                        CreateDraftProposer(MtpDraftProposerParams{
                            .env = env,
                            .drafter_model = *drafter_model,
                            .executor_settings = executor_settings,
                            .embedding_manager = embedding_manager,
                            .executor_metadata = executor_metadata,
                            .verify_width = verifier->width(),
                            .vocab_size = verifier->vocab_size(),
                        }));
  return absl::WrapUnique(
      new LlmLiteRtMtpDrafter(std::move(drafter_model), std::move(proposer),
                              base_model, std::move(verifier)));
}

absl::Status LlmLiteRtMtpDrafter::UpdateVerifierSamplerConfig(
    const proto::SamplerParameters& sampler_params) {
  verifier_sampler_params_ = sampler_params;
  if (narrow_.verifier != nullptr) {
    ABSL_RETURN_IF_ERROR(narrow_.verifier->UpdateSamplerConfig(sampler_params));
  }
  return verifier_->UpdateSamplerConfig(sampler_params);
}

void LlmLiteRtMtpDrafter::EnsureNarrowVerify() {
  if (narrow_.verifier != nullptr || narrow_builder_ == nullptr ||
      narrow_failed_ || GetDraftGuesses() == 3 ||
      verifier_->width() <= kNarrowVerifyWidth) {
    return;
  }
  absl::StatusOr<NarrowVerify> built = narrow_builder_();
  absl::Status status = built.status();
  if (status.ok() && built->verifier->width() != kNarrowVerifyWidth) {
    status = absl::InternalError("the rewritten verify is not of width 2");
  }
  if (status.ok() && verifier_sampler_params_.has_value()) {
    status = built->verifier->UpdateSamplerConfig(*verifier_sampler_params_);
  }
  if (!status.ok()) {
    narrow_failed_ = true;
    LogHypr(absl::StrCat("width-2 verify not available, staying at width ",
                         verifier_->width(), ": ", status.message()));
    return;
  }
  narrow_ = *std::move(built);
}

DraftWidthStats LlmLiteRtMtpDrafter::TakeReplyWidthStats() {
  DraftWidthStats stats = std::move(width_stats_);
  width_stats_ = DraftWidthStats();
  width_stats_.last_narrow = stats.last_narrow;
  stats.policy = absl::StrFormat(
      "averages %.0f/%.0f ms, first draft %.2f, %.2f after a hit",
      width_policy_.narrow_ms(), width_policy_.wide_ms(),
      width_policy_.first_draft_acceptance(),
      width_policy_.drafts_after_a_hit());
  return stats;
}

absl::Status LlmLiteRtMtpDrafter::SetLenience(float lenience) {
  if (!(lenience >= 0.0f && lenience <= 1.0f)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Speculative lenience must be in [0, 1], got ", lenience));
  }
  lenience_ = lenience;
  return absl::OkStatus();
}

absl::StatusOr<std::vector<std::vector<int>>> LlmLiteRtMtpDrafter::Draft(
    int position, int token_id, std::optional<TensorBuffer> activations,
    StateInterface& state, RandomState* absl_nullable random_state,
    ConstrainedDecoder* constrained_decoder) {
  // Fails before anything changes if the round would draw without the
  // session's random state.
  std::optional<LlmLiteRtVerifier::Lenience> lenience;
  if (lenience_ > 0.0f) {
    if (random_state == nullptr) {
      return absl::FailedPreconditionError(
          "Lenient MTP rounds need the session's random state.");
    }
    lenience.emplace(
        LlmLiteRtVerifier::Lenience{lenience_, random_state->drafter_lenience});
  }
  if (random_state == nullptr &&
      SamplingDrawsUniforms(verifier_->sampler_params())) {
    return absl::FailedPreconditionError(
        "Sampled MTP rounds need the session's random state.");
  }
  auto* litert_state = dynamic_cast<LitertState*>(&state);
  RET_CHECK(litert_state != nullptr);

  // The activation of the row that sampled `token_id`: the caller's, of a
  // decode step, or else that of the last verify pass.
  TensorBuffer* pending_activations;
  int pending_activations_row = 0;
  if (activations.has_value()) {
    pending_activations = &*activations;
  } else {
    if (last_verified_token_id_idx_ < 0) {
      return absl::FailedPreconditionError(
          "The first MTP round needs the activations of a decode step.");
    }
    LlmLiteRtVerifier& last =
        last_verifier_ != nullptr ? *last_verifier_ : *verifier_;
    ABSL_ASSIGN_OR_RETURN(pending_activations,
                          last.GetOutputBuffer("activations"));
    pending_activations_row = last_verified_token_id_idx_;
  }

  // The width of this round.
  const int guesses = GetDraftGuesses();
  const bool want_narrow =
      guesses == 1 || (guesses == 0 && width_policy_.narrow());
  if (want_narrow) EnsureNarrowVerify();
  const bool narrow = want_narrow && narrow_.verifier != nullptr;
  LlmLiteRtVerifier& verifier = narrow ? *narrow_.verifier : *verifier_;
  CompiledModel& verify_model =
      narrow ? *narrow_.model->model : base_model_;

  // The constraint states along the drafted tokens, which give the masks of
  // the drafting steps and of the verify pass. Like a decode step, the round
  // starts by feeding `token_id` to the decoder's state.
  std::optional<DraftConstraintStates> constraint_states;
  if (constrained_decoder != nullptr) {
    const Constraint& constraint = *constrained_decoder->GetConstraint();
    ABSL_ASSIGN_OR_RETURN(const Constraint::State* decoder_state,
                          constrained_decoder->GetState(0));
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<Constraint::State> start,
        AdvanceConstraintState(constraint, *decoder_state, token_id));
    constraint_states.emplace(constraint, std::move(start));
  }
  DraftConstraintStates* constraint_states_ptr =
      constraint_states.has_value() ? &*constraint_states : nullptr;

  // The drafter reads the KV cache as the last run of the base model left it.
  const absl::Time draft_start = absl::Now();
  ABSL_ASSIGN_OR_RETURN(std::vector<int> drafted_tokens,
                        proposer_->Propose(MtpDraftRequest{
                            .position = position,
                            .pending_token = token_id,
                            .activations = *pending_activations,
                            .activations_row = pending_activations_row,
                            .state = *litert_state,
                            .constraint_states = constraint_states_ptr,
                            .run_options_factory = run_options_factory_,
                            .on_drafted = draft_observer_,
                            .max_drafts = verifier.width() - 1,
                        }));
  const absl::Duration drafting_time = absl::Now() - draft_start;
  if (GetDraftTestHooks().draft) {
    for (int& token : drafted_tokens) {
      token = GetDraftTestHooks().draft(token);
    }
  }
  const int num_drafted_tokens = static_cast<int>(drafted_tokens.size());
  // The verify pass has room for the pending token and `width - 1` drafts. It
  // would accept a further draft without decoding the bonus token.
  RET_CHECK_LT(num_drafted_tokens, verifier.width());

  LITERT_ASSIGN_OR_RETURN(
      auto state_buffers,
      litert_state->GetStateBuffers(verify_model, verifier.signature_key()));
  const absl::Time verify_start = absl::Now();
  ABSL_ASSIGN_OR_RETURN(
      VerifyPassResult pass,
      verifier.Verify(
          position, token_id, drafted_tokens, state_buffers,
          constraint_states_ptr,
          random_state != nullptr ? &random_state->sampling : nullptr,
          lenience));
  litert_state->CommitRun();
  const absl::Duration verify_time = absl::Now() - verify_start;

  // The pass takes all the drafted tokens, so it always decodes a bonus token.
  RET_CHECK(pass.outcome.next_token.has_value());
  const int num_correct_tokens = pass.outcome.num_accepted;
  const int bonus_token = *pass.outcome.next_token;
  last_verified_token_id_idx_ = num_correct_tokens;
  last_verifier_ = &verifier;
  const double round_ms =
      absl::ToDoubleMilliseconds(drafting_time + verify_time);
  const double told_ms = narrow ? GetDraftTestHooks().narrow_ms
                                : GetDraftTestHooks().wide_ms;
  width_policy_.Observe(narrow, num_drafted_tokens, num_correct_tokens,
                        told_ms > 0 ? told_ms : round_ms);
  width_stats_.Add(verifier.width(), num_correct_tokens, round_ms);

  // The decoder follows the accepted draft tokens. The bonus token is the new
  // pending token, which the next step feeds to it.
  if (constrained_decoder != nullptr) {
    ABSL_RETURN_IF_ERROR(
        constrained_decoder->SetState(0, std::move(pass.constraint_state)));
  }

  MTP_DRAFTER_LOG() << "drafted_tokens: "
                    << absl::StrJoin(drafted_tokens, ", ");
  MTP_DRAFTER_LOG() << "bonus_token: " << bonus_token;
  MTP_DRAFTER_LOG() << "num_correct_tokens: " << num_correct_tokens;

  // The first token comes from the decode output and is always correct.
  std::vector<int> output_tokens = std::move(drafted_tokens);
  output_tokens.resize(num_correct_tokens);
  output_tokens.push_back(bonus_token);
  num_drafted_tokens_ += num_drafted_tokens;
  num_verified_tokens_ += num_correct_tokens;
  total_acceptance_.Add(num_drafted_tokens, num_correct_tokens);
  reply_acceptance_.Add(num_drafted_tokens, num_correct_tokens);
  last_round_stats_ = MtpRoundStats{
      .drafted_tokens = num_drafted_tokens,
      .accepted_tokens = num_correct_tokens,
      .emitted_tokens = num_correct_tokens + 1,
      .lenient_accepted_tokens = pass.outcome.num_lenient_accepted,
      .drafting_time = drafting_time,
      .verify_time = verify_time,
  };

  MTP_DRAFTER_LOG() << "drafter output: " << absl::StrJoin(output_tokens, ", ");
  MTP_DRAFTER_LOG() << "--------------------------------------------------";

  return std::vector<std::vector<int>>{std::move(output_tokens)};
}

}  // namespace litert::lm
