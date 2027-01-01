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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_PREFILL_REPORT_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_PREFILL_REPORT_H_

#include <string>

namespace litert::lm {

// Which processor read the latest prompt, and how long it took.
struct PrefillReport {
  int npu_tokens = 0;
  int cpu_tokens = 0;
  double npu_ms = 0;
  double cpu_ms = 0;
  // Why the CPU read all or part of the prompt, in words that can be shown to
  // a user. Empty when the NPU read all of it.
  std::string cpu_reason;
};

// How many tokens the latest decode produced, and how fast.
struct DecodeReport {
  // Tokens decoded, the stop token included. 0 when nothing was decoded.
  int tokens = 0;
  // The tokens that came after the first decode step, and the time from the end
  // of that step to the end of the last one.
  int timed_tokens = 0;
  double timed_ms = 0;
};

// Told about each step of a decode, on the thread that decodes.
class DecodeStepListener {
 public:
  virtual ~DecodeStepListener() = default;
  // `tokens` is how many the step produced.
  virtual void OnDecodeStep(int tokens) = 0;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_PREFILL_REPORT_H_
