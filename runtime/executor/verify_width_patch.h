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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_VERIFY_WIDTH_PATCH_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_VERIFY_WIDTH_PATCH_H_

#include <cstddef>
#include <cstdint>
#include <string>

// This file depends on the standard library only, so that it can be built and
// run on a model file by itself.

namespace litert::lm {

// Rewrites, in place, the "verify" signature of the TFLite model in `data` from
// its width W to `new_width`, which has to divide W. Only shapes and shape
// constants change, and none grows, so the buffer keeps its size. The weights
// are not touched. The other signatures are left as they are only as far as
// they share nothing with "verify": compile the result with "verify" alone.
//
// Which dimensions are the width is followed from the inputs of the signature
// through its ops, so a dimension that equals W for another reason is kept.
//
// Returns an empty string on success, and otherwise what could not be done,
// with the buffer left as it was.
std::string PatchVerifyWidth(uint8_t* data, size_t size, int new_width);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_VERIFY_WIDTH_PATCH_H_
