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

#include "runtime/executor/log_hypr.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(__ANDROID__)
#include <android/log.h>
#endif

#include "absl/log/absl_log.h"  // from @com_google_absl

namespace litert::lm {

void LogHypr(const std::string& message) {
#if defined(__ANDROID__)
  __android_log_write(ANDROID_LOG_INFO, "HYPR", message.c_str());
#endif
  ABSL_LOG(INFO) << "HYPR " << message;
}

int64_t ReadRssAnonKb() {
  int64_t kb = 0;
#if defined(__linux__)
  FILE* file = fopen("/proc/self/status", "r");
  if (file == nullptr) return 0;
  char line[128];
  while (fgets(line, sizeof(line), file) != nullptr) {
    if (strncmp(line, "RssAnon:", 8) == 0) {
      kb = strtoll(line + 8, nullptr, 10);
      break;
    }
  }
  fclose(file);
#endif
  return kb;
}

}  // namespace litert::lm
