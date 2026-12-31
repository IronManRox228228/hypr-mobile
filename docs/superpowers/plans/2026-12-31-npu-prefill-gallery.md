# NPU Prefill in Edge Gallery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An installable Edge Gallery build that reads Gemma 4 E2B prompts on the MediaTek NPU and writes replies on the CPU, falling back to the CPU visibly whenever the NPU cannot be used.

**Architecture:** `NpuPrefill` (new C++ class) replaces one graph run inside LiteRT-LM's CPU executor. It is configured through engine settings, the JNI layer and `EngineConfig`. Gallery compiles LiteRT-LM's Kotlin sources as a local module and links native libraries built on GitHub.

**Tech Stack:** C++20, Bazel 7.6.1 on GitHub Actions, Kotlin, Gradle 9.3.1, AGP 9.1.1, LiteRT at the version pinned in `WORKSPACE`.

**Spec:** `docs/superpowers/specs/2026-12-31-npu-prefill-design.md` (its section "Changes for the app" wins over the rest)

## Global Constraints

- No phone: never run `adb`, and leave `npu-spike/PHONE_PAUSED` in place.
- PC limits: at most 4 threads (`--max-workers=4`, Gradle JVM heap at most 4 GB), no PC GPU, at least 12 GB free on C: at all times. No Docker, no WSL, no system-wide installs, no admin rights.
- LiteRT-LM work goes on branch `npu-prefill`, pushed only to remote `hypr` (public). Gallery stays local and is not pushed anywhere.
- Never commit or upload model files, graphs made from them, `rope_2048.bin`, or KV dumps.
- Commits: no `Co-Authored-By` line and no mention of AI tools. Keep the repository's configured no-reply address. No local paths containing the user's name, and no phone serial number, in committed files.
- With the new option unset, behaviour is unchanged.
- The CPU cache is always the correct one. Any doubt leads to CPU prefill with a reason, never to a guess.
- Block size 128. NPU context 2048. Cache tensors: int8, 15 layers, keys and values. D is 512 for layers 4, 9 and 14, else 256.

## Review Focus

- A message sent after pressing Stop part-way through a reply: the next prompt must read the correct history (Task 2).
- A chat that grows past 2,048 tokens in the middle of a prompt: earlier blocks on the NPU, the rest on the CPU, one coherent cache (Task 2, Task 3).
- A photo or audio message, then a text message: the first uses the CPU, the second may use the NPU again (Task 3).
- NPU file missing, truncated, or built for other software: the app opens the model and says why it uses the CPU (Task 3, Task 6).
- Leaving the model and returning, or switching accelerator: no crash and no second copy left in memory (Task 6).

## Proven reference code

`npu-spike/runner/handover3.cc` and `transpose.h` run this exact flow on the phone. Paths are relative to the parent folder of this repository.

- NPU graph signature `prefill_128`. Inputs: `embeddings` f32 [1,128,1536]; `per_layer_embeddings` f32 [1,128,35,256]; `mask_global`, `mask_local` i8 [1,1,128,2176]; `pos_emb_cos`, `pos_emb_sin` i8 [1,128,1,512]; `pos_emb_local_cos`, `pos_emb_local_sin` i8 [1,128,1,256]; `kv_cache_{k,v}_{0..13}`. Outputs: `kv_slice_{k,v}_{0..14}`.
- NPU cache: k [1,1,D,2048], v [1,1,2048,D]. Slices: k [1,1,D,128], v [1,1,128,D].
- CPU cache: k [1,1,ctx,D], v [1,1,D,ctx]. `ctx` is the engine's context length and may exceed 2048.
- Mask: 127 = visible, -128 = hidden. Columns 0..2047 are cache positions, columns 2048..2175 are this block. Row i (position start+i) sees cache columns below `start` and block columns 0..i. `mask_local` also hides every position at or below start+i-512.
- Vendor library loaded on the phone: `libneuronusdk_adapter.9.mtk.so`.

---

### Task 1: Android arm64 build on GitHub

**Files:**
- Create: `.github/workflows/hypr-android.yml`

**Interfaces:**
- Produces: artifact `hypr-android-arm64` with `liblitertlm_jni.so`, `libLiteRtDispatch_MediaTek.so` and `SHA256SUMS`; and a job `unit-tests` running the Bazel test targets named in the workflow input `tests`.

- [ ] **Step 1:** Confirm with `gh workflow list --all` and `gh api` that no upstream workflow can run in the fork; disable any that can. Do this before the first push.
- [ ] **Step 2:** Write the workflow: `workflow_dispatch` plus push to `npu-prefill`, `ubuntu-24.04`, NDK r28b, Bazelisk, `permissions: contents: read`, actions pinned by commit as upstream does. Build `--config=android_arm64 -c opt //kotlin/java/com/google/ai/edge/litertlm/jni:litertlm_jni @litert//litert/vendors/mediatek/dispatch:dispatch_api_so`. Free unused preinstalled software first, and cache Bazel's output within GitHub's 10 GB limit.
- [ ] **Step 3:** Push and run it on unmodified sources. Expected: green, and the artifact holds both libraries as `ELF 64-bit ... ARM aarch64`.
- [ ] **Step 4:** Record in the report: duration, `llvm-readelf -d` NEEDED entries of both libraries, and whether the dispatch library needs a separate `libLiteRt.so` at run time. If it does, add that library to the artifact.
- [ ] **Step 5:** Commit `Add arm64 Android build workflow`.

Stop and report if standard runners run out of disk, memory or the 6-hour limit after three different attempts.

### Task 2: Cache, mask and position logic

**Files:**
- Create: `runtime/executor/npu_prefill_util.h`, `runtime/executor/npu_prefill_util.cc`
- Test: `runtime/executor/npu_prefill_util_test.cc`; modify `runtime/executor/BUILD`

**Interfaces:**
- Produces, in namespace `litert::lm::npu_prefill`:
  - `constexpr int kBlock = 128; constexpr int kNpuContext = 2048; constexpr int kLocalWindow = 512;`
  - `void FillMask(int start, bool local, absl::Span<int8_t> mask);` with `mask` of 128*2176
  - `struct CpuLayout { int dim; int context; bool is_key; };`
  - `void CopySliceToCpu(absl::Span<const int8_t> slice, const CpuLayout& l, int start, int count, absl::Span<int8_t> cpu);`
  - `void CopySliceToNpu(absl::Span<const int8_t> slice, int dim, bool is_key, int start, int count, absl::Span<int8_t> npu);`
  - `void RefreshNpuFromCpu(absl::Span<const int8_t> cpu, const CpuLayout& l, int count, absl::Span<int8_t> npu);`
  - `std::string CpuReason(const RequestShape& r);` with `struct RequestShape { int start; int count; bool has_media; bool has_lora; int batch; };`, empty when the NPU may be used

- [ ] **Step 1:** Write failing tests:
  - `FillMask` against a brute-force rule for start 0, 1, 130, 511, 512, 513, 700, 1920, both kinds.
  - `CopySliceToCpu` and `CopySliceToNpu` for D 256 and 512, keys and values, count 1, 127, 128, and start 0, 1, 1921: entries in `[start, start+count)` match, and every other byte is unchanged.
  - Round trip: slice to CPU, `RefreshNpuFromCpu`, equals slice to NPU, with CPU context 2048 and 4000.
  - Stale data: fill the NPU copy with a wrong pattern, refresh `count` positions, and require exact equality with the CPU for `[0, count)`.
  - `CpuReason`: empty for start 1920 count 128; non-empty for start 1921 count 128, media, LoRA, and batch 2.
- [ ] **Step 2:** Run them in the `unit-tests` job. Expected: FAIL to build.
- [ ] **Step 3:** Implement. Adapt the NEON transpose from `npu-spike/runner/transpose.h`, with a plain fallback for x86 so the tests run on GitHub.
- [ ] **Step 4:** Run again. Expected: PASS. Commit `Add cache and mask helpers for NPU prefill`.

### Task 3: `NpuPrefill` and the executor hook

**Files:**
- Create: `runtime/executor/npu_prefill.h`, `runtime/executor/npu_prefill.cc`, `runtime/executor/npu_prefill_test.cc`
- Modify: `runtime/executor/llm_litert_compiled_model_executor.{h,cc}`, `runtime/executor/llm_executor_settings.{h,cc}`, `runtime/executor/BUILD`

**Interfaces:**
- Consumes: everything from Task 2.
- Produces:
  - `struct NpuPrefillOptions { std::string model_path; std::string rope_path; std::string library_dir; };` and `LlmExecutorSettings::SetNpuPrefillOptions(NpuPrefillOptions)`, `const std::optional<NpuPrefillOptions>& GetNpuPrefillOptions() const`
  - `class NpuPrefill` with `static absl::StatusOr<std::unique_ptr<NpuPrefill>> Create(const NpuPrefillOptions&, ...)`, `absl::Status Refresh(const CpuCache&, int count)`, `absl::Status RunBlock(const TensorBuffer& embeddings, const TensorBuffer& per_layer_embeddings, int start, int count, CpuCache&)`
  - a `NpuPrefillRunner` interface around the graph run, so tests can supply a fake
  - `struct PrefillReport { int npu_tokens; int cpu_tokens; double npu_ms; double cpu_ms; std::string cpu_reason; };` and `virtual std::optional<PrefillReport> LlmExecutorBase::GetLastPrefillReport() const`

Decisions:
- The hook is `BindTensorsAndRunPrefill`, which `PrefillInternal` calls with embeddings and token bookkeeping finished. Pass it the start position and token count, which `PrefillInternal` knows. When the block goes to the NPU, skip the CPU run. When the NPU run fails, fall through to the CPU run with the same input buffers and keep the NPU off until the engine is recreated.
- With the option set, prefill work groups use only the 128-token signature while a block can go to the NPU, and CPU prefill runs synchronously.
- `Refresh` runs once at the start of each `Prefill()` call. Later blocks in the call update both caches.
- Write only into the state's current input buffers and do not call `CommitRun()` for an NPU block. This is correct for in-place and two-buffer states.
- `Create` checks names, types, shapes and quantization of every tensor against the CPU model, that the rope file is exactly 2048*(512+512+256+256) bytes, and that the whole graph is accelerated. Any failure disables the NPU with a reason and does not fail engine creation.
- Load the graph with the dispatch library directory set. No compiler plugin.

- [ ] **Step 1:** Write failing tests with a fake runner whose slices encode position and layer: prompts of 1, 127, 128, 129 and 700 tokens fill the CPU cache correctly; a second prompt after simulated decode writes sees the decoded entries; a prompt crossing 2,048 uses the NPU before and the CPU after; a run failure falls back, sets `cpu_reason`, and stays off; media then text uses the CPU then the NPU; option unset never calls the runner.
- [ ] **Step 2:** Implement, then run the new tests and `llm_litert_compiled_model_executor_test`. Expected: PASS.
- [ ] **Step 3:** Commit `Run prefill on the NPU from the CPU executor`.

### Task 4: Cold start

**Files:**
- Modify: files from Task 3 and `runtime/components/embedding_lookup/` as needed
- Test: beside the code changed

**Interfaces:**
- Produces: `std::vector<std::pair<uint64_t, uint64_t>> EmbeddingPageRanges(absl::Span<const EmbeddingTable> tables, absl::Span<const int> token_ids);` with `struct EmbeddingTable { uint64_t offset; uint32_t row_bytes; };`, returning sorted, merged, 4096-aligned (offset, length) ranges

- [ ] **Step 1:** Write failing tests: merged neighbours, a row crossing a page edge, duplicate tokens, empty input.
- [ ] **Step 2:** Implement, and request the ranges (`madvise(MADV_WILLNEED)` on a mapping, or `posix_fadvise` on the file) at the start of each `Prefill()` when the NPU option is set. Find the tables by scanning the embedder models for constant inputs of `EMBEDDING_LOOKUP`, including offset-based buffers. If none are found, log once and continue.
- [ ] **Step 3:** Add one warm-up decode run at engine creation when the option is set, leaving the cache, token count and sampler exactly as before. Test that state is unchanged.
- [ ] **Step 4:** Tests pass. Commit `Prefetch embeddings and warm up decode for NPU prefill`.

### Task 5: Kotlin API

**Files:**
- Modify: `kotlin/java/com/google/ai/edge/litertlm/{Config,Engine,LiteRtLmJni,Conversation}.kt`, `kotlin/java/com/google/ai/edge/litertlm/jni/litertlm.cc`, and `runtime/engine` only where a value must pass through

**Interfaces:**
- Produces:
  - `data class NpuPrefillConfig(val modelPath: String, val ropePath: String, val nativeLibraryDir: String)`
  - `EngineConfig(..., val npuPrefill: NpuPrefillConfig? = null)` as the last parameter; a non-null value with a backend other than `Backend.CPU` throws `IllegalArgumentException`
  - `data class PrefillReport(val npuTokens: Int, val cpuTokens: Int, val npuMillis: Double, val cpuMillis: Double, val cpuReason: String)` and `Conversation.getLastPrefillReport(): PrefillReport?`

- [ ] **Step 1:** Add the types, JNI signature and plumbing. The JNI function's parameter list must match in Kotlin and C++.
- [ ] **Step 2:** The workflow builds green. Commit `Expose NPU prefill in the Kotlin API`.

### Task 6: Gallery

**Files (in the separate `gallery` clone, branch `npu-prefill`, under `Android/src`):**
- Create: `litertlm/build.gradle.kts` (local module: Kotlin sources from `../../../LiteRT-LM/kotlin/java`, native libraries from an untracked `jniLibs/arm64-v8a`), `app/src/main/java/com/google/ai/edge/gallery/runtime/NpuPrefillFiles.kt`, `app/src/test/java/com/google/ai/edge/gallery/runtime/NpuPrefillFilesTest.kt`
- Modify: `settings.gradle.kts`, `app/build.gradle.kts`, `AndroidManifest.xml`, `data/` (the `Accelerator` enum and allowlist parsing), `ui/llmchat/LlmChatModelHelper.kt`, the chat message statistics view

**Interfaces:**
- Consumes: Task 5's Kotlin types, Task 1's artifact.
- Produces: `object NpuPrefillFiles { fun find(dir: File): Result }` with `sealed interface Result { data class Ready(val model: File, val rope: File); data class Missing(val reason: String) }`; `Accelerator.CPU_NPU(label = "CPU + NPU")`

Decisions:
- The local module keeps the Maven dependencies of the published library, which supply the GPU libraries: `litert-gpu:2.5.0` and `litert-ynnpack:2.5.0`. Exclude `litertlm-android` everywhere and drop the `pickFirsts` rule, so exactly one `liblitertlm_jni.so` can be packaged.
- `versionName` stays as it is, because it selects the allowlist address.
- Install the Android SDK command-line tools into `npu-spike/android-sdk` only: platform 37.1, matching build tools, nothing else.
- `applicationId = "io.github.ironmanrox228228.hyprmobile"`, launcher name `hypr-mobile`. Keep the Kotlin namespace. `packaging.jniLibs.useLegacyPackaging = true` so the dispatch library exists as a file in `nativeLibraryDir`. arm64 only.
- Manifest: `<uses-native-library android:required="false">` for `libneuronusdk_adapter.mtk.so`, `libneuronusdk_adapter.8.mtk.so`, `libneuronusdk_adapter.9.mtk.so`, `libneuronusdk_adapter.10.mtk.so`, `libneuronusdk_adapter.so`, `libneuron_adapter_mgvi.so`, `libneuron_adapter.so`, `libneuron_sys_util.mtk.so`.
- NPU files live in `getExternalFilesDir("npu")` as `gemma4_e2b_prefill.tflite` and `rope_2048.bin`.
- Gemma 4 E2B offers "CPU + NPU" first and by default, then CPU, then GPU. If the bundled allowlist is replaced at run time by a downloaded one, apply this after loading so it survives. Vision and audio backends keep their present defaults.
- Under each reply the statistics show `Prefill: NPU, N tokens, X tok/s` or `Prefill: CPU (reason)`.
- Firebase and Hugging Face sign-in are left unconfigured. The app must start without them.

- [ ] **Step 1:** Build unmodified Gallery: `gradlew assembleRelease --max-workers=4`. Expected: an APK. This may run in parallel with Task 1.
- [ ] **Step 2:** Write failing unit tests for `NpuPrefillFiles.find`: both present, one missing, rope file of the wrong size, empty model file. Then for the default accelerator of Gemma 4 E2B and an unchanged default for another model.
- [ ] **Step 3:** Implement. Run `gradlew testReleaseUnitTest assembleRelease`. Expected: PASS and an APK.
- [ ] **Step 4:** Check the APK: contains both native libraries for arm64 only, the manifest entries and the application ID; no model files; `apksigner verify` passes.
- [ ] **Step 5:** Commit locally `Add CPU + NPU accelerator`.

### Task 7: Phone package

**Files:**
- Create: `tools/npu_prefill/make_rope.py`, `tools/npu_prefill/prepare_graph.py` (this repository); `npu-spike/install_hypr.sh` (untracked)

**Interfaces:**
- Consumes: the APK, `npu-spike/scripts/shrink_ctx.py`, `npu-spike/diag/scale_pow2.py`, `npu-spike/models/sec1.tflite`.

- [ ] **Step 1:** `make_rope.py`: run the helper's `prefill_rope_128` for positions 0..2047 and write i8 rows in the order cos(512), sin(512), local_cos(256), local_sin(256). Check that rows for positions 700..827 equal a direct helper run.
- [ ] **Step 2:** `prepare_graph.py`: norm expansion, float32 softmax, the context cut and power-of-two scaling in one documented script. Check its output is byte-identical to `npu-spike/diag/2k_pow2.tflite`.
- [ ] **Step 3:** `install_hypr.sh`, written but **not run**: exits if `PHONE_PAUSED` exists; installs the APK; copies `/data/local/tmp/npu-spike/npu_2kp.tflite` and the rope table into the app's `npu` folder, and `/data/local/tmp/npu-spike/e2b.litertlm` to where Gallery looks for a finished download of Gemma 4 E2B at the allowlist's commit; checks sizes; deletes nothing.
- [ ] **Step 4:** Commit the two scripts `Add scripts that prepare the NPU prefill files`.

## After the plan

The user tests on the phone: does the app use the NPU, are replies right, is it fast. The spec's speed, accuracy and five-message checks run then, not before.
