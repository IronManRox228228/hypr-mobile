# NPU prefill with CPU decode for LiteRT-LM on MediaTek

Status: approved to build on 2026-12-31, with the Edge Gallery app as the target.
The section "Changes for the app" overrides anything below that disagrees with it.
Tested device: a phone with MediaTek Dimensity 7300 (MT6878), Android 16
Tested model: Gemma 4 E2B

## Changes for the app

The user asked for a modified Edge Gallery as a daily driver, built without the
phone, and then tested by them. This changes the design as follows:

- **The app is the product.** The command-line program is no longer a goal. The
  Kotlin API gets the new option, and Gallery gets a "CPU + NPU" accelerator.
- **The app installs beside Google's Gallery** under its own application ID, since
  it cannot carry Google's signature. Chats and downloads are not shared.
- **The NPU graph is the copy already compiled for this phone.** The app does not
  compile it, so the compiler plugin and the wait of a few minutes at first start
  are gone. If a system update makes the file unusable, the app says so and uses
  the CPU.
- **Masks are computed in C++ and positions come from a small table**, instead of
  running a helper graph.
- **The NPU's cache copy is refreshed from the CPU cache at the start of every
  prompt**, instead of tracking which positions are valid. It costs well under
  0.1 s and cannot go stale after a rollback, reset or session switch.
- **Whether an ordinary app may use the NPU is still unknown.** The app must show
  which processor read each prompt, and why, so the first test answers it.
- Phone checks happen only when the user hands the phone over.

## Why

On this phone LiteRT-LM reads prompts and writes replies on either the CPU or
the GPU. The NPU is not used for the installed model. A feasibility test showed
that the NPU can read prompts much faster while the CPU, which is the fastest
decoder on this phone, writes the reply. The aim is faster replies and fast
handling of long prompts, inside LiteRT-LM rather than in a test program.

## What the feasibility test measured

| | Result |
|---|---|
| NPU prefill | about 270 ms per 128 tokens |
| Handover from NPU to CPU | 4 to 15 ms |
| First token, 512-token prompt, files not in memory | 1.4 to 1.5 s (6.2 to 6.5 s without prefetching) |
| First token, 1,920-token prompt, files not in memory | 4.5 to 4.8 s in 5 of 6 runs, 8.3 s in one unexplained run |
| Decode | 13 to 15 tokens/s |
| Correct next token, 1,016 positions in four texts | 578, against 573 for the original graphs |

Not tested yet: a second message in the same chat, prompts that are not a
multiple of 128 tokens, use from inside an Android app, and other phones.

## Goals

1. A command-line LiteRT-LM on the phone that uses the NPU for prefill and the
   CPU for decode, chosen with a flag.
2. Prompts of any length work, and so do follow-up messages in one chat.
3. First-token time within 10% of the table above, and decode speed no more
   than 3% below the same build with the flag off.
4. With the flag off, behaviour is the same as upstream LiteRT-LM.

## Non-goals

- Edge Gallery or any other app. Gallery ships its own copy of LiteRT-LM.
- Decoding on the NPU or GPU, and further GPU work.
- Images, audio, LoRA adapters, or batch sizes above one with the NPU on. Those
  requests use the normal CPU prefill.
- Other models and chips. The code should not block them, but only the device
  and model above are tested.

## What would make this a failure

- Wrong text without an error. Any doubt about the cache must lead to CPU
  prefill, never to a guess.
- Publishing model weights. The repository is public, so Gemma files, and graphs
  made from them, stay out of it. It holds the scripts that make them.
- Personal details in commits, logs or build output.

## Approaches considered

A. **Add NPU prefill to the existing CPU executor (chosen).** Prefill already
   runs in chunks through `LlmLiteRtCompiledModelExecutorStatic::Prefill`.
   Templates, sampling, sessions and speculative decoding stay as they are. The
   cost is keeping two copies of the KV cache in step.
B. **Extend the NPU executor to decode on the CPU.** It has its own cache and
   sampling code, built for models that run wholly on the NPU, and it also
   serves other chips. More change and more risk.
C. **A separate small library.** Can be built on the Windows PC today, but loses
   chat templates, sampling, sessions and the existing APIs.

## Design

### User-visible behaviour

Two new flags on `litert_lm_advanced_main`. The simpler `litert_lm_main` is left
alone: it has no cache directory option, hides the log lines this feature relies
on, and sends only one message.

- `--prefill_backend=npu` (default: same as `--backend`). Only valid with
  `--backend=cpu`; anything else is an error at start-up.
- `--npu_prefill_model=<path>`: the NPU prefill package, a separate file. The
  installed `.litertlm` file is not changed.

The first start compiles the graph for the phone's NPU, which takes a few
minutes, and stores the result in `--cache_dir`. Later starts reuse it. This needs
MediaTek's compiler plugin library, found through the existing
`--litert_compiler_lib_dir` flag. At start-up the program checks that the whole
graph really runs on the NPU. If it does not, for example because the plugin is
missing, it says so and uses the CPU, so a silent CPU run cannot pass as NPU.

The log says which backend handled each prompt and why, if it fell back.

The context length stays at LiteRT-LM's current value, 2,048 in our runs. A longer
chat needs the existing `--max_num_tokens` flag. The NPU then reads positions up to
2,048 and the CPU reads the rest. The speed goals apply at 2,048; longer contexts
are measured and reported without a target.

### The prefill package

It holds the prefill graph (285 MB) and the small mask and position helper graph
(under 0.1 MB). It is made on the PC by scripts from the public Gemma NPU file,
with four edits that the feasibility test proved necessary:

- the 116 norm composites are expanded into plain operations;
- the 14 softmax operations run in float32;
- the context is cut from 4,096 to 2,048 tokens;
- the norm layers are scaled by exact powers of two so that 16-bit maths does not
  overflow. On the PC this gives a cache identical to the unscaled graph's.

Token embeddings come from the installed model through LiteRT-LM's existing
lookup, which avoids shipping another 1.5 GB. The test used the NPU file's own
embedding tables, so the two are first compared bit for bit. If they differ, the
installed model's embeddings are still used, provided accuracy meets the limit under
Acceptance checks. If it does not, work stops for a decision.

### Reading a prompt

A new class, `NpuPrefill`, owns the NPU graph and the NPU's copy of the KV cache.
The CPU executor calls it from `Prefill`. For each block of up to 128 tokens it:

1. looks up the embeddings and builds the mask and positions;
2. runs the NPU graph;
3. writes the new cache entries into the CPU cache, transposed, and into the
   NPU's own copy.

A last block shorter than 128 tokens is padded. Real tokens cannot see padding,
because the mask only looks backwards. Only entries for real tokens are copied
into either cache.

LiteRT-LM's token bookkeeping, including the last prompt token that it holds back
for the first decode step, stays in the executor and is not duplicated.

### Follow-up messages

`NpuPrefill` records how many positions of its own cache are valid. Before
reading a new prompt it copies the positions it lacks, normally the last reply,
from the CPU cache. This takes about as long as the handover.

If the executor rolls back, resets, or restores another session, the valid count
drops to the last position known to be shared, or to zero. The CPU cache is
always the correct one.

### When the CPU reads the prompt instead

- A block would go past position 2,048, when a longer context was requested.
- The request uses a feature listed under non-goals.
- The NPU graph fails to load or run. The failed block is run again on the CPU,
  and the NPU stays off until restart.
- The caches do not match in type, scale or shape. This is checked at start-up.

### Start-up and cold files

- Before a prompt is read, the pages holding its embeddings are requested from
  storage in one go. This applies whenever NPU prefill is on.
- The CPU decoder uses LiteRT-LM's existing weight cache file (788 MB for this
  model).
- One warm-up decode step runs at load, because the first step otherwise takes
  about 4 s without the weight cache. It must leave no trace in the cache or in
  the token count.

## Building

The fork is public at `hypr-mobile`. LiteRT-LM documents Android builds only from
Linux and macOS, and the development PC runs Windows without Docker or WSL, so
GitHub's Linux machines do the building. One new, manually started workflow
builds the arm64 command-line program and the MediaTek dispatch and compiler plugin
libraries, all from the same LiteRT version. The upstream workflows are turned off
in the fork before anything is pushed.

If the standard GitHub machines run out of disk, memory or time, work stops and
the choice of build route comes back for a decision.

## Order of work

1. Build unmodified LiteRT-LM on GitHub and confirm on the phone that it matches
   the prebuilt program's speed.
2. Prove follow-up messages, padded blocks and the shared embeddings in the
   existing test program, where a cycle takes seconds. Stop if any of them fails.
3. Add `NpuPrefill` and the flags, with fallback.
4. Add prefetching and the warm-up step.
5. Run the acceptance checks.

## Acceptance checks

- Unit tests run in the build workflow for padding, cache copying in both
  directions, rollback and each fallback reason, using a fake NPU graph.
- On the phone, with prompts of 1, 127, 128, 129, 700 and 1,900 tokens: replies
  are coherent. With `--max_num_tokens=4096`, a 2,500-token prompt completes and
  the log shows the switch to the CPU.
- A five-message chat where later questions depend on earlier answers.
- Correct next tokens on the same 1,016 positions: at least 563, which is no more
  than 10 below the original graphs. This runs through the finished LiteRT-LM code,
  using a small test-only program that feeds the real text and prints the top token
  at each position. LiteRT-LM has nothing that does this today.
- Exact token match with the CPU is not required. Changing 13 of 131,072 cache
  values by one step already changes about 18% of predictions on the two novels.
- Speed goals above, as the median of three interleaved runs.
- With the flag off, greedy output is identical to the unmodified build.

## Left to the builder

File layout, class interface details, how the two caches are locked, log wording,
and the exact workflow steps.
