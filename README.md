<p align="center"><img src="hypr/wordmark.png" alt="HYPR" width="420"></p>

**HYPR is an Android app for running language models on your phone, offline.**

It is a modified [Google AI Edge Gallery](https://github.com/google-ai-edge/gallery) on a modified [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) engine. The stock app does not offer the NPU on the Dimensity 7300. This is an early preview, tested on one phone so far.

On a PC with an NVIDIA GPU? See its sibling, [hypr-cpp](https://github.com/IronManRox228228/hypr-cpp), a speed-focused fork of llama.cpp.

<p align="center">
  <img src="hypr/home.png" alt="Home screen" width="280">
  &nbsp;&nbsp;
  <img src="hypr/chat.png" alt="A chat, with the reading and writing speed under the reply" width="280">
</p>

## Speed

Gemma 4 E2B on a TECNO Pova 7 Pro (Dimensity 7300, 8 GB RAM, Android 16), measured in the app:

| | Tokens per second |
|---|---|
| Reading a 1,094-token prompt on the NPU | about 460 |
| Writing on the CPU | about 12.5 |
| Writing very predictable text with speculative decoding on | about 21 |

Speculative decoding is a switch in the model settings. It does not help with ordinary prose yet, so it is off by default.

## Install

You need Android 12 or newer and a 64-bit ARM phone. 8 GB of RAM or more is recommended.

1. Download the APK from the [releases page](https://github.com/IronManRox228228/hypr-mobile/releases) and install it.
2. Open **AI Chat**, download **Gemma 4 E2B** (2.6 GB) and tap **Try it**. If a memory warning appears, tap **Proceed anyway**. On phones with little free memory the app may close.
3. Only on a Dimensity 7300: go to **Settings**, **NPU files**, **Download** (290 MB). Then choose **CPU + NPU** as the accelerator in the model settings.

The speed is shown under every reply.

## What works where

| Phone | Reading prompts | Writing replies |
|---|---|---|
| Dimensity 7300, Gemma 4 E2B | NPU, CPU or GPU | CPU or GPU |
| Other chips, or other models | CPU or GPU | CPU or GPU |

- The NPU reads the first 2,048 tokens of a chat. After that the CPU takes over, and so it does for images and audio.
- If the NPU cannot be used, HYPR falls back to the CPU and says so.

**Have another phone?** Please [open an issue](https://github.com/IronManRox228228/hypr-mobile/issues) with your phone model and a screenshot of the speed lines. Reports from other Dimensity 7300 phones are especially welcome.

## What is in this repository

| Branch | Contents |
|---|---|
| [`app-skin`](https://github.com/IronManRox228228/hypr-mobile/tree/app-skin) | The Android app, based on Google AI Edge Gallery |
| [`npu-prefill`](https://github.com/IronManRox228228/hypr-mobile/tree/npu-prefill) | The engine with NPU prompt reading, based on LiteRT-LM |
| `main` | LiteRT-LM as published by Google, plus this page |

Both are built with GitHub Actions: see `hypr-app.yml` in the app branch and `hypr-android.yml` in the engine branch. The NPU files, and how they were made, are [on Hugging Face](https://huggingface.co/IronManRox/hypr-mobile-npu).

Google's own LiteRT-LM page is kept in [README-LiteRT-LM.md](README-LiteRT-LM.md).

## Credits and licence

HYPR is built on Google AI Edge Gallery, LiteRT-LM and Gemma 4, all released by Google under the Apache License 2.0. HYPR's changes use the same licence; see [LICENSE](LICENSE).

This is an unofficial project. It is not affiliated with or endorsed by Google or MediaTek.
