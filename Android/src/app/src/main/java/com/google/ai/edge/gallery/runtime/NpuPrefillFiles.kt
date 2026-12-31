package com.google.ai.edge.gallery.runtime

import java.io.File

/** The two files that reading prompts on the NPU needs, in `getExternalFilesDir("npu")`. */
object NpuPrefillFiles {
  private const val MODEL_NAME = "gemma4_e2b_prefill.tflite"
  private const val ROPE_NAME = "rope_2048.bin"

  /** 2048 positions, each with rows of 512, 512, 256 and 256 bytes. */
  private const val ROPE_BYTES = 2048L * (512 + 512 + 256 + 256)

  sealed interface Result {
    data class Ready(val model: File, val rope: File) : Result

    /** [reason] is shown to the user under each reply. */
    data class Missing(val reason: String) : Result
  }

  /** Looks for the files in [dir], which is null when app storage is not available. */
  fun find(dir: File?): Result {
    if (dir == null) return Result.Missing("app storage is not available")
    val model = File(dir, MODEL_NAME)
    val rope = File(dir, ROPE_NAME)
    return when {
      !model.isFile -> Result.Missing("$MODEL_NAME is missing")
      model.length() == 0L -> Result.Missing("$MODEL_NAME is empty")
      !rope.isFile -> Result.Missing("$ROPE_NAME is missing")
      rope.length() != ROPE_BYTES ->
        Result.Missing("$ROPE_NAME is ${rope.length()} bytes, not $ROPE_BYTES")
      else -> Result.Ready(model, rope)
    }
  }
}
