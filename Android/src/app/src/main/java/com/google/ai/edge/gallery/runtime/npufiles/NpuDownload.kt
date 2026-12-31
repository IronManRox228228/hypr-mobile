package com.google.ai.edge.gallery.runtime.npufiles

/** One of the files that reading prompts on the NPU needs. */
data class NpuFile(
  /** The name it is stored under, in `getExternalFilesDir("npu")`. */
  val name: String,
  /** What the user is told it is. */
  val label: String,
  val bytes: Long,
  /** Lower-case hex. */
  val sha256: String,
  val url: String,
)

/** What the files are and where they come from. */
object NpuDownload {
  /** A public repository, pinned to one commit. */
  private const val BASE =
    "https://huggingface.co/IronManRox/hypr-mobile-npu/resolve/" +
      "311b2d34ead65b6a61f5893b277aa20080714c8b/"

  val MODEL =
    NpuFile(
      name = "gemma4_e2b_prefill.tflite",
      label = "the NPU model",
      bytes = 286_782_844L,
      sha256 = "7ab2803facdff23d6989d14e0e50d2c732263c7c4fe9859e956c9bd2d2da44d9",
      url = BASE + "gemma4_e2b_prefill_mt6878.tflite",
    )

  val POSITION_TABLE =
    NpuFile(
      name = "rope_2048.bin",
      label = "the position table",
      bytes = 3_145_728L,
      sha256 = "8446a7c49a4f2ae78d32620a70d2efccce25954b93b592c86411dddd01f2d976",
      url = BASE + "rope_2048.bin",
    )

  val FILES = listOf(MODEL, POSITION_TABLE)

  /** `Build.SOC_MODEL` of the chips the files are compiled for: the Dimensity 7300. */
  private val CHIPS = setOf("MT6878")

  fun supports(socModel: String): Boolean = socModel.trim().uppercase() in CHIPS
}
