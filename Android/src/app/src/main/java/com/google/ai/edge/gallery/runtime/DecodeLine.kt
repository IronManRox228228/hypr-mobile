package com.google.ai.edge.gallery.runtime

import com.google.ai.edge.gallery.data.Accelerator
import com.google.ai.edge.litertlm.DecodeReport
import java.util.Locale

/**
 * The statistics line for how fast a reply was written, or null when there is no speed to give: the
 * speed is measured from the first token to the last, which takes at least two of them.
 *
 * @param accelerator The one the model was loaded with. "CPU + NPU" decodes on the CPU.
 */
fun decodeLine(report: DecodeReport, accelerator: Accelerator): String? {
  if (report.tokens <= 1 || report.timedTokens <= 0 || report.timedMillis <= 0) return null
  val processor = if (accelerator == Accelerator.CPU_NPU) Accelerator.CPU.label else accelerator.label
  return String.format(
    Locale.US,
    "Decode: %s, %d tokens, %.1f tok/s",
    processor,
    report.tokens,
    report.timedTokens * 1000 / report.timedMillis,
  )
}
