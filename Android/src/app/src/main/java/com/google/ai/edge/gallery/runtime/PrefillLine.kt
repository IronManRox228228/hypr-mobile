package com.google.ai.edge.gallery.runtime

import com.google.ai.edge.litertlm.PrefillReport
import java.util.Locale

/** The statistics line for a prompt that was read with the "CPU + NPU" accelerator. */
fun prefillLine(report: PrefillReport): String {
  if (report.npuTokens <= 0) return cpuPrefillLine(report.cpuReason)
  val speed =
    if (report.npuMillis > 0) {
      String.format(Locale.US, ", %.0f tok/s", report.npuTokens * 1000 / report.npuMillis)
    } else {
      ""
    }
  val npu = "Prefill: NPU, ${report.npuTokens} tokens$speed"
  if (report.cpuTokens <= 0) return npu
  // Part of the prompt fell back to the CPU.
  val reason = if (report.cpuReason.isEmpty()) "" else " (${report.cpuReason})"
  return "$npu; CPU, ${report.cpuTokens} tokens$reason"
}

/** The statistics line when the NPU read none of the prompt. */
fun cpuPrefillLine(reason: String): String =
  if (reason.isEmpty()) "Prefill: CPU" else "Prefill: CPU ($reason)"
