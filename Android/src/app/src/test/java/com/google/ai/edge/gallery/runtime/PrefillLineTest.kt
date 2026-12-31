package com.google.ai.edge.gallery.runtime

import com.google.ai.edge.litertlm.PrefillReport
import org.junit.Assert.assertEquals
import org.junit.Test

class PrefillLineTest {
  @Test
  fun npuOnly_givesTokensAndSpeed() {
    assertEquals(
      "Prefill: NPU, 512 tokens, 500 tok/s",
      prefillLine(PrefillReport(512, 0, 1024.0, 0.0, "")),
    )
  }

  @Test
  fun cpuOnly_givesTheReason() {
    assertEquals(
      "Prefill: CPU (media)",
      prefillLine(PrefillReport(0, 40, 0.0, 100.0, "media")),
    )
  }

  @Test
  fun mixed_givesBoth() {
    assertEquals(
      "Prefill: NPU, 128 tokens, 400 tok/s; CPU, 5 tokens (past the NPU context)",
      prefillLine(PrefillReport(128, 5, 320.0, 50.0, "past the NPU context")),
    )
  }
}
