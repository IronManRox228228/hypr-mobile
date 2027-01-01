package com.google.ai.edge.gallery.runtime

import com.google.ai.edge.gallery.data.Accelerator
import com.google.ai.edge.litertlm.DecodeReport
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class DecodeLineTest {
  // 171 tokens, the 170 after the first one in 13.71 s.
  private val report = DecodeReport(171, 170, 13710.0)

  @Test
  fun givesTokensAndSpeed() {
    assertEquals("Decode: CPU, 171 tokens, 12.4 tok/s", decodeLine(report, Accelerator.CPU))
  }

  @Test
  fun eachAccelerator_namesTheProcessorThatDecoded() {
    assertEquals("Decode: CPU, 171 tokens, 12.4 tok/s", decodeLine(report, Accelerator.CPU_NPU))
    assertEquals("Decode: GPU, 171 tokens, 12.4 tok/s", decodeLine(report, Accelerator.GPU))
  }

  @Test
  fun oneToken_hasNoLine() {
    assertNull(decodeLine(DecodeReport(1, 0, 0.0), Accelerator.CPU))
  }

  @Test
  fun tokensOfASingleStep_haveNoSpeed() {
    assertNull(decodeLine(DecodeReport(3, 0, 0.0), Accelerator.CPU))
  }
}
