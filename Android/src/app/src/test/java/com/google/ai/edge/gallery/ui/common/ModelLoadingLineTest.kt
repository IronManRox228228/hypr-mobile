package com.google.ai.edge.gallery.ui.common

import com.google.ai.edge.gallery.data.Accelerator
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

private const val MODEL = "gemma-4-E2B-it.litertlm"

class ModelLoadingLineTest {
  @get:Rule val folder = TemporaryFolder()

  @Test
  fun theLineNamesTheAccelerator() {
    assertEquals("Loading on GPU\u2026", loadingText(Accelerator.GPU, firstGpuLoad = false))
    assertEquals("Loading on CPU\u2026", loadingText(Accelerator.CPU, firstGpuLoad = false))
    assertEquals("Loading on CPU + NPU\u2026", loadingText(Accelerator.CPU_NPU, firstGpuLoad = false))
    assertEquals(
      "Loading on GPU\u2026 The first load takes longer.",
      loadingText(Accelerator.GPU, firstGpuLoad = true),
    )
    assertEquals("Loading on CPU\u2026", loadingText(Accelerator.CPU, firstGpuLoad = true))
  }

  @Test
  fun gpuFilesAreThoseOfTheModelItself() {
    assertFalse(hasGpuFiles(folder.root, MODEL))
    // Of the drafter alone, of another model, and the CPU's.
    folder.newFile("${MODEL}_17_25.mtp_drafter_mldrift_program_cache.bin")
    folder.newFile("other.litertlm_17_25_mldrift_program_cache.bin")
    folder.newFile("${MODEL}_17_25.xnnpack_cache")
    assertFalse(hasGpuFiles(folder.root, MODEL))

    folder.newFile("${MODEL}_1778172251_2588147712_mldrift_program_cache.bin")

    assertTrue(hasGpuFiles(folder.root, MODEL))
    assertFalse(hasGpuFiles(null, MODEL))
  }
}
