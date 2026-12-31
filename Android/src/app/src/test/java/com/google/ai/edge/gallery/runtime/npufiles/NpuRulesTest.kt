package com.google.ai.edge.gallery.runtime.npufiles

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class NpuRulesTest {
  private val files = NpuDownload.FILES

  private fun status(
    missing: List<NpuFile> = files,
    transfer: NpuTransfer = NpuTransfer.None,
    import: NpuImport = NpuImport.Idle,
  ) = npuStatus(missing, files, transfer, import)

  @Test
  fun onlyTheDimensity7300_isSupported() {
    assertTrue(NpuDownload.supports("MT6878"))
    assertTrue(NpuDownload.supports("mt6878"))
    assertFalse(NpuDownload.supports("MT6989"))
    assertFalse(NpuDownload.supports("SM8650"))
    assertFalse(NpuDownload.supports("unknown"))
  }

  @Test
  fun status_saysHowThingsStand() {
    assertEquals("Ready", status(missing = emptyList()))
    assertEquals("Missing", status())
    assertEquals(
      "Still missing: the position table",
      status(missing = listOf(NpuDownload.POSITION_TABLE)),
    )
    assertEquals("Downloading, 42%", status(transfer = NpuTransfer.Downloading(42, false)))
    assertEquals("Checking the download...", status(transfer = NpuTransfer.Downloading(99, true)))
    assertEquals("Waiting for a connection, 7%", status(transfer = NpuTransfer.Waiting(7)))
    assertEquals("Checking the file...", status(import = NpuImport.Checking))
    assertEquals(
      "The server answered HTTP 404. Missing.",
      status(transfer = NpuTransfer.Failed("The server answered HTTP 404")),
    )
  }

  @Test
  fun reload_onlyWhenTheFilesArrivedAndNoReplyIsRunning() {
    assertTrue(shouldReloadForNpu(loadedWithoutFiles = true, filesReady = true, replying = false))
    assertFalse(shouldReloadForNpu(loadedWithoutFiles = true, filesReady = true, replying = true))
    assertFalse(shouldReloadForNpu(loadedWithoutFiles = true, filesReady = false, replying = false))
    assertFalse(shouldReloadForNpu(loadedWithoutFiles = false, filesReady = true, replying = false))
  }
}
