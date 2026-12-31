package com.google.ai.edge.gallery.runtime

import java.io.File
import java.io.RandomAccessFile
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

private const val MODEL_NAME = "gemma4_e2b_prefill.tflite"
private const val ROPE_NAME = "rope_2048.bin"
private const val ROPE_BYTES = 3145728L

class NpuPrefillFilesTest {
  @get:Rule val folder = TemporaryFolder()

  private fun write(name: String, size: Long) =
    File(folder.root, name).also { file -> RandomAccessFile(file, "rw").use { it.setLength(size) } }

  private fun missingReason(dir: File?): String {
    val result = NpuPrefillFiles.find(dir)
    assertTrue("expected Missing, got $result", result is NpuPrefillFiles.Result.Missing)
    return (result as NpuPrefillFiles.Result.Missing).reason
  }

  @Test
  fun bothFilesPresent_isReady() {
    val model = write(MODEL_NAME, 10)
    val rope = write(ROPE_NAME, ROPE_BYTES)

    assertEquals(NpuPrefillFiles.Result.Ready(model, rope), NpuPrefillFiles.find(folder.root))
  }

  @Test
  fun noModel_namesTheModel() {
    write(ROPE_NAME, ROPE_BYTES)

    assertEquals("$MODEL_NAME is missing", missingReason(folder.root))
  }

  @Test
  fun noRopeTable_namesTheTable() {
    write(MODEL_NAME, 10)

    assertEquals("$ROPE_NAME is missing", missingReason(folder.root))
  }

  @Test
  fun ropeTableOfWrongSize_givesBothSizes() {
    write(MODEL_NAME, 10)
    write(ROPE_NAME, ROPE_BYTES - 1)

    assertEquals("$ROPE_NAME is 3145727 bytes, not 3145728", missingReason(folder.root))
  }

  @Test
  fun emptyModel_isMissing() {
    write(MODEL_NAME, 0)
    write(ROPE_NAME, ROPE_BYTES)

    assertEquals("$MODEL_NAME is empty", missingReason(folder.root))
  }

  @Test
  fun noExternalStorage_isMissing() {
    assertEquals("app storage is not available", missingReason(null))
  }
}
