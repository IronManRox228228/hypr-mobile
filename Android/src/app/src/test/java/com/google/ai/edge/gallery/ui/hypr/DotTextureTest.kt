package com.google.ai.edge.gallery.ui.hypr

import kotlin.math.abs
import kotlin.math.floor
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DotTextureTest {
  @Test
  fun theShaderDrawsFromAndroid13UnlessPointsAreForced() {
    assertFalse(DotTexture.useShader(31, forcePoints = false))
    assertFalse(DotTexture.useShader(32, forcePoints = false))
    assertTrue(DotTexture.useShader(33, forcePoints = false))
    assertTrue(DotTexture.useShader(36, forcePoints = false))
    assertFalse(DotTexture.useShader(36, forcePoints = true))
  }

  @Test
  fun aDotSurvivesItsPixel() {
    val spacing = 24f
    val maxSize = DotTexture.MAX_SIZE_DP * 3
    for (level in DotTexture.Level.entries) {
      val range = level.range * spacing
      for (step in -100..100) {
        val move = range * step / 100f
        val size = abs(step) / 100f * maxSize
        val pixel = DotTexture.encode(move, -move, size, range, maxSize)
        assertEquals(0xFF, pixel ushr 24)
        assertEquals(move, DotTexture.moveOf(pixel shr 16 and 255, range), range / 250)
        assertEquals(-move, DotTexture.moveOf(pixel shr 8 and 255, range), range / 250)
        assertEquals(size, (pixel and 255) / 255f * maxSize, maxSize / 500)
      }
      assertEquals(0f, DotTexture.moveOf(DotTexture.encode(0f, 0f, 1f, range, maxSize) shr 16 and 255, range))
    }
    assertEquals(DotTexture.encode(0f, 0f, 0f, spacing, maxSize), DotTexture.NONE)
  }

  /** Across one axis: every pixel a dot covers looks at the dot's place. */
  @Test
  fun noDotIsMissed() {
    val spacing = 24f
    for (tenth in 0..580) {
      val reach = tenth / 10f
      val level = DotTexture.levelFor(reach, spacing)
      val half = 2f
      val move = reach - half
      if (move < 0) continue
      for (signed in floatArrayOf(move, -move)) {
        val centre = 10 * spacing + signed
        var pixel = floor(centre - half) + 0.5f
        while (pixel - 0.5f < centre + half) {
          if (pixel + 0.5f > centre - half) {
            // As the shader does it, with the grid's margin of one place.
            val base = floor(pixel / spacing + if (level.nearest) 1.5f else 1f).toInt()
            assertTrue("reach $reach, $level", 11 in base + level.first..base + level.last)
          }
          pixel += 1f
        }
      }
    }
  }

  @Test
  fun eachLevelHasItsOwnShader() {
    val shaders = DotTexture.Level.entries.map { DotTexture.shader(it) }
    assertEquals(shaders.size, shaders.toSet().size)
    assertTrue(shaders.all { "half4 main(float2 position)" in it })
  }
}
