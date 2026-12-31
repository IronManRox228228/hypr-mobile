package com.google.ai.edge.gallery.ui.hypr

import kotlin.math.abs
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

private const val SECOND = 1_000_000_000L
// A 412 by 915 dp screen with a dot every 8 dp.
private const val COLUMNS = 54
private const val ROWS = 117

class ColourFieldTest {
  private fun field() = ColourField().apply { resize(COLUMNS, ROWS, 8f) }

  private fun ColourField.dots(nanos: Long): IntArray {
    moveTo(nanos)
    return IntArray(COLUMNS * ROWS) { at(it % COLUMNS, it / COLUMNS) }
  }

  /** The largest difference in any channel between two dots' colours. */
  private fun apart(a: Int, b: Int): Int =
    intArrayOf(16, 8, 0).maxOf {
      abs((DotPalette.colours[a] shr it and 255) - (DotPalette.colours[b] shr it and 255))
    }

  @Test
  fun neighbouringDotsAndFramesAreAlike() {
    val field = field()
    var pairs = 0
    var jumps = 0
    fun compare(a: Int, b: Int) {
      pairs++
      if (apart(a, b) > 90) jumps++
    }
    for (second in 0L..120L step 7) {
      val now = field.dots(second * SECOND)
      for (j in 0 until ROWS) for (i in 0 until COLUMNS) {
        val k = j * COLUMNS + i
        if (i > 0) compare(now[k], now[k - 1])
        if (j > 0) compare(now[k], now[k - COLUMNS])
      }
      val next = field.dots(second * SECOND + SECOND / 30)
      for (k in now.indices) compare(now[k], next[k])
    }

    // Only where three colours meet is there no blend to step through.
    assertTrue("$jumps of $pairs", jumps < pairs / 500)
  }

  @Test
  fun allFourColoursAreNormallyOnTheScreen() {
    val field = field()
    var samples = 0
    var scarce = 0
    for (second in 0L..600L step 4) {
      val dots = field.dots(second * SECOND)
      for (colour in 0 until 4) {
        samples++
        if (dots.count { it == colour } < dots.size / 50) scarce++
      }
    }

    assertTrue("$scarce of $samples", scarce < samples / 20)
  }

  @Test
  fun theColoursChangeOverTime() {
    val field = field()
    val before = field.dots(0)
    val after = field.dots(15 * SECOND)

    assertTrue(before.indices.count { apart(before[it], after[it]) > 60 } > before.size / 3)
  }

  @Test
  fun theSameTimeGivesTheSameColours() {
    val field = field()
    val first = field.dots(12 * SECOND)
    field.dots(40 * SECOND)

    assertArrayEquals(first, field.dots(12 * SECOND))
    assertArrayEquals(first, field().dots(12 * SECOND))
  }

  @Test
  fun thePaletteHoldsTheFourColoursAndTheirBlends() {
    assertEquals(22, DotPalette.colours.size)
    // Blue at 0.72 of full.
    assertEquals(0xFF3060B0.toInt(), DotPalette.colours[0])
    val blends = buildSet {
      for (a in 0 until 4) for (b in a + 1 until 4) for (q in 1..3) add(DotPalette.blended(a, b, q))
    }
    assertEquals((4 until 22).toSet(), blends)
  }

  @Test
  fun otherScreensGetThePlainGrey() {
    for (index in DotPalette.colours.indices) {
      assertEquals(SheetTuning.DOT_COLOR, DotPalette.dot(coloured = false, index))
      assertEquals(DotPalette.colours[index], DotPalette.dot(coloured = true, index))
    }
  }
}
