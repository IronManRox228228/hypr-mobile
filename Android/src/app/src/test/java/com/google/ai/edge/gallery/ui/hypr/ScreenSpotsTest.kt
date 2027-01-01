package com.google.ai.edge.gallery.ui.hypr

import androidx.compose.ui.geometry.Rect
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

private const val WIDTH = 412
private const val HEIGHT = 915

class ScreenSpotsTest {
  private val host = SheetHost(mayMove = { true }, seed = 7).apply { resize(WIDTH, HEIGHT, 1f) }

  private fun addSpots() {
    for ((i, spot) in Vinyl.screenSpots(7, "chat", 412f, 915f).withIndex()) {
      host.setScreenSpots(
        i,
        "screen:chat",
        spot.colour,
        Rect(0f, 0f, 412f, 915f),
        floatArrayOf(spot.x, spot.y),
      )
    }
  }

  private fun tints() =
    List(host.sim.rows * host.sim.columns) {
      host.tintAt(it % host.sim.columns, it / host.sim.columns)
    }

  @Test
  fun theyHideNothing() {
    addSpots()

    for (j in 0 until host.sim.rows) for (i in 0 until host.sim.columns) {
      assertTrue(!host.isHidden(i, j))
    }
  }

  @Test
  fun allFourColoursShow_alongTheEdgesOnly() {
    addSpots()

    assertEquals(setOf(-1, 0, 1, 2, 3), tints().toSet())
    for (j in 0 until host.sim.rows) for (i in 0 until host.sim.columns) {
      if (host.tintAt(i, j) < 0) continue
      val x = (i - 1) * 8f
      val y = (j - 1) * 8f
      val fromEdge = minOf(minOf(x, WIDTH - x), minOf(y, HEIGHT - y))
      assertTrue("$x, $y", fromEdge <= Vinyl.SPREAD_LIMIT)
    }
  }

  @Test
  fun theSameInstallAndScreenGiveTheSameSpots() {
    val spots = Vinyl.screenSpots(7, "chat", 412f, 915f)

    assertEquals(spots, Vinyl.screenSpots(7, "chat", 412f, 915f))
    assertTrue(spots != Vinyl.screenSpots(8, "chat", 412f, 915f))
    assertTrue(spots != Vinyl.screenSpots(7, "models", 412f, 915f))
    assertEquals(listOf(2, 2, 2, 2), (0..3).map { c -> spots.count { it.colour == c } })
  }

  @Test
  fun removingThemLeavesEveryDotGrey() {
    addSpots()
    repeat(8) { host.removeSpots(it) }

    assertEquals(setOf(-1), tints().toSet())
  }
}
