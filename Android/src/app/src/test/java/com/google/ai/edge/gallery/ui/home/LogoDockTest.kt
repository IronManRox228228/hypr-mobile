package com.google.ai.edge.gallery.ui.home

import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class LogoDockTest {
  // Pixels at density 1: a 412 wide window, a 24 high status bar, a 64 high top bar.
  private val rest = Rect(24f, 112f, 204f, 152f)
  private val dock = Offset(206f, 56f)

  private fun at(scroll: Float, rest: Rect = this.rest, dock: Offset = this.dock) =
    logoPlacement(scroll, rest, dock, maxWidth = 292f, maxHeight = 32f)

  private fun LogoPlacement.center(rest: Rect) =
    Offset(left + rest.width * scale / 2f, top + rest.height * scale / 2f)

  @Test
  fun startsInItsPlaceAtFullSize() {
    assertEquals(LogoPlacement(24f, 112f, 1f), at(0f))
    // Overscrolling at the top does not push it further.
    assertEquals(at(0f), at(-30f))
  }

  @Test
  fun halfwayItHasRisenWithThePageAndIsMostOfTheWayAcross() {
    val distance = rest.center.y - dock.y
    val half = at(distance / 2)
    assertEquals(rest.center.y - distance / 2, half.center(rest).y, 0.001f)
    assertEquals(rest.center.x + (dock.x - rest.center.x) * 0.75f, half.center(rest).x, 0.001f)
    assertEquals(0.85f, half.scale, 0.001f)
  }

  @Test
  fun docksInTheMiddleOfTheBarAndStaysThere() {
    val docked = at(rest.center.y - dock.y)
    assertEquals(dock.x, docked.center(rest).x, 0.001f)
    assertEquals(dock.y, docked.center(rest).y, 0.001f)
    assertEquals(0.8f, docked.scale, 0.001f)
    assertEquals(docked, at(5000f))
  }

  @Test
  fun mirrorsInRightToLeft() {
    val mirrored = Rect(412f - rest.right, rest.top, 412f - rest.left, rest.bottom)
    for (scroll in listOf(0f, 30f, 60f, 200f)) {
      val left = at(scroll)
      val right = at(scroll, mirrored)
      assertEquals(412f - left.center(rest).x, right.center(mirrored).x, 0.001f)
      assertEquals(left.top, right.top, 0.001f)
    }
  }

  @Test
  fun neverCoversTheMenuButtonOnTheWay() {
    // The button: 48 square, 4 from the start edge, in the middle of the bar's height.
    val button = Rect(4f, 32f, 52f, 80f)
    for (width in listOf(320f, 360f, 412f, 900f)) {
      for (scroll in 0..200) {
        val p = at(scroll.toFloat(), dock = Offset(width / 2, 56f))
        val logo = Rect(p.left, p.top, p.left + rest.width * p.scale, p.top + rest.height * p.scale)
        assertTrue("width $width scroll $scroll: $logo", !logo.overlaps(button))
      }
    }
  }
}
