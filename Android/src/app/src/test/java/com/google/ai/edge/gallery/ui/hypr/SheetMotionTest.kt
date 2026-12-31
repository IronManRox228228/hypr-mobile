package com.google.ai.edge.gallery.ui.hypr

import androidx.compose.ui.geometry.Rect
import kotlin.math.abs
import kotlin.math.hypot
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SheetMotionTest {
  private val second = 1_000_000_000L

  // A 412 by 915 dp window at density 1.
  private fun host() = SheetHost(mayMove = { true }).apply { resize(412, 915, 1f) }

  private val button = Rect(16f, 150f, 150f, 280f)

  /** Ticks at 60 frames a second and returns the time reached. */
  private fun SheetHost.run(from: Long, frames: Int): Long {
    var now = from
    repeat(frames) {
      now += second / 60
      tick(now)
    }
    return now
  }

  @Test
  fun theSwellStaysWithinItsLimitsForTenMinutes() {
    val swell = Swell()
    swell.resize(54, 117, 8f)
    var highest = 0f
    var furthest = 0f
    var sizes = 0.0
    var dots = 0
    var now = 3 * 86_400 * second // A phone that has been up for days.
    repeat(10 * 60 * 4) {
      now += second / 4
      swell.moveTo(now)
      for (j in 0 until 117 step 3) for (i in 0 until 54 step 3) {
        swell.at(i, j)
        sizes += SheetTuning.sizeFor(swell.height)
        dots++
        highest = maxOf(highest, abs(swell.height))
        furthest = maxOf(furthest, hypot(swell.x, swell.y))
      }
    }
    assertTrue("height $highest", highest > 0.7f && highest <= 1.0001f)
    assertTrue("move $furthest", furthest > 0.5f && furthest <= 1.0001f)
    assertEquals(1f, SheetTuning.WEIGHT.sum(), 0.0001f)
    assertEquals(0.95, sizes / dots, 0.05)
  }

  @Test
  fun dotsGrowFromTheSmallestToTheLargestSize() {
    assertEquals(0.4f, SheetTuning.sizeFor(-1f), 0.0001f)
    assertEquals(0.9f, SheetTuning.sizeFor(0f), 0.0001f)
    assertEquals(2.0f, SheetTuning.sizeFor(1f), 0.0001f)
    // Always growing with the swell.
    for (n in -100 until 100) {
      assertTrue(SheetTuning.sizeFor((n + 1) / 100f) > SheetTuning.sizeFor(n / 100f))
    }
  }

  @Test
  fun theFrameRateFollowsTheState() {
    val pacer = FramePacer()
    assertEquals(30, pacer.fps(generating = false, rippling = false))
    assertEquals(0, pacer.fps(generating = false, rippling = true))
    assertEquals(20, pacer.fps(generating = true, rippling = false))
    assertEquals(20, pacer.fps(generating = true, rippling = true))
  }

  @Test
  fun pacedFramesKeepTheirRateOnAnyDisplay() {
    for (display in listOf(60, 90, 120, 144)) {
      for (fps in listOf(20, 30, 0)) {
        val pacer = FramePacer()
        val drawn = (0 until 10 * display).count { pacer.due(1 + it * second / display, fps) }
        val expected = 10 * if (fps == 0) display else fps
        assertTrue("$fps on $display Hz: $drawn", abs(drawn - expected) <= 2)
      }
    }
  }

  @Test
  fun aPressRipplesAndTheSheetSleepsAgainWhenFlat() {
    val host = host()
    var now = host.run(0, 2)
    assertFalse(host.sim.moving)
    host.press(button)
    now = host.run(now, 4)
    host.release()
    assertTrue(host.sim.moving)
    host.run(now, 240)
    assertFalse(host.sim.moving)
    assertTrue(host.sim.height.all { it == 0f })
  }

  @Test
  fun aControlThatLeavesTheScreenFreesTheSheetAndStillRipples() {
    val host = host()
    var now = host.run(0, 1)
    val hold = SheetHold()
    hold.press(host, button)
    // Gone before a single frame: the tap opened another screen.
    hold.leave()
    now = host.run(now, SheetSim.MIN_HOLD_STEPS + 2)
    assertFalse(host.sim.holding)
    assertTrue(host.sim.height.maxOf { abs(it) } > 1f)
    host.run(now, 240)
    assertFalse(host.sim.moving)
  }

  @Test
  fun aSheetThatMayNotAnimateIgnoresPresses() {
    val host = host()
    host.animated = false
    host.press(button)
    assertFalse(host.sim.holding)
  }
}
