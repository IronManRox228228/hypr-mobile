package com.google.ai.edge.gallery.ui.hypr

import kotlin.math.abs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SheetSimTest {
  // A 412 by 915 dp screen on an 8 dp grid.
  private fun sim() = SheetSim().apply { resize(54, 117) }

  private fun SheetSim.pressButton() = press(3f, 20f, 20f, 36f)

  private fun SheetSim.stepsToRest(): Int {
    var steps = 0
    while (moving && steps < 1000) {
      step()
      steps++
    }
    return steps
  }

  private fun SheetSim.peak() = height.maxOf { abs(it) }

  @Test
  fun settlesWithinThreeSecondsOfRelease() {
    for (held in listOf(0, 8, 30, 600)) {
      val sim = sim()
      sim.pressButton()
      repeat(held) { sim.step() }
      sim.release()
      val steps = sim.stepsToRest()
      // Below the backstop, so the damping did the settling.
      assertTrue("held $held: $steps steps", steps < SheetSim.MAX_FREE_STEPS)
      assertTrue(SheetSim.MAX_FREE_STEPS <= 3 * SheetSim.STEPS_PER_SECOND)
      assertEquals(0f, sim.peak(), 0f)
    }
  }

  @Test
  fun aQuickTapStillMovesTheSheet() {
    val sim = sim()
    sim.pressButton()
    sim.release()
    repeat(SheetSim.MIN_HOLD_STEPS) { sim.step() }
    assertFalse(sim.holding)
    assertTrue(sim.peak() > 0.5f)
  }

  @Test
  fun staysBoundedUnderRapidRepeatedPresses() {
    val sim = sim()
    var peak = 0f
    repeat(2000) { n ->
      sim.pressButton()
      repeat(1 + n % 7) { sim.step() }
      sim.release()
      sim.step()
      peak = maxOf(peak, sim.peak())
    }
    assertTrue("peak $peak", peak.isFinite() && peak < SheetSim.LIMIT)
    sim.release()
    assertTrue(sim.stepsToRest() < 3 * SheetSim.STEPS_PER_SECOND)
  }

  @Test
  fun aHeldPressStopsDrawingAndCancelFreesIt() {
    val sim = sim()
    sim.pressButton()
    assertTrue(sim.stepsToRest() < 3 * SheetSim.STEPS_PER_SECOND)
    assertTrue(sim.holding)
    assertTrue(sim.peak() > 1f)
    sim.cancel()
    assertFalse(sim.holding)
    assertTrue(sim.moving)
    assertTrue(sim.stepsToRest() < 3 * SheetSim.STEPS_PER_SECOND)
    assertEquals(0f, sim.peak(), 0f)
  }

  @Test
  fun drawingBetweenStepsInterpolates() {
    val sim = sim()
    sim.pressButton()
    sim.step()
    sim.step()
    val k = 28 * sim.columns + 10
    val before = sim.heightAt(k, 0f)
    val after = sim.heightAt(k, 1f)
    assertEquals(sim.height[k], after, 0f)
    assertTrue(before != after)
    assertEquals((before + after) / 2, sim.heightAt(k, 0.5f), 0.0001f)
  }

  @Test
  fun aPressOutsideTheGridDoesNotFail() {
    val sim = sim()
    sim.press(-50f, -50f, 500f, 500f)
    sim.step()
    sim.release()
    assertTrue(sim.stepsToRest() < 1000)
  }
}
