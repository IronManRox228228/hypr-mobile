package com.google.ai.edge.gallery.ui.hypr

import androidx.compose.runtime.snapshots.Snapshot
import androidx.compose.ui.geometry.Rect
import kotlin.math.abs
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import kotlinx.coroutines.yield
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SheetPauseTest {
  private val frame = 1_000_000_000L / 60

  /** Advances [frames] times and returns the swell time passed in each. */
  private fun SwellClock.run(frames: Int, stopping: Boolean): List<Long> =
    List(frames) {
      val before = nanos
      advance(frame, stopping)
      nanos - before
    }

  /** Each frame's step is close to the one before it: the speed never jumps. */
  private fun assertSmooth(steps: List<Long>) {
    for ((a, b) in steps.zipWithNext()) {
      assertTrue("$a then $b", abs(b - a) <= frame / 20)
      assertTrue(b in 0..frame)
    }
  }

  @Test
  fun theClockSlowsStopsAndResumesWithoutAJump() {
    val clock = SwellClock()
    val running = clock.run(30, stopping = false)
    val slowing = clock.run(36, stopping = true)
    assertTrue(clock.stopped)
    val still = clock.run(30, stopping = true)
    val resuming = clock.run(36, stopping = false)
    val after = clock.run(5, stopping = false)

    assertSmooth(running + slowing + still + resuming + after)
    assertTrue(still.all { it == 0L })
    // Over the 600 ms of either ramp the swell covers half as much as at full speed.
    assertEquals(300e6, slowing.sum().toDouble(), 5e6)
    assertEquals(300e6, resuming.sum().toDouble(), 5e6)
    assertEquals(frame, after.last())
  }

  @Test
  fun theClockTurnsAroundHalfWayEitherWay() {
    val clock = SwellClock()
    val steps =
      clock.run(20, stopping = true) +
        clock.run(10, stopping = false) +
        clock.run(8, stopping = true) +
        clock.run(40, stopping = false)

    assertSmooth(steps)
    assertFalse(clock.stopped)
    assertEquals(frame, steps.last())
  }

  private var generating = false
  private val host = SheetHost(mayMove = { !generating }).apply { resize(412, 915, 1f) }
  private var now = 0L

  private fun run(frames: Int) = repeat(frames) {
    now += frame
    host.tick(now)
  }

  @Test
  fun aRippleSettlesWhileTheSwellStops() {
    run(2)
    host.press(Rect(16f, 150f, 150f, 280f))
    run(10)
    host.release()
    run(3)
    generating = true
    run(1)
    assertFalse(host.paused)
    assertTrue(host.sim.height.any { it != 0f })

    run(37)

    assertTrue(host.paused)
    assertTrue(host.sim.height.all { it == 0f })
  }

  @Test
  fun noFramesAreAskedForWhilePaused() = runBlocking {
    var asked = 0
    generating = true
    val loop = launch {
      host.animate(FramePacer()) { tick ->
        yield()
        asked++
        now += frame
        tick(now)
      }
    }
    withTimeout(5_000) { while (!host.paused) yield() }
    repeat(5) { yield() }
    val frames = asked
    val drawn = host.redraws
    repeat(100) { yield() }
    assertEquals(frames, asked)
    assertEquals(drawn, host.redraws)

    host.setPanel("reply", Rect(16f, 150f, 300f, 280f))
    Snapshot.sendApplyNotifications()
    withTimeout(5_000) { while (host.redraws == drawn) delay(5) }

    assertEquals(drawn + 1, host.redraws)
    assertEquals(frames, asked)
    loop.cancelAndJoin()
  }
}
