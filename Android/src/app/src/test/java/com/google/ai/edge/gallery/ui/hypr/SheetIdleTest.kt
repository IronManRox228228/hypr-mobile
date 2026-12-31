package com.google.ai.edge.gallery.ui.hypr

import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import kotlinx.coroutines.yield
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SheetIdleTest {
  private val frame = 1_000_000_000L / 60
  private val start = 5_000_000_000L
  private val host = SheetHost(mayMove = { true }).apply { resize(412, 915, 1f) }
  private var now = start

  private fun runTo(time: Long) {
    while (now + frame <= time) {
      now += frame
      host.tick(now)
    }
  }

  @Test
  fun theSheetRestsThirtySecondsAfterTheLastTouch() {
    host.touch(now)
    runTo(start + 29_900_000_000L)
    assertFalse(host.idle)
    runTo(start + 30_100_000_000L)
    assertTrue(host.idle)
    // Still easing to a stop.
    assertFalse(host.paused)
    runTo(start + 30_700_000_000L)
    assertTrue(host.paused)
  }

  @Test
  fun aTouchStartsTheThirtySecondsAgainAndWakesARestingSheet() {
    host.touch(now)
    runTo(start + 20_000_000_000L)
    val wake = host.wake
    host.touch(now)
    // Nothing to wake.
    assertEquals(wake, host.wake)
    runTo(start + 45_000_000_000L)
    assertFalse(host.idle)
    runTo(start + 55_000_000_000L)
    assertTrue(host.paused)

    host.touch(now)

    assertFalse(host.idle)
    assertFalse(host.paused)
    assertEquals(wake + 1, host.wake)
    runTo(now + 1_000_000_000L)
    assertFalse(host.paused)
  }

  @Test
  fun aRestingSheetAsksForNoFrames() = runBlocking {
    var asked = 0
    host.touch(now)
    val loop = launch {
      host.animate(FramePacer()) { tick ->
        yield()
        asked++
        now += 100_000_000L
        tick(now)
      }
    }
    withTimeout(5_000) { while (!host.paused) yield() }
    repeat(5) { yield() }
    val frames = asked
    repeat(100) { yield() }
    assertEquals(frames, asked)
    // Thirty seconds of frames a tenth of a second apart, and the stop.
    assertTrue("$frames", frames in 300..320)
    loop.cancelAndJoin()
  }
}
