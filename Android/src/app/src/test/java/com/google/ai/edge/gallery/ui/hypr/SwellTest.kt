package com.google.ai.edge.gallery.ui.hypr

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SwellTest {
  private val second = 1_000_000_000L

  // A 412 by 915 dp window.
  private val columns = 54
  private val rows = 117

  private fun swell() = Swell().apply { resize(columns, rows, 8f) }

  private fun Swell.heights(): FloatArray =
    FloatArray(columns * rows) {
      at(it % columns, it / columns)
      height
    }

  /**
   * How nearly the field repeats: the highest autocorrelation at any shift of [from] to [to] dp, for
   * a square field of [size] points a side, [step] dp apart.
   */
  private fun repeats(field: FloatArray, size: Int, step: Float, from: Float, to: Float): Double {
    val mean = field.average().toFloat()
    val centred = FloatArray(field.size) { field[it] - mean }
    val variance = centred.sumOf { (it * it).toDouble() } / centred.size
    val reach = (to / step).toInt()
    var highest = 0.0
    // A shift and its opposite give the same value, so half the plane is enough.
    for (dy in 0..reach) for (dx in -reach..reach) {
      val shift = hypot(dx * step, dy * step)
      if (shift <= from || shift >= to) continue
      var sum = 0.0
      var pairs = 0
      for (j in 0 until size - dy) for (i in maxOf(0, -dx) until minOf(size, size - dx)) {
        sum += centred[j * size + i] * centred[(j + dy) * size + i + dx]
        pairs++
      }
      highest = maxOf(highest, sum / pairs / variance)
    }
    return highest
  }

  @Test
  fun theSwellDoesNotRepeatWithinSight() {
    val swell = Swell()
    swell.resize(100, 100, 16f)
    for (time in listOf(3L, 40L, 95L, 4000L)) {
      swell.moveTo(time * second)
      val field =
        FloatArray(100 * 100) {
          swell.at(it % 100, it / 100)
          swell.height
        }
      val found = repeats(field, 100, 16f, 130f, 700f)
      assertTrue("at $time s: $found", found < 0.5)
    }
  }

  /** The swell this one replaced, three plane waves, to show that the measure catches a lattice. */
  @Test
  fun planeWavesWouldFailThatMeasure() {
    val waves = listOf(Triple(190f, 25f, 0.45f), Triple(250f, 140f, 0.33f), Triple(310f, 255f, 0.22f))
    val field =
      FloatArray(100 * 100) {
        val x = (it % 100) * 16f
        val y = (it / 100) * 16f
        waves
          .sumOf { (length, degrees, weight) ->
            val angle = degrees * PI / 180
            weight * sin(2 * PI / length * (cos(angle) * x + sin(angle) * y))
          }
          .toFloat()
      }
    assertTrue(repeats(field, 100, 16f, 130f, 700f) > 0.8)
  }

  @Test
  fun theSwellStaysWithinItsLimitsForTenMinutes() {
    val swell = swell()
    var lowest = 0f
    var highest = 0f
    var furthest = 0f
    var sizes = 0.0
    var dots = 0
    var now = 3 * 86_400 * second // A phone that has been up for days.
    repeat(10 * 60 * 2) {
      now += second / 2
      swell.moveTo(now)
      for (j in 0 until rows step 3) for (i in 0 until columns step 3) {
        swell.at(i, j)
        sizes += SheetTuning.sizeFor(swell.height)
        dots++
        lowest = minOf(lowest, swell.height)
        highest = maxOf(highest, swell.height)
        furthest = maxOf(furthest, hypot(swell.x, swell.y))
      }
    }
    assertTrue("height $lowest to $highest", highest > 0.9f && highest <= 1f)
    assertTrue("height $lowest to $highest", lowest < -0.9f && lowest >= -1f)
    assertTrue("move $furthest", furthest > 0.9f && furthest <= 1.0001f)
    // Dots are about as large on average as they are on a flat sheet.
    assertEquals(0.95, sizes / dots, 0.1)
  }

  @Test
  fun theSwellChangesAboutAsFastAsBefore() {
    val swell = swell()
    swell.moveTo(0)
    var before = swell.heights()
    var total = 0.0
    val frames = 60 * 30
    for (frame in 1..frames) {
      swell.moveTo(frame * second / 30)
      val now = swell.heights()
      for (k in now.indices) total += abs(now[k] - before[k])
      before = now
    }
    val rate = total / (columns * rows) / 60
    // The three waves it replaced averaged 0.37 a second.
    assertEquals(0.37, rate, 0.37 * 0.15)
  }

  @Test
  fun thereIsNoJumpFromOneFrameToTheNext() {
    val swell = swell()
    // The start, a day in, and each time at which one of the noise's time axes wraps.
    val wraps =
      (0 until SheetTuning.LAYER_WEIGHT.size).flatMap { layer ->
        listOf(
            256 * SheetTuning.LAYER_CHANGE_SECONDS[layer],
            256 / abs(SheetTuning.LAYER_DRIFT_X[layer]),
            256 / abs(SheetTuning.LAYER_DRIFT_Y[layer]),
          )
          .filter { it.isFinite() }
          .map { it / SheetTuning.SPEED }
      }
    for (seconds in listOf(0.0, 86_400.0, 30 * 86_400.0) + wraps) {
      var now = (seconds * second).toLong() - second
      swell.moveTo(now)
      var before = swell.heights()
      repeat(60) {
        now += second / 30
        swell.moveTo(now)
        val after = swell.heights()
        for (k in after.indices) {
          val step = abs(after[k] - before[k])
          assertTrue("at $seconds s: $step", step < 0.12f)
        }
        before = after
      }
    }
  }

  @Test
  fun aFrameOfTheSwellIsCheap() {
    val swell = swell()
    repeat(200) { swell.moveTo(it * second / 30) }
    val start = System.nanoTime()
    repeat(300) { swell.moveTo(it * second / 30) }
    val millis = (System.nanoTime() - start) / 300 / 1e6
    println("swell: $millis ms a frame")
    // Loose, so that a busy build machine does not fail it.
    assertTrue("$millis ms", millis < 6.0)
  }
}
