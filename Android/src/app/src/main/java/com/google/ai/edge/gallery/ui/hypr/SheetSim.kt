package com.google.ai.edge.gallery.ui.hypr

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor

/**
 * The dot sheet's physics: a height and a speed per grid point, stepped 60 times a second with the
 * wave equation. A held control pulls the points under it down; releasing frees them. Plain Kotlin,
 * so that it can be tested on the JVM. Nothing is allocated after [resize].
 *
 * The grid has one point of margin on every side, which stays at rest.
 */
class SheetSim {
  var columns = 0
    private set

  var rows = 0
    private set

  var height = FloatArray(0)
    private set

  private var speed = FloatArray(0)
  private var previous = FloatArray(0)
  private var left = 0
  private var top = 0
  private var right = -1
  private var bottom = -1
  private var heldSteps = 0
  private var freeSteps = 0
  private var releasing = false

  var holding = false
    private set

  /** False once another step would change nothing that can be seen. */
  var moving = false
    private set

  fun resize(columns: Int, rows: Int) {
    if (columns == this.columns && rows == this.rows) return
    this.columns = columns
    this.rows = rows
    height = FloatArray(columns * rows)
    speed = FloatArray(columns * rows)
    previous = FloatArray(columns * rows)
    reset()
  }

  fun reset() {
    height.fill(0f)
    speed.fill(0f)
    previous.fill(0f)
    holding = false
    releasing = false
    moving = false
  }

  /** Holds the points under the rectangle down. The arguments are in grid units. */
  fun press(l: Float, t: Float, r: Float, b: Float) {
    left = floor(l).toInt().coerceAtLeast(1)
    top = floor(t).toInt().coerceAtLeast(1)
    right = ceil(r).toInt().coerceAtMost(columns - 2)
    bottom = ceil(b).toInt().coerceAtMost(rows - 2)
    holding = true
    releasing = false
    heldSteps = 0
    moving = true
  }

  /** A tap is held for a few steps, or a quick one would not move the sheet at all. */
  fun release() {
    if (!holding) return
    releasing = true
    moving = true
    if (heldSteps >= MIN_HOLD_STEPS) free()
  }

  /** A press taken over by scrolling: let go at once. */
  fun cancel() {
    if (holding) free()
  }

  /** Scales the whole sheet's motion by [part], to flatten it over a few frames. */
  fun damp(part: Float) {
    for (k in height.indices) {
      height[k] *= part
      speed[k] *= part
      previous[k] *= part
    }
  }

  private fun free() {
    holding = false
    releasing = false
    freeSteps = 0
    moving = true
  }

  /**
   * The height at point [k], [alpha] of the way from the step before last to the last one, for a
   * display that draws between steps.
   */
  fun heightAt(k: Int, alpha: Float): Float = previous[k] + (height[k] - previous[k]) * alpha

  fun step() {
    if (!moving) return
    height.copyInto(previous)
    val w = columns
    val h = height
    val v = speed
    if (holding) {
      for (j in top..bottom) for (i in left..right) {
        val k = j * w + i
        v[k] += (-DEPTH - h[k]) * PULL
      }
    }
    for (j in 1 until rows - 1) for (i in 1 until w - 1) {
      val k = j * w + i
      v[k] =
        (v[k] + TENSION * (h[k - 1] + h[k + 1] + h[k - w] + h[k + w] - 4 * h[k]) - SPRING * h[k]) *
          DAMPING
    }
    var height = 0f
    var speed = 0f
    for (k in h.indices) {
      h[k] = (h[k] + v[k]).coerceIn(-LIMIT, LIMIT)
      v[k] = v[k].coerceIn(-LIMIT, LIMIT)
      height = maxOf(height, abs(h[k]))
      speed = maxOf(speed, abs(v[k]))
    }
    if (holding) {
      heldSteps++
      if (releasing && heldSteps >= MIN_HOLD_STEPS) free()
      else if (!releasing && speed < STILL) moving = false // Settled under the finger.
    } else {
      freeSteps++
      if (height + speed < STILL || freeSteps >= MAX_FREE_STEPS) reset()
    }
  }

  companion object {
    const val STEPS_PER_SECOND = 60
    const val MIN_HOLD_STEPS = 8
    /** A backstop just under 3 seconds. The damping settles the sheet well before it. */
    const val MAX_FREE_STEPS = 175
    const val DEPTH = 5.1f
    const val PULL = 0.16f
    const val TENSION = 0.45f
    const val SPRING = 0.004f
    /** The mockup uses 0.978, which takes far longer than 3 seconds to settle. */
    const val DAMPING = 0.93f
    const val LIMIT = 12f
    const val STILL = 0.012f
  }
}
