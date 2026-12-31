package com.google.ai.edge.gallery.ui.hypr

import kotlin.math.floor
import kotlin.math.roundToInt

/** The colours of the home screen's dots: Google's four and the blends between each two. */
object DotPalette {
  /** How much of the full colour a dot gets. */
  const val STRENGTH = 0.72f

  /** Blue, green, red, yellow. */
  private val SOURCE = intArrayOf(0x4285F4, 0x34A853, 0xEA4335, 0xFBBC05)

  /** The blends between two colours are in quarters. */
  private const val QUARTERS = 4

  /** The four colours, then three blends for each of the six pairs, as ARGB. */
  val colours: IntArray =
    IntArray(SOURCE.size + 6 * (QUARTERS - 1)).also { colours ->
      for (c in SOURCE.indices) colours[c] = blend(SOURCE[c], SOURCE[c], 0f)
      for (a in SOURCE.indices) for (b in a + 1 until SOURCE.size) {
        for (q in 1 until QUARTERS) {
          colours[blended(a, b, q)] = blend(SOURCE[a], SOURCE[b], q.toFloat() / QUARTERS)
        }
      }
    }

  /** Where in [colours] the blend of [a] and [b] is, [quarters] of the way from [a], the lower. */
  fun blended(a: Int, b: Int, quarters: Int): Int {
    // The pairs in order: 01 02 03 12 13 23.
    val pair = if (a == 0) b - 1 else a + b
    return 4 + pair * (QUARTERS - 1) + quarters - 1
  }

  private fun blend(from: Int, to: Int, part: Float): Int {
    var out = 0xFF shl 24
    for (shift in intArrayOf(16, 8, 0)) {
      val a = (from shr shift) and 255
      val b = (to shr shift) and 255
      out = out or (((a + (b - a) * part) * STRENGTH).roundToInt() shl shift)
    }
    return out
  }

  /** What a dot is drawn in: the [index]ed colour on a coloured screen, grey on any other. */
  fun dot(coloured: Boolean, index: Int): Int =
    if (coloured) colours[index] else SheetTuning.DOT_COLOR
}

/**
 * Which colour each dot of the home screen has. Each of the four colours has its own slow noise, and
 * a dot takes the strongest, blending with the next where the two are close. That makes soft patches
 * that drift, change shape and give way to each other. The noise is evaluated at every
 * [COARSE]th row and column and filled in between. Nothing is allocated after [resize].
 */
class ColourField {
  private val noise = Swell()
  private var spacingDp = 0f
  private var coarseColumns = 0
  private var coarseRows = 0
  private var coarse = FloatArray(0)
  private var time = -1L

  fun resize(columns: Int, rows: Int, spacingDp: Float) {
    this.spacingDp = spacingDp
    coarseColumns = columns / COARSE + 2
    coarseRows = rows / COARSE + 2
    coarse = FloatArray(coarseColumns * coarseRows * COLOURS)
    time = -1L
  }

  /** Moves the patches to [nanos] on the swell's clock. Does nothing if they are there already. */
  fun moveTo(nanos: Long) {
    if (nanos == time) return
    time = nanos
    val seconds = nanos / 1e9
    val step = COARSE * spacingDp / PATCH_DP
    for (c in 0 until COLOURS) {
      val atX = 0.37 + c * 11.3 + seconds * DRIFT_X[c]
      val atY = 0.71 + c * 23.9 + seconds * DRIFT_Y[c]
      val atZ = 0.53 + c * 0.29 + seconds / CHANGE_SECONDS
      val cellX = floor(atX)
      val cellY = floor(atY)
      val cellZ = floor(atZ)
      val partX = (atX - cellX).toFloat()
      val partY = (atY - cellY).toFloat()
      val partZ = (atZ - cellZ).toFloat()
      val x = (cellX.toLong() and 255L).toInt()
      val y = (cellY.toLong() and 255L).toInt()
      val z = (cellZ.toLong() and 255L).toInt()
      var k = c
      for (j in 0 until coarseRows) for (i in 0 until coarseColumns) {
        coarse[k] = noise.noise(partX + i * step, partY + j * step, partZ, x, y, z)
        k += COLOURS
      }
    }
  }

  /** The colour of the dot in column [i] and row [j], as an index into [DotPalette.colours]. */
  fun at(i: Int, j: Int): Int {
    val left = i / COARSE
    val top = j / COARSE
    val fx = (i - left * COARSE) / COARSE.toFloat()
    val fy = (j - top * COARSE) / COARSE.toFloat()
    val k = (top * coarseColumns + left) * COLOURS
    val below = k + coarseColumns * COLOURS
    var first = 0
    var second = 0
    var most = -10f
    var next = -10f
    for (c in 0 until COLOURS) {
      val upper = coarse[k + c] + (coarse[k + COLOURS + c] - coarse[k + c]) * fx
      val lower = coarse[below + c] + (coarse[below + COLOURS + c] - coarse[below + c]) * fx
      val value = upper + (lower - upper) * fy
      if (value > most) {
        next = most
        second = first
        most = value
        first = c
      } else if (value > next) {
        next = value
        second = c
      }
    }
    // Half of each where they are equal, and all of the stronger one once they are BLEND apart.
    val share = 0.5f * (1f - (most - next) / BLEND)
    val quarters = (share * 4f).roundToInt()
    if (quarters <= 0) return first
    return if (first < second) DotPalette.blended(first, second, quarters)
    else DotPalette.blended(second, first, 4 - quarters)
  }

  private companion object {
    const val COLOURS = 4
    const val COARSE = 4
    /** The size of a cell of the noise, which is about that of a patch. */
    const val PATCH_DP = 190f
    /** How close two colours' noises are where they blend. */
    const val BLEND = 0.22f
    /** How long a patch takes to give way to another colour. */
    const val CHANGE_SECONDS = 13.0
    /** How fast each colour's patches drift, in cells a second. */
    val DRIFT_X = doubleArrayOf(0.045, -0.035, 0.02, -0.025)
    val DRIFT_Y = doubleArrayOf(0.02, 0.03, -0.045, -0.035)
  }
}
