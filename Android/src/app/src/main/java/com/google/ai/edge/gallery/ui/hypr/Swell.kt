package com.google.ai.edge.gallery.ui.hypr

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/** How the dot sheet breathes and how fast it is drawn. Everything meant for tuning is here. */
object SheetTuning {
  /** The furthest the swell moves a dot, in dp. */
  const val MOVE_DP = 3f
  /** The size of a dot the swell has not changed, in dp. */
  const val REST_SIZE_DP = 0.9f
  /** The size of a dot when the sheet does not animate. */
  const val STILL_SIZE_DP = 0.85f
  /** The smallest and largest dot: the trough and the crest of the swell. */
  const val MIN_SIZE_DP = 0.4f
  const val MAX_SIZE_DP = 2.0f

  /**
   * The size of a dot under a swell of height [h], from -1 to 1. A curve through the three sizes
   * above, so that crests can grow further than troughs shrink while the average stays near rest.
   */
  fun sizeFor(h: Float): Float {
    val half = (MAX_SIZE_DP - MIN_SIZE_DP) / 2f
    val bend = (MAX_SIZE_DP + MIN_SIZE_DP) / 2f - REST_SIZE_DP
    return REST_SIZE_DP + h * (half + bend * h)
  }

  // One entry per travelling wave. The periods share no short common multiple, so the pattern does
  // not visibly repeat.
  val WAVELENGTH_DP = floatArrayOf(190f, 250f, 310f)
  val PERIOD_SECONDS = floatArrayOf(5.3f, 7.1f, 8.9f)
  val DIRECTION_DEGREES = floatArrayOf(25f, 140f, 255f)
  /** The waves' shares of the swell. They add up to 1. */
  val WEIGHT = floatArrayOf(0.45f, 0.33f, 0.22f)

  const val BREATHING_FPS = 30
  const val GENERATING_FPS = 20

  /** How fast the dots follow a change in the screen's panels: about 300 ms to settle. */
  const val PUSH_EASE_SECONDS = 0.08f
}

/**
 * The slow swell: a few long plane waves travelling over the grid. A wave at column i and row j is
 * sin(a_i + b_j), so a frame needs one sine and cosine per column, not one per dot. Nothing is
 * allocated after [resize].
 */
class Swell {
  private val waves = SheetTuning.WEIGHT.size
  private var columns = 0
  private var rows = 0
  private var columnSin = FloatArray(0)
  private var columnCos = FloatArray(0)
  private var rowSin = FloatArray(0)
  private var rowCos = FloatArray(0)
  private var spacing = 0f
  private val directionX = FloatArray(waves)
  private val directionY = FloatArray(waves)

  /** The results of [at]: the height, and the displacement, each within -1..1. */
  var height = 0f
    private set

  var x = 0f
    private set

  var y = 0f
    private set

  fun resize(columns: Int, rows: Int, spacingDp: Float) {
    this.columns = columns
    this.rows = rows
    spacing = spacingDp
    columnSin = FloatArray(columns * waves)
    columnCos = FloatArray(columns * waves)
    rowSin = FloatArray(rows * waves)
    rowCos = FloatArray(rows * waves)
    for (w in 0 until waves) {
      val angle = SheetTuning.DIRECTION_DEGREES[w] * (PI.toFloat() / 180f)
      directionX[w] = cos(angle)
      directionY[w] = sin(angle)
      val k = 2f * PI.toFloat() / SheetTuning.WAVELENGTH_DP[w]
      for (j in 0 until rows) {
        val b = k * directionY[w] * j * spacing
        rowSin[j * waves + w] = sin(b)
        rowCos[j * waves + w] = cos(b)
      }
    }
  }

  /** Moves the swell to [nanos]. The phase comes from the time itself, so it cannot drift. */
  fun moveTo(nanos: Long) {
    for (w in 0 until waves) {
      val period = (SheetTuning.PERIOD_SECONDS[w] * 1e9).toLong()
      val phase = (2.0 * PI * ((nanos % period).toDouble() / period)).toFloat()
      val k = 2f * PI.toFloat() / SheetTuning.WAVELENGTH_DP[w]
      for (i in 0 until columns) {
        val a = k * directionX[w] * i * spacing - phase
        columnSin[i * waves + w] = sin(a)
        columnCos[i * waves + w] = cos(a)
      }
    }
  }

  fun at(i: Int, j: Int) {
    var h = 0f
    var dx = 0f
    var dy = 0f
    for (w in 0 until waves) {
      val sa = columnSin[i * waves + w]
      val ca = columnCos[i * waves + w]
      val sb = rowSin[j * waves + w]
      val cb = rowCos[j * waves + w]
      val weight = SheetTuning.WEIGHT[w]
      h += weight * (sa * cb + ca * sb)
      val slope = weight * (ca * cb - sa * sb)
      dx += slope * directionX[w]
      dy += slope * directionY[w]
    }
    height = h
    x = dx
    y = dy
  }
}
