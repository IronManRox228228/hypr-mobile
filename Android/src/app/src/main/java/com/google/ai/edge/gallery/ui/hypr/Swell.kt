package com.google.ai.edge.gallery.ui.hypr

import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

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

  // The swell is smooth noise in two layers, which unlike a sum of waves does not repeat within
  // sight. One entry per layer in each list.
  val LAYER_SCALE_DP = floatArrayOf(170f, 105f)
  /** Each layer is turned, so that the noise's own axes never line up with the rows of dots. */
  val LAYER_ANGLE = floatArrayOf(0.61f, 1.17f)
  val LAYER_WEIGHT = floatArrayOf(0.7f, 0.3f)
  /** How fast each layer drifts across and down, in noise cells a second, before [SPEED]. */
  val LAYER_DRIFT_X = doubleArrayOf(-0.11, 0.0)
  val LAYER_DRIFT_Y = doubleArrayOf(0.0, 0.13)
  /** How long each layer takes to change its shape, in seconds, before [SPEED]. */
  val LAYER_CHANGE_SECONDS = doubleArrayOf(5.5, 4.3)
  /** Multiplies every rate of change. */
  const val SPEED = 1.6
  /** How sharply the noise is pushed towards the crests and troughs. */
  const val CONTRAST = 3.2f
  /** A slope of 1 in height per this many dp moves a dot by [MOVE_DP]. Steeper moves no further. */
  const val SLOPE_DP = 30f

  const val DOT_COLOR = 0xFF3E3F45.toInt()

  const val BREATHING_FPS = 30
  /** How long the swell takes to stop when a reply starts, and to get back up to speed. */
  const val RAMP_NANOS = 600_000_000L
  /** With no touch for this long, the sheet comes to rest. */
  const val IDLE_NANOS = 30_000_000_000L
  /** While the swell is stopped, the least time between redraws that follow the panels. */
  const val STILL_REDRAW_MILLIS = 100L

  /** How fast the dots follow a change in the screen's panels: about 300 ms to settle. */
  const val PUSH_EASE_SECONDS = 0.08f
}

/**
 * The slow swell: smooth gradient noise (Perlin's) over the two directions of the screen and time.
 * A frame evaluates it at every second row and column, twice per point, and fills in between with a
 * cubic curve: the noise is far smoother than that. Dots move along the slope, taken from their
 * neighbours' heights. Nothing is allocated after [resize].
 */
class Swell {
  private val layers = SheetTuning.LAYER_WEIGHT.size
  private var columns = 0
  private var rows = 0
  private var spacing = 0f
  private var heights = FloatArray(0)

  // The noise is evaluated on a coarse grid: every second point, and one more beyond each edge.
  private var coarseColumns = 0
  private var coarseRows = 0
  private var coarse = FloatArray(0)
  /** The coarse rows, already filled in across. */
  private var across = FloatArray(0)

  // Where each column and row lies in each layer's noise. A point is the sum of both.
  private var columnX = FloatArray(0)
  private var columnY = FloatArray(0)
  private var rowX = FloatArray(0)
  private var rowY = FloatArray(0)

  /** The results of [at]: the height within -1..1, and a displacement no longer than 1. */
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
    heights = FloatArray(columns * rows)
    coarseColumns = columns / 2 + 3
    coarseRows = rows / 2 + 3
    coarse = FloatArray(coarseColumns * coarseRows)
    across = FloatArray(columns * coarseRows)
    columnX = FloatArray(coarseColumns * layers)
    columnY = FloatArray(coarseColumns * layers)
    rowX = FloatArray(coarseRows * layers)
    rowY = FloatArray(coarseRows * layers)
    for (l in 0 until layers) {
      val scale = spacingDp / SheetTuning.LAYER_SCALE_DP[l]
      val c = cos(SheetTuning.LAYER_ANGLE[l]) * scale
      val s = sin(SheetTuning.LAYER_ANGLE[l]) * scale
      for (i in 0 until coarseColumns) {
        columnX[i * layers + l] = (i - 1) * 2 * c
        columnY[i * layers + l] = (i - 1) * 2 * s
      }
      for (j in 0 until coarseRows) {
        rowX[j * layers + l] = -(j - 1) * 2 * s
        rowY[j * layers + l] = (j - 1) * 2 * c
      }
    }
  }

  /**
   * Moves the swell to [nanos]. Time stays in double precision until it is split into a lattice cell
   * and a place within it, so the swell is as smooth after days as at the start. The noise repeats
   * every 256 cells, and time wraps only there.
   */
  fun moveTo(nanos: Long) {
    val seconds = nanos / 1e9 * SheetTuning.SPEED
    coarse.fill(0f)
    for (l in 0 until layers) {
      // The offsets keep the start away from the lattice points, where the noise is zero.
      val atX = OFFSET_X[l] + seconds * SheetTuning.LAYER_DRIFT_X[l]
      val atY = OFFSET_Y[l] + seconds * SheetTuning.LAYER_DRIFT_Y[l]
      val atZ = OFFSET_Z[l] + seconds / SheetTuning.LAYER_CHANGE_SECONDS[l]
      val cellX = floor(atX)
      val cellY = floor(atY)
      val cellZ = floor(atZ)
      val partX = (atX - cellX).toFloat()
      val partY = (atY - cellY).toFloat()
      val partZ = (atZ - cellZ).toFloat()
      val firstX = (cellX.toLong() and 255L).toInt()
      val firstY = (cellY.toLong() and 255L).toInt()
      val z = (cellZ.toLong() and 255L).toInt()
      val weight = SheetTuning.LAYER_WEIGHT[l]
      var k = 0
      for (j in 0 until coarseRows) {
        val rx = rowX[j * layers + l] + partX
        val ry = rowY[j * layers + l] + partY
        for (i in 0 until coarseColumns) {
          coarse[k++] +=
            weight *
              noise(columnX[i * layers + l] + rx, columnY[i * layers + l] + ry, partZ, firstX, firstY, z)
        }
      }
    }
    fillIn()
  }

  /** Spreads the coarse grid over the fine one, along the rows and then down the columns. */
  private fun fillIn() {
    for (j in 0 until coarseRows) {
      val from = j * coarseColumns
      val to = j * columns
      for (i in 0 until columns) {
        val at = from + i / 2 + 1
        across[to + i] =
          if (i % 2 == 0) coarse[at]
          else halfway(coarse[at - 1], coarse[at], coarse[at + 1], coarse[at + 2])
      }
    }
    var k = 0
    for (j in 0 until rows) {
      val at = (j / 2 + 1) * columns
      for (i in 0 until columns) {
        val sum =
          if (j % 2 == 0) across[at + i]
          else
            halfway(
              across[at - columns + i],
              across[at + i],
              across[at + columns + i],
              across[at + 2 * columns + i],
            )
        heights[k++] = sharpen(SheetTuning.CONTRAST * sum)
      }
    }
  }

  /** tanh from a table: the function itself is most of a frame's cost otherwise. */
  private fun sharpen(value: Float): Float {
    val at = ((value + CURVE_REACH) * CURVE_STEPS_PER_UNIT).coerceIn(0f, CURVE.size - 2f)
    val index = at.toInt()
    return CURVE[index] + (CURVE[index + 1] - CURVE[index]) * (at - index)
  }

  /** The value halfway between [b] and [c] on the Catmull-Rom curve through all four. */
  private fun halfway(a: Float, b: Float, c: Float, d: Float) = (9f * (b + c) - a - d) / 16f

  fun at(i: Int, j: Int) {
    val k = j * columns + i
    height = heights[k]
    val scale = SheetTuning.SLOPE_DP / (2f * spacing)
    var dx = (heights[if (i < columns - 1) k + 1 else k] - heights[if (i > 0) k - 1 else k]) * scale
    var dy =
      (heights[if (j < rows - 1) k + columns else k] - heights[if (j > 0) k - columns else k]) * scale
    val length = dx * dx + dy * dy
    if (length > 1f) {
      val shorten = 1f / sqrt(length)
      dx *= shorten
      dy *= shorten
    }
    x = dx
    y = dy
  }

  /**
   * Gradient noise at ([x], [y], [z]) past the cell ([cellX], [cellY], [cellZ]). [x] and [y] may
   * reach beyond the cell; [z] lies within it.
   */
  private fun noise(x: Float, y: Float, z: Float, cellX: Int, cellY: Int, cellZ: Int): Float {
    var wholeX = x.toInt()
    if (x < wholeX) wholeX--
    var wholeY = y.toInt()
    if (y < wholeY) wholeY--
    val fx = x - wholeX
    val fy = y - wholeY
    val i = (cellX + wholeX) and 255
    val j = (cellY + wholeY) and 255
    val a = PERM[i] + j
    val b = PERM[i + 1] + j
    val aa = PERM[a] + cellZ
    val ab = PERM[a + 1] + cellZ
    val ba = PERM[b] + cellZ
    val bb = PERM[b + 1] + cellZ
    val u = fade(fx)
    val v = fade(fy)
    val w = fade(z)
    val near =
      mix(
        mix(gradient(PERM[aa], fx, fy, z), gradient(PERM[ba], fx - 1, fy, z), u),
        mix(gradient(PERM[ab], fx, fy - 1, z), gradient(PERM[bb], fx - 1, fy - 1, z), u),
        v,
      )
    val far =
      mix(
        mix(gradient(PERM[aa + 1], fx, fy, z - 1), gradient(PERM[ba + 1], fx - 1, fy, z - 1), u),
        mix(
          gradient(PERM[ab + 1], fx, fy - 1, z - 1),
          gradient(PERM[bb + 1], fx - 1, fy - 1, z - 1),
          u,
        ),
        v,
      )
    return mix(near, far, w)
  }

  private fun fade(t: Float) = t * t * t * (t * (t * 6f - 15f) + 10f)

  private fun mix(a: Float, b: Float, t: Float) = a + (b - a) * t

  /** The dot product with one of the twelve directions to the edges of a cube. */
  private fun gradient(hash: Int, x: Float, y: Float, z: Float): Float =
    when (hash % 12) {
      0 -> x + y
      1 -> -x + y
      2 -> x - y
      3 -> -x - y
      4 -> x + z
      5 -> -x + z
      6 -> x - z
      7 -> -x - z
      8 -> y + z
      9 -> -y + z
      10 -> y - z
      else -> -y - z
    }

  private companion object {
    const val CURVE_REACH = 5f
    const val CURVE_STEPS_PER_UNIT = 100f
    val CURVE = FloatArray(1001) { tanh(it / CURVE_STEPS_PER_UNIT - CURVE_REACH) }

    val OFFSET_X = doubleArrayOf(0.37, 31.7)
    val OFFSET_Y = doubleArrayOf(0.71, 0.29)
    val OFFSET_Z = doubleArrayOf(0.53, 9.2)

    /** A shuffle of 0..255, twice over so that sums of two entries need no wrapping. */
    val PERM = IntArray(512).also { perm ->
      val order = IntArray(256) { it }
      val random = java.util.Random(7)
      for (i in 255 downTo 1) {
        val other = random.nextInt(i + 1)
        val held = order[i]
        order[i] = order[other]
        order[other] = held
      }
      for (i in perm.indices) perm[i] = order[i and 255]
    }
  }
}
