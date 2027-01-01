package com.google.ai.edge.gallery.ui.hypr

import com.google.ai.edge.gallery.data.BuiltInTaskId
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * The scraps of Edge Gallery's coloured wrap still stuck to a home card. Plain Kotlin, in dp from
 * the card's top left corner. The same seed and card always give the same scraps, whatever the
 * card's size, on every app version: java.util.Random's sequence is fixed by its specification.
 */
object Vinyl {
  /** Edge Gallery's dark theme task colours, in the order it gave them out by task index. */
  val COLOURS =
    intArrayOf(0xFF669DF6.toInt(), 0xFF41A15F.toInt(), 0xFFCAA12A.toInt(), 0xFFE25F57.toInt())

  /**
   * Cards whose colour does not follow their place. Decision Lab is red in the released Edge
   * Gallery, which has one demo more ahead of it than this app.
   */
  private val FIXED_COLOURS = mapOf(BuiltInTaskId.DECISION_LAB to 3)

  /** Which of [COLOURS] the card of the task [taskId], at [taskIndex] in its list, has. */
  fun colourIndex(taskId: String, taskIndex: Int): Int =
    FIXED_COLOURS[taskId] ?: (taskIndex.coerceAtLeast(0) % COLOURS.size)

  /** How deep a torn strip goes at most. */
  const val MAX_DEPTH = 8f
  /** Nothing of a scrap is further than this from the card's edge. The content starts further in. */
  const val REACH = 13.5f
  /** How far scraps stay from where a cut corner starts. */
  private const val MARGIN = 4f
  private const val SAMPLES = 46

  /** A scrap. All lists hold x and y in turn. */
  class Scrap(
    /** The closed outline of the strip. */
    val outline: FloatArray,
    /** Its torn side. */
    val torn: FloatArray,
    /** Tiny closed pieces beside it. */
    val flakes: List<FloatArray>,
    /** The point of the card's edge that the coloured dots gather around. */
    val spotX: Float,
    val spotY: Float,
  )

  private enum class Place(val edges: Int) {
    TOP(1),
    RIGHT(2),
    BOTTOM(4),
    LEFT(8),
    TOP_RIGHT(1 or 2),
    BOTTOM_LEFT(4 or 8),
  }

  /** A spot on a screen's edge that dots of one of [COLOURS] gather around. */
  data class ScreenSpot(val colour: Int, val x: Float, val y: Float)

  /**
   * The spots of the screen [id], [width] by [height]: two on each edge, each colour twice. They
   * are on the edges only, so that the middle, where text is read, stays grey.
   */
  fun screenSpots(seed: Long, id: String, width: Float, height: Float): List<ScreenSpot> {
    val random = random(seed, "screen:$id")
    val colours = IntArray(8) { it % COLOURS.size }
    for (i in colours.lastIndex downTo 1) {
      val j = random.nextInt(i + 1)
      colours[i] = colours[j].also { colours[j] = colours[i] }
    }
    // One in each half of an edge, clear of the corners.
    fun first() = random.between(0.12f, 0.42f)
    fun second() = random.between(0.58f, 0.88f)
    val places =
      listOf(
        0f to height * first(),
        0f to height * second(),
        width to height * first(),
        width to height * second(),
        width * first() to 0f,
        width * second() to 0f,
        width * first() to height,
        width * second() to height,
      )
    return places.mapIndexed { i, (x, y) -> ScreenSpot(colours[i], x, y) }
  }

  private fun random(seed: Long, id: String): java.util.Random {
    var mixed = seed
    for (ch in id) mixed = mixed * 1_000_003L + ch.code
    // Seeds that are close give first numbers that are close, so the bits are spread first.
    mixed = (mixed xor (mixed ushr 33)) * -0xae502812aa7333L
    return java.util.Random(mixed xor (mixed ushr 29))
  }

  private fun java.util.Random.between(from: Float, to: Float) = from + (to - from) * nextFloat()

  /** One or two scraps for the card [id], [width] by [height], whose two corners are [cut]. */
  fun scraps(seed: Long, id: String, width: Float, height: Float, cut: Float): List<Scrap> {
    val random = random(seed, id)
    val first = Place.entries[random.nextInt(Place.entries.size)]
    val two = random.nextFloat() < 0.65f
    val others = Place.entries.filter { it.edges and first.edges == 0 }
    val second = others[random.nextInt(others.size)]
    return (if (two) listOf(first, second) else listOf(first)).map {
      scrap(random, it, width, height, cut)
    }
  }

  /** The depth of a tear along its length, 0 to 1: a few big steps, fine nicks, thin ends. */
  private fun tear(random: java.util.Random): FloatArray {
    val knots = 6 + random.nextInt(4)
    val at = FloatArray(knots + 2) { random.nextFloat() }
    at[0] = 0f
    at[knots + 1] = 1f
    at.sort()
    val deep = FloatArray(knots + 2) { random.between(0.25f, 1f) }
    deep[0] = 0f
    deep[knots + 1] = 0f
    if (random.nextFloat() < 0.6f) deep[2 + random.nextInt(knots - 2)] = 0.08f
    var nick = 0f
    var k = 0
    return FloatArray(SAMPLES) { i ->
      val t = i / (SAMPLES - 1f)
      while (k < knots && at[k + 1] < t) k++
      val span = at[k + 1] - at[k]
      val part = if (span > 0f) ((t - at[k]) / span).coerceIn(0f, 1f) else 1f
      if (i % 3 == 0) nick = random.nextGaussian().toFloat() * 0.07f
      val value = deep[k] + (deep[k + 1] - deep[k]) * part + nick * min(1f, min(t, 1 - t) * 12f)
      value.coerceIn(0f, 1f)
    }
  }

  private fun scrap(
    random: java.util.Random,
    place: Place,
    w: Float,
    h: Float,
    cut: Float,
  ): Scrap {
    val depth = random.between(5f, MAX_DEPTH)
    val torn: FloatArray
    val base: FloatArray
    val spotX: Float
    val spotY: Float
    // Which way is into the card.
    val inX: Float
    val inY: Float
    if (place == Place.TOP_RIGHT || place == Place.BOTTOM_LEFT) {
      val atTop = place == Place.TOP_RIGHT
      val cx = if (atTop) w else 0f
      val cy = if (atTop) 0f else h
      inX = if (atTop) -1f else 1f
      inY = -inX
      val alongX = min(random.between(30f, 60f), w - cut - MARGIN)
      val alongY = min(random.between(26f, 48f), h - cut - MARGIN)
      val side = tear(random)
      val flat = tear(random)
      for (i in 0 until 6) {
        side[i] = max(side[i], 0.75f)
        flat[i] = max(flat[i], 0.75f)
      }
      val points = ArrayList<Float>()
      for (i in SAMPLES - 1 downTo 6) {
        points.add(cx + inX * side[i] * depth)
        points.add(cy + inY * alongY * i / (SAMPLES - 1))
      }
      for (i in 6 until SAMPLES) {
        points.add(cx + inX * alongX * i / (SAMPLES - 1))
        points.add(cy + inY * flat[i] * depth)
      }
      torn = points.toFloatArray()
      base = floatArrayOf(cx + inX * alongX, cy, cx, cy, cx, cy + inY * alongY)
      spotX = cx
      spotY = cy
    } else {
      val across = place == Place.TOP || place == Place.BOTTOM
      // The stretch of this edge that is not at a cut corner.
      val lo = if (place == Place.TOP || place == Place.LEFT) cut + MARGIN else 0f
      val hi =
        when (place) {
          Place.TOP -> w
          Place.LEFT -> h
          Place.RIGHT -> h - cut - MARGIN
          else -> w - cut - MARGIN
        }
      val length = min((if (across) w else h) * random.between(0.28f, 0.45f), hi - lo)
      val from = lo + (hi - lo - length) * random.nextFloat()
      val edge =
        when (place) {
          Place.RIGHT -> w
          Place.BOTTOM -> h
          else -> 0f
        }
      val inwards = if (place == Place.TOP || place == Place.LEFT) 1f else -1f
      inX = if (across) 0f else inwards
      inY = if (across) inwards else 0f
      val deep = tear(random)
      torn = FloatArray(SAMPLES * 2)
      for (i in 0 until SAMPLES) {
        val along = from + length * i / (SAMPLES - 1)
        val into = edge + inwards * deep[i] * depth
        torn[i * 2] = if (across) along else into
        torn[i * 2 + 1] = if (across) into else along
      }
      val end = from + length
      base =
        if (across) floatArrayOf(end, edge, from, edge)
        else floatArrayOf(edge, end, edge, from)
      spotX = if (across) from + length / 2 else edge
      spotY = if (across) edge else from + length / 2
    }

    val flakes =
      List(4) {
        val i = 4 + random.nextInt(torn.size / 2 - 8)
        val away = random.between(2.3f, 6.5f)
        val radius = random.between(0.5f, 1.5f)
        val x = torn[i * 2] + inX * away
        val y = torn[i * 2 + 1] + inY * away
        val angles = FloatArray(4) { random.nextFloat() * 2f * PI.toFloat() }.apply { sort() }
        val flake = FloatArray(8)
        for (a in 0 until 4) {
          flake[a * 2] = x + cos(angles[a]) * radius
          flake[a * 2 + 1] = y + sin(angles[a]) * radius
        }
        keep(flake, w, h, cut)
      }
    keep(torn, w, h, cut)
    keep(base, w, h, cut)
    val outline = FloatArray(torn.size + base.size)
    torn.copyInto(outline)
    base.copyInto(outline, torn.size)
    return Scrap(outline, torn, flakes, spotX, spotY)
  }

  /** Moves [points] to where a scrap may be: on the card, off its cut corners, near an edge. */
  private fun keep(points: FloatArray, w: Float, h: Float, cut: Float): FloatArray {
    for (k in points.indices step 2) {
      var x = points[k].coerceIn(0f, w)
      var y = points[k + 1].coerceIn(0f, h)
      // Top left and bottom right are cut.
      val atStart = cut + 1f - (x + y)
      if (atStart > 0f) {
        x += atStart / 2
        y += atStart / 2
      }
      val atEnd = cut + 1f - (w - x + h - y)
      if (atEnd > 0f) {
        x -= atEnd / 2
        y -= atEnd / 2
      }
      val near = min(min(x, w - x), min(y, h - y))
      if (near > REACH) {
        when (near) {
          x -> x = REACH
          w - x -> x = w - REACH
          y -> y = REACH
          else -> y = h - REACH
        }
      }
      points[k] = x
      points[k + 1] = y
    }
    return points
  }

  /** How far from a scrap's spot coloured dots thin out. */
  const val SPREAD = 25f
  /** Beyond this no dot is coloured. */
  const val SPREAD_LIMIT = 40f

  /**
   * Whether the dot in the cell ([column], [row]) of the card [id], [distance] dp from a scrap's
   * spot, takes its colour.
   */
  fun takesColour(seed: Long, id: String, column: Int, row: Int, distance: Float): Boolean {
    if (distance > SPREAD_LIMIT) return false
    var mixed = seed + id.hashCode() * 0x9E3779B97F4A7C1L
    mixed = (mixed + column * 0x632BE59BD9B4E019L) xor (row * -0x61c8864680b583ebL)
    mixed = (mixed xor (mixed ushr 30)) * -0x40a7b892e31b1a47L
    mixed = (mixed xor (mixed ushr 27)) * -0x6b2fb644ecceee15L
    mixed = mixed xor (mixed ushr 31)
    val roll = (mixed ushr 40).toInt() / (1 shl 24).toFloat()
    val part = distance / SPREAD
    return roll < 0.95f * exp(-part * part)
  }
}
