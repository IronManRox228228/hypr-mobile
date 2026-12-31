package com.google.ai.edge.gallery.ui.hypr

import kotlin.math.min
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

private const val CUT = 16f
private val CARDS = listOf("llm_chat", "llm_agent_chat", "llm_ask_image", "decision_lab", "x")
private val SIZES = listOf(148f to 200f, 174f to 220f, 364f to 78f, 700f to 300f)

class VinylTest {
  private fun Vinyl.Scrap.points(): FloatArray =
    flakes.fold(outline + torn) { all, flake -> all + flake }

  private fun drawn(seed: Long, id: String = "llm_chat"): List<Float> =
    Vinyl.scraps(seed, id, 174f, 220f, CUT).flatMap { it.points().toList() }

  @Test
  fun theSameSeedGivesTheSameScrapsAndAnotherSeedOthers() {
    for (seed in 0L..40L) {
      assertEquals(drawn(seed), drawn(seed))
      assertTrue(drawn(seed) != drawn(seed + 1))
      assertTrue(drawn(seed) != drawn(seed, "llm_agent_chat"))
    }
  }

  @Test
  fun scrapsStayOnTheCardOffTheCutCornersAndOutOfItsContent() {
    for (seed in 0L..500L) for (id in CARDS) for ((w, h) in SIZES) {
      val scraps = Vinyl.scraps(seed, id, w, h, CUT)
      assertTrue(scraps.size in 1..2)
      for (scrap in scraps) {
        val points = scrap.points()
        for (k in points.indices step 2) {
          val x = points[k]
          val y = points[k + 1]
          val at = "seed $seed, $id, $w x $h: $x, $y"
          assertTrue(at, x in -0.01f..w + 0.01f && y in -0.01f..h + 0.01f)
          assertTrue(at, x + y >= CUT && (w - x) + (h - y) >= CUT)
          // The content starts at least 14 dp in from every edge.
          assertTrue(at, min(min(x, w - x), min(y, h - y)) <= Vinyl.REACH + 0.01f)
        }
      }
    }
  }

  @Test
  fun theColourFollowsTheTaskIndex() {
    assertEquals(listOf(0, 1, 2, 3, 0, 1), (0..5).map { Vinyl.colourIndex("llm_chat", it) })
    assertEquals(0, Vinyl.colourIndex("llm_chat", -1))
    // Decision Lab is red wherever it is in the list.
    assertTrue((-1..5).all { Vinyl.colourIndex("decision_lab", it) == 3 })
    assertEquals(0xFF669DF6.toInt(), Vinyl.COLOURS[0])
    assertEquals(0xFF41A15F.toInt(), Vinyl.COLOURS[1])
    assertEquals(0xFFCAA12A.toInt(), Vinyl.COLOURS[2])
    assertEquals(0xFFE25F57.toInt(), Vinyl.COLOURS[3])
  }

  @Test
  fun colouredDotsThinOutAwayFromTheSpot() {
    fun share(distance: Float) =
      (0 until 4000).count { Vinyl.takesColour(5, "llm_chat", it % 80, it / 80, distance) } / 4000f
    assertEquals(0.95f, share(0f), 0.02f)
    assertEquals(0.35f, share(Vinyl.SPREAD), 0.03f)
    assertTrue(share(38f) < 0.12f)
    assertEquals(0f, share(41f))
  }

  private fun host(seed: Long) =
    SheetHost(mayMove = { true }, seed = seed).apply { resize(412, 915, 1f) }

  private fun SheetHost.tints() =
    List(sim.rows * sim.columns) { tintAt(it % sim.columns, it / sim.columns) }

  private val card = androidx.compose.ui.geometry.Rect(24f, 400f, 196f, 620f)

  @Test
  fun colouredDotsLieOutsideTheCardNearItsScrap() {
    val host = host(7)
    host.setSpots("card", "llm_chat", 2, card, floatArrayOf(172f, 100f))

    var coloured = 0
    for (j in 0 until host.sim.rows) for (i in 0 until host.sim.columns) {
      val tint = host.tintAt(i, j)
      if (tint < 0) continue
      coloured++
      assertEquals(2, tint)
      val x = (i - 1) * 8f
      val y = (j - 1) * 8f
      assertTrue(x !in card.left..card.right || y !in card.top..card.bottom)
      assertTrue(kotlin.math.hypot(x - 196f, y - 500f) <= Vinyl.SPREAD_LIMIT)
    }
    assertTrue("$coloured", coloured > 5)

    host.removeSpots("card")
    assertTrue(host.tints().all { it == -1 })
  }

  @Test
  fun colouredDotsScrollWithTheirCard() {
    val host = host(7)
    host.setSpots("card", "llm_chat", 2, card, floatArrayOf(172f, 100f))
    val before = host.tints()
    host.setSpots("card", "llm_chat", 2, card.translate(0f, -80f), floatArrayOf(172f, 100f))
    val after = host.tints()

    val columns = host.sim.columns
    // Ten rows of dots further up.
    assertEquals(before.drop(10 * columns), after.dropLast(10 * columns))
  }

  @Test
  fun dotsWellInsideTheVisiblePartOfACardAreLeftOut() {
    val host = host(7)
    // The top 40 of the card are scrolled out of sight.
    val visible = androidx.compose.ui.geometry.Rect(24f, 440f, 196f, 620f)
    host.setSpots("card", "llm_chat", 2, card, floatArrayOf(172f, 100f), visible)

    var hidden = 0
    for (j in 0 until host.sim.rows) for (i in 0 until host.sim.columns) {
      if (!host.isHidden(i, j)) continue
      hidden++
      assertTrue((i - 1) * 8f in 48f..172f)
      assertTrue((j - 1) * 8f in 440f..596f)
    }
    assertTrue("$hidden", hidden > 200)

    host.removeSpots("card")
    assertTrue((0 until host.sim.rows).none { host.isHidden(10, it) })
  }

  @Test
  fun aRippleIsDrawnNoFasterWhilePanelsMove() {
    val host = host(7)
    var now = 1_000_000_000L
    fun tick() {
      now += 16_000_000L
      host.tick(now)
    }
    host.setPanel("card", card)
    tick()
    host.press(card)
    tick()
    assertTrue(host.rippling)
    // Shrunk by the press.
    host.setPanel("card", card.deflate(2f))
    tick()
    assertTrue(host.rippling)
    // Scrolled.
    host.setPanel("card", card.deflate(2f).translate(0f, -10f))
    tick()
    assertTrue(!host.rippling)
  }

}
