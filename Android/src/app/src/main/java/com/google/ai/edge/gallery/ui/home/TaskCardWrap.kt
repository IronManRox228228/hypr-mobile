package com.google.ai.edge.gallery.ui.home

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.size
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawWithCache
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.toRect
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawOutline
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.scale
import androidx.compose.ui.graphics.lerp
import androidx.compose.ui.layout.boundsInRoot
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.positionInRoot
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.toSize
import com.google.ai.edge.gallery.ui.theme.HyprShapes
import com.google.ai.edge.gallery.ui.hypr.LocalSheet
import com.google.ai.edge.gallery.ui.hypr.Vinyl
import com.google.ai.edge.gallery.ui.hypr.scrapSeed

// The cut of a card's two corners, as HyprShapes.card has it.
private val CARD_CUT = 16.dp

private fun path(points: FloatArray, unit: Float, closed: Boolean): Path =
  Path().apply {
    moveTo(points[0] * unit, points[1] * unit)
    for (k in 2 until points.size step 2) lineTo(points[k] * unit, points[k + 1] * unit)
    if (closed) close()
  }

private class ScrapCache(private val seed: Long, private val taskId: String) {
  private var width = -1f
  private var height = -1f
  private var made = emptyList<Vinyl.Scrap>()

  fun scraps(width: Float, height: Float): List<Vinyl.Scrap> {
    if (width != this.width || height != this.height) {
      this.width = width
      this.height = height
      made = Vinyl.scraps(seed, taskId, width, height, CARD_CUT.value)
    }
    return made
  }
}

/**
 * The torn wrap on a home card: scraps in [colourIndex]'s colour along its edges, the card's
 * outline over them, and dots of the same colour beside them on the sheet. Goes on the card itself.
 */
@Composable
fun Modifier.tornWrap(taskId: String, colourIndex: Int): Modifier {
  val context = LocalContext.current
  val seed = remember { scrapSeed(context) }
  val sheet = LocalSheet.current
  val key = remember { Any() }
  // A card is placed again on every frame of a scroll, and its scraps only change with its size.
  val cache = remember(seed, taskId) { ScrapCache(seed, taskId) }
  val density = LocalDensity.current.density
  val mirrored = LocalLayoutDirection.current == LayoutDirection.Rtl
  val outline = MaterialTheme.colorScheme.outline
  val colour = Color(Vinyl.COLOURS[colourIndex])
  if (sheet != null) {
    DisposableEffect(sheet, key) { onDispose { sheet.removeSpots(key) } }
  }
  return this.onGloballyPositioned { coordinates ->
      if (sheet == null) return@onGloballyPositioned
      val width = coordinates.size.width / density
      val height = coordinates.size.height / density
      val scraps = cache.scraps(width, height)
      val spots = FloatArray(scraps.size * 2)
      for ((i, scrap) in scraps.withIndex()) {
        spots[i * 2] = (if (mirrored) width - scrap.spotX else scrap.spotX) * density
        spots[i * 2 + 1] = scrap.spotY * density
      }
      // Not boundsInRoot, which is cut off where the card is scrolled out of sight.
      val bounds = Rect(coordinates.positionInRoot(), coordinates.size.toSize())
      sheet.setSpots(key, taskId, colourIndex, bounds, spots, coordinates.boundsInRoot())
    }
    .drawWithCache {
      val unit = 1.dp.toPx()
      val scraps = cache.scraps(size.width / unit, size.height / unit)
      val strips = scraps.map { path(it.outline, unit, closed = true) }
      val tears = scraps.map { path(it.torn, unit, closed = false) }
      val flakes = scraps.flatMap { scrap -> scrap.flakes.map { path(it, unit, closed = true) } }
      val light = lerp(colour, Color.White, 0.55f)
      val thin = Stroke(width = 0.45f * unit)
      // Twice the card border's width, of which the card's clip leaves the inner half.
      val border = Stroke(width = 2 * unit)
      val shape = HyprShapes.card.createOutline(size, layoutDirection, this)
      onDrawWithContent {
        drawContent()
        scale(if (mirrored) -1f else 1f, 1f, size.toRect().center) {
          for (strip in strips) drawPath(strip, colour)
          for (tear in tears) drawPath(tear, light, style = thin)
          for (flake in flakes) drawPath(flake, colour)
        }
        drawOutline(shape, outline, style = border)
      }
    }
}

/** A picture of a button with an arrow. The card it is on is what gets tapped. */
@Composable
fun CardArrow(modifier: Modifier = Modifier) {
  val colour = MaterialTheme.colorScheme.onSurface
  val mirrored = LocalLayoutDirection.current == LayoutDirection.Rtl
  Canvas(modifier.size(width = 31.dp, height = 26.dp)) {
    val line = 1.dp.toPx()
    val cut = 7.dp.toPx()
    val w = size.width
    val h = size.height
    scale(if (mirrored) -1f else 1f, 1f) {
      val box =
        Path().apply {
          moveTo(cut, line / 2)
          lineTo(w - line / 2, line / 2)
          lineTo(w - line / 2, h - cut)
          lineTo(w - cut, h - line / 2)
          lineTo(line / 2, h - line / 2)
          lineTo(line / 2, cut)
          close()
        }
      drawPath(box, colour, style = Stroke(line))
      val middle = h / 2
      val tip = 22.dp.toPx()
      val barb = 4.7f * line
      val thick = 1.4f * line
      drawLine(colour, Offset(9 * line, middle), Offset(tip, middle), thick)
      val head =
        Path().apply {
          moveTo(tip - barb, middle - barb)
          lineTo(tip, middle)
          lineTo(tip - barb, middle + barb)
        }
      drawPath(head, colour, style = Stroke(thick))
    }
  }
}
