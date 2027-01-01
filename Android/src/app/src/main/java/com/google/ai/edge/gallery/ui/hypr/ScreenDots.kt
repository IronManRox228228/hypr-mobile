package com.google.ai.edge.gallery.ui.hypr

import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalWindowInfo

/**
 * Colours some of the sheet's dots along the edges of a screen that has no torn cards. The spots are
 * fixed to the window, so scrolling and the keyboard leave them where they are, and they go when the
 * screen does. Use it inside the screen's sheet.
 */
@Composable
fun ScreenDots(id: String) {
  val sheet = LocalSheet.current ?: return
  val context = LocalContext.current
  val seed = remember { scrapSeed(context) }
  val density = LocalDensity.current.density
  val window = LocalWindowInfo.current.containerSize

  DisposableEffect(sheet, seed, id, window, density) {
    val bounds = Rect(0f, 0f, window.width.toFloat(), window.height.toFloat())
    val spots = Vinyl.screenSpots(seed, id, window.width / density, window.height / density)
    val keys =
      spots
        .groupBy { it.colour }
        .map { (colour, group) ->
          val at = FloatArray(group.size * 2)
          for ((i, spot) in group.withIndex()) {
            at[i * 2] = spot.x * density
            at[i * 2 + 1] = spot.y * density
          }
          Any().also { sheet.setScreenSpots(it, "screen:$id", colour, bounds, at) }
        }
    onDispose { keys.forEach(sheet::removeSpots) }
  }
}
