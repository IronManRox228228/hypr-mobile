package com.google.ai.edge.gallery.ui.home

import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect

/** Where the home screen's wordmark is drawn: its top left corner and its scale from its rest size. */
data class LogoPlacement(val left: Float, val top: Float, val scale: Float)

/**
 * The wordmark's way from its place on the page to the middle of the top bar, at [scroll] pixels.
 *
 * [rest] is its place with the page at the top, [dockCenter] the middle of the bar, and [maxWidth]
 * and [maxHeight] the room it has there. It rises exactly as far as the page has scrolled and stops
 * when it reaches the bar's middle. Across and in size it eases out, so that it curves in and is
 * clear of the bar's buttons before it is level with them.
 */
fun logoPlacement(
  scroll: Float,
  rest: Rect,
  dockCenter: Offset,
  maxWidth: Float,
  maxHeight: Float,
): LogoPlacement {
  val distance = rest.center.y - dockCenter.y
  val part = if (distance > 0f) (scroll / distance).coerceIn(0f, 1f) else 1f
  val eased = 1f - (1f - part) * (1f - part)
  val dockScale = minOf(1f, maxWidth / rest.width, maxHeight / rest.height).coerceAtLeast(0f)
  val scale = 1f + (dockScale - 1f) * eased
  val x = rest.center.x + (dockCenter.x - rest.center.x) * eased
  val y = rest.center.y + (dockCenter.y - rest.center.y) * part
  return LogoPlacement(x - rest.width * scale / 2f, y - rest.height * scale / 2f, scale)
}
