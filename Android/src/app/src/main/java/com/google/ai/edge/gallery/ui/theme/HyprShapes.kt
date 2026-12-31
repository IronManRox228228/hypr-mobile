package com.google.ai.edge.gallery.ui.theme

import androidx.compose.foundation.shape.CornerSize
import androidx.compose.foundation.shape.CutCornerShape
import androidx.compose.material3.Shapes
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp

/** A corner cut of [cut], never longer than a third of the element's shorter side. */
data class HyprCorner(val cut: Dp) : CornerSize {
  override fun toPx(shapeSize: Size, density: Density): Float =
    with(density) { cut.toPx() }.coerceAtMost(shapeSize.minDimension / 3f).coerceAtLeast(0f)
}

private val Square = CornerSize(0.dp)

/**
 * The HYPR outline: top-start and bottom-end cut at 45 degrees, the other two square. Start and end
 * mirror in right-to-left layouts.
 */
fun hyprCut(topStart: Dp = 0.dp, bottomEnd: Dp = 0.dp): CutCornerShape =
  CutCornerShape(
    topStart = if (topStart > 0.dp) HyprCorner(topStart) else Square,
    topEnd = Square,
    bottomEnd = if (bottomEnd > 0.dp) HyprCorner(bottomEnd) else Square,
    bottomStart = Square,
  )

/** Maps a corner radius of the original design to the cut that replaces it. */
fun cutForRadius(radius: Dp): Dp =
  when {
    radius <= 8.dp -> radius
    radius <= 12.dp -> 11.dp
    radius <= 24.dp -> 16.dp
    radius <= 32.dp -> 22.dp
    else -> 11.dp // Pills.
  }

/** Replaces `RoundedCornerShape(radius)`. */
fun HyprShape(size: Dp): CutCornerShape = hyprCut(cutForRadius(size), cutForRadius(size))

/** Replaces `RoundedCornerShape(percent)`, which the app only uses for pills. */
fun HyprShape(percent: Int): CutCornerShape =
  if (percent <= 0) hyprCut() else HyprShapes.control

/** Replaces the four-corner `RoundedCornerShape`. Only the two cut corners are looked at. */
fun HyprShape(
  topStart: Dp = 0.dp,
  topEnd: Dp = 0.dp,
  bottomEnd: Dp = 0.dp,
  bottomStart: Dp = 0.dp,
): CutCornerShape = hyprCut(cutForRadius(topStart), cutForRadius(bottomEnd))

object HyprShapes {
  /** Cards, bubbles and the message box. */
  val card = hyprCut(16.dp, 16.dp)
  /** Buttons, tabs and chips. */
  val control = hyprCut(11.dp, 11.dp)
  val send = hyprCut(12.dp, 12.dp)
  /** Dialogs and panels. */
  val panel = hyprCut(22.dp, 22.dp)
  /** Bottom sheets are cut at the top only. */
  val sheet = hyprCut(topStart = 22.dp)
  val switch = hyprCut(8.dp, 8.dp)
}

val hyprMaterialShapes =
  Shapes(
    extraSmall = hyprCut(4.dp, 4.dp),
    small = hyprCut(8.dp, 8.dp),
    medium = HyprShapes.card,
    large = HyprShapes.card,
    extraLarge = HyprShapes.panel,
  )
