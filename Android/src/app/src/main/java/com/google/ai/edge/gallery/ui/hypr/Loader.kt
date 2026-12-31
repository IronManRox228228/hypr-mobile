package com.google.ai.edge.gallery.ui.hypr

import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.progressSemantics
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.State
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.takeOrElse
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp
import kotlin.math.PI
import kotlin.math.min
import kotlin.math.sin

/**
 * The logo's three streaks, sliding, or still while a model is generating. The app's only
 * indeterminate loader.
 */
@Composable
fun HyprStreaks(modifier: Modifier = Modifier, color: Color = Color.Unspecified) {
  val ink = color.takeOrElse { MaterialTheme.colorScheme.primary }
  val phase = if (SheetStill.isGenerating) null else slidingPhase()
  val path = androidx.compose.runtime.remember { Path() }
  Canvas(modifier) {
    // The art is 30 by 22 units: three bars 20 by 3, slanted 16 degrees.
    val u = min(size.width / 30f, size.height / 22f)
    val left = (size.width - 30f * u) / 2f
    val top = (size.height - 22f * u) / 2f
    for (i in 0 until 3) {
      val slide = if (phase == null) 0f else sin(2 * PI * (phase.value - i * 0.18)).toFloat() * 3f
      val y = 1f + i * 8f
      val lean = 0.2867f // tan(16 degrees)
      val x = 7f + slide
      path.rewind()
      path.moveTo(left + (x - y * lean) * u, top + y * u)
      path.lineTo(left + (x + 20f - y * lean) * u, top + y * u)
      path.lineTo(left + (x + 20f - (y + 3f) * lean) * u, top + (y + 3f) * u)
      path.lineTo(left + (x - (y + 3f) * lean) * u, top + (y + 3f) * u)
      path.close()
      drawPath(path, ink)
    }
  }
}

@Composable
private fun slidingPhase(): State<Float> =
  rememberInfiniteTransition(label = "streaks")
    .animateFloat(
      initialValue = 0f,
      targetValue = 1f,
      animationSpec = infiniteRepeatable(tween(900, easing = LinearEasing), RepeatMode.Restart),
      label = "streaksPhase",
    )

@Composable
fun CircularProgressIndicator(
  modifier: Modifier = Modifier,
  color: Color = Color.Unspecified,
  strokeWidth: Dp = 4.dp,
  trackColor: Color = Color.Unspecified,
) {
  HyprStreaks(modifier.progressSemantics().size(40.dp), color)
}

@Composable
fun LinearProgressIndicator(
  modifier: Modifier = Modifier,
  color: Color = Color.Unspecified,
  trackColor: Color = Color.Unspecified,
) {
  HyprStreaks(modifier.progressSemantics().size(width = 40.dp, height = 22.dp), color)
}

/** A share of work done: 3dp of ink on a 1dp line. */
@Composable
fun LinearProgressIndicator(
  progress: () -> Float,
  modifier: Modifier = Modifier,
  color: Color = Color.Unspecified,
  trackColor: Color = Color.Unspecified,
) {
  val ink = color.takeOrElse { MaterialTheme.colorScheme.primary }
  Canvas(modifier.progressSemantics(progress().coerceIn(0f, 1f)).fillMaxWidth().height(4.dp)) {
    val y = size.height / 2
    val rtl = layoutDirection == LayoutDirection.Rtl
    val from = if (rtl) size.width else 0f
    val done = size.width * progress().coerceIn(0f, 1f)
    drawLine(ink, Offset(0f, y), Offset(size.width, y), 1.dp.toPx(), StrokeCap.Butt)
    drawLine(
      ink,
      Offset(from, y),
      Offset(if (rtl) from - done else done, y),
      3.dp.toPx(),
      StrokeCap.Butt,
    )
  }
}
