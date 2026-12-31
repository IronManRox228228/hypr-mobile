package com.google.ai.edge.gallery.ui.common

import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.height
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.luminance
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.Dp
import com.google.ai.edge.gallery.R

/** The HYPR wordmark, in the logo's light or dark colour to suit the background. */
@Composable
fun HyprWordmark(height: Dp, modifier: Modifier = Modifier) {
  val painter = painterResource(R.drawable.logo)
  val color =
    if (MaterialTheme.colorScheme.surface.luminance() < 0.5f) Color(0xFFE6E8EE)
    else Color(0xFF0B0B0D)
  Image(
    painter,
    contentDescription = stringResource(R.string.app_name),
    colorFilter = ColorFilter.tint(color),
    modifier =
      modifier
        .height(height)
        .aspectRatio(painter.intrinsicSize.width / painter.intrinsicSize.height),
  )
}
