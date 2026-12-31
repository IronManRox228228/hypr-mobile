/*
 * Copyright 2025 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.google.ai.edge.gallery.ui.theme

import com.google.ai.edge.gallery.ui.hypr.HyprIndication
import androidx.compose.material3.LocalRippleConfiguration
import androidx.compose.foundation.LocalIndication
import android.app.Activity
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.ProvidableCompositionLocal
import androidx.compose.runtime.ReadOnlyComposable
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.LocalView
import androidx.core.view.WindowCompat
import com.google.ai.edge.gallery.proto.Theme

private val lightScheme =
  lightColorScheme(
    primary = primaryLight,
    onPrimary = onPrimaryLight,
    primaryContainer = primaryContainerLight,
    onPrimaryContainer = onPrimaryContainerLight,
    secondary = secondaryLight,
    onSecondary = onSecondaryLight,
    secondaryContainer = secondaryContainerLight,
    onSecondaryContainer = onSecondaryContainerLight,
    tertiary = tertiaryLight,
    onTertiary = onTertiaryLight,
    tertiaryContainer = tertiaryContainerLight,
    onTertiaryContainer = onTertiaryContainerLight,
    error = errorLight,
    onError = onErrorLight,
    errorContainer = errorContainerLight,
    onErrorContainer = onErrorContainerLight,
    background = backgroundLight,
    onBackground = onBackgroundLight,
    surface = surfaceLight,
    onSurface = onSurfaceLight,
    surfaceVariant = surfaceVariantLight,
    onSurfaceVariant = onSurfaceVariantLight,
    outline = outlineLight,
    outlineVariant = outlineVariantLight,
    scrim = scrimLight,
    inverseSurface = inverseSurfaceLight,
    inverseOnSurface = inverseOnSurfaceLight,
    inversePrimary = inversePrimaryLight,
    surfaceDim = surfaceDimLight,
    surfaceBright = surfaceBrightLight,
    surfaceContainerLowest = surfaceContainerLowestLight,
    surfaceContainerLow = surfaceContainerLowLight,
    surfaceContainer = surfaceContainerLight,
    surfaceContainerHigh = surfaceContainerHighLight,
    surfaceContainerHighest = surfaceContainerHighestLight,
  )

private val darkScheme =
  darkColorScheme(
    primary = primaryDark,
    onPrimary = onPrimaryDark,
    primaryContainer = primaryContainerDark,
    onPrimaryContainer = onPrimaryContainerDark,
    secondary = secondaryDark,
    onSecondary = onSecondaryDark,
    secondaryContainer = secondaryContainerDark,
    onSecondaryContainer = onSecondaryContainerDark,
    tertiary = tertiaryDark,
    onTertiary = onTertiaryDark,
    tertiaryContainer = tertiaryContainerDark,
    onTertiaryContainer = onTertiaryContainerDark,
    error = errorDark,
    onError = onErrorDark,
    errorContainer = errorContainerDark,
    onErrorContainer = onErrorContainerDark,
    background = backgroundDark,
    onBackground = onBackgroundDark,
    surface = surfaceDark,
    onSurface = onSurfaceDark,
    surfaceVariant = surfaceVariantDark,
    onSurfaceVariant = onSurfaceVariantDark,
    outline = outlineDark,
    outlineVariant = outlineVariantDark,
    scrim = scrimDark,
    inverseSurface = inverseSurfaceDark,
    inverseOnSurface = inverseOnSurfaceDark,
    inversePrimary = inversePrimaryDark,
    surfaceDim = surfaceDimDark,
    surfaceBright = surfaceBrightDark,
    surfaceContainerLowest = surfaceContainerLowestDark,
    surfaceContainerLow = surfaceContainerLowDark,
    surfaceContainer = surfaceContainerDark,
    surfaceContainerHigh = surfaceContainerHighDark,
    surfaceContainerHighest = surfaceContainerHighestDark,
  )

@Immutable
data class CustomColors(
  val appTitleGradientColors: List<Color> = listOf(),
  val tabHeaderBgColor: Color = Color.Transparent,
  val taskCardBgColor: Color = Color.Transparent,
  val taskBgColors: List<Color> = listOf(),
  val taskBgGradientColors: List<List<Color>> = listOf(),
  val taskIconColors: List<Color> = listOf(),
  val taskIconShapeBgColor: Color = Color.Transparent,
  val homeBottomGradient: List<Color> = listOf(),
  val userBubbleBgColor: Color = Color.Transparent,
  val agentBubbleBgColor: Color = Color.Transparent,
  val linkColor: Color = Color.Transparent,
  val successColor: Color = Color.Transparent,
  val positiveStrokeColor: Color = Color.Transparent,
  val negativeStrokeColor: Color = Color.Transparent,
  val lassoStrokeColor: Color = Color.Transparent,
  val recordButtonBgColor: Color = Color.Transparent,
  val waveFormBgColor: Color = Color.Transparent,
  val modelInfoIconColor: Color = Color.Transparent,
  val warningContainerColor: Color = Color.Transparent,
  val warningTextColor: Color = Color.Transparent,
  val errorContainerColor: Color = Color.Transparent,
  val errorTextColor: Color = Color.Transparent,
  val newFeatureContainerColor: Color = Color.Transparent,
  val newFeatureTextColor: Color = Color.Transparent,
  val bgStarColor: Color = Color.Transparent,
  val promoBannerBgBrush: Brush = SolidColor(Color.Transparent),
  val promoBannerIconBgBrush: Brush = SolidColor(Color.Transparent),
  /**
   * Glow drawn over the live camera feed (for example the AR Language Teacher's thinking state). It
   * sits on camera pixels rather than a themed surface, so it uses the same colors in light and
   * dark themes.
   */
  val cameraHudGlowColor: Color = Color.Transparent,
  /** Text and icon color drawn on [cameraHudGlowColor]. */
  val onCameraHudGlowColor: Color = Color.Transparent,
  /** The colors of the XR Language Teacher `Vocab Popper` and `Buddy Runner` game screens. */
  val vocabGamePalette: VocabGamePalette = lightVocabGamePalette,
)

val LocalCustomColors: ProvidableCompositionLocal<CustomColors> = staticCompositionLocalOf {
  CustomColors()
}

val lightCustomColors =
  CustomColors(
    appTitleGradientColors = listOf(HyprInkLight, HyprInkLight),
    tabHeaderBgColor = HyprInkLight,
    taskCardBgColor = HyprWhite,
    taskBgColors = List(4) { HyprWhite },
    taskBgGradientColors = List(4) { listOf(HyprInkLight, HyprInkLight) },
    taskIconColors = List(4) { HyprInkLight },
    taskIconShapeBgColor = HyprWhite,
    homeBottomGradient = listOf(Color.Transparent, Color.Transparent),
    agentBubbleBgColor = HyprWhite,
    userBubbleBgColor = HyprInkLight,
    linkColor = HyprInkLight,
    successColor = Color(0xFF2E6B08),
    positiveStrokeColor = staticGreen60,
    negativeStrokeColor = errorLight,
    lassoStrokeColor = Color(0xFF00639B),
    recordButtonBgColor = Color(0xFFEE675C),
    waveFormBgColor = HyprInkLight,
    modelInfoIconColor = HyprInkLight,
    warningContainerColor = HyprWhite,
    warningTextColor = Color(0xFF9A5B00),
    errorContainerColor = HyprWhite,
    errorTextColor = errorLight,
    newFeatureContainerColor = HyprInkLight,
    newFeatureTextColor = HyprWhite,
    bgStarColor = Color.Transparent,
    promoBannerBgBrush = SolidColor(HyprWhite),
    promoBannerIconBgBrush = SolidColor(HyprWhite),
    cameraHudGlowColor = primaryLight,
    onCameraHudGlowColor = onPrimaryLight,
    vocabGamePalette = lightVocabGamePalette,
  )

val darkCustomColors =
  CustomColors(
    appTitleGradientColors = listOf(HyprInk, HyprInk),
    tabHeaderBgColor = HyprInk,
    taskCardBgColor = HyprBlack,
    taskBgColors = List(4) { HyprBlack },
    taskBgGradientColors = List(4) { listOf(HyprInk, HyprInk) },
    taskIconColors = List(4) { HyprInk },
    taskIconShapeBgColor = HyprBlack,
    homeBottomGradient = listOf(Color.Transparent, Color.Transparent),
    agentBubbleBgColor = HyprBlack,
    userBubbleBgColor = HyprInk,
    linkColor = HyprInk,
    successColor = Color(0xFFA1CE83),
    positiveStrokeColor = staticGreen60,
    negativeStrokeColor = errorLight,
    lassoStrokeColor = Color(0xFF00639B),
    recordButtonBgColor = Color(0xFFEE675C),
    waveFormBgColor = HyprInk,
    modelInfoIconColor = HyprInk,
    warningContainerColor = HyprBlack,
    warningTextColor = Color(0xFFFCC934),
    errorContainerColor = HyprBlack,
    errorTextColor = errorDark,
    newFeatureContainerColor = HyprInk,
    newFeatureTextColor = HyprBlack,
    bgStarColor = Color.Transparent,
    promoBannerBgBrush = SolidColor(HyprBlack),
    promoBannerIconBgBrush = SolidColor(HyprBlack),
    cameraHudGlowColor = primaryLight,
    onCameraHudGlowColor = onPrimaryLight,
    vocabGamePalette = darkVocabGamePalette,
  )

val MaterialTheme.customColors: CustomColors
  @Composable @ReadOnlyComposable get() = LocalCustomColors.current

/**
 * Controls the color of the phone's status bar icons based on whether the app is using a dark
 * theme.
 */
@Composable
fun StatusBarColorController(useDarkTheme: Boolean) {
  val view = LocalView.current
  val currentWindow = (view.context as? Activity)?.window

  if (currentWindow != null) {
    SideEffect {
      WindowCompat.setDecorFitsSystemWindows(currentWindow, false)
      SystemBars.applySystemBarsAppearance(window = currentWindow, useDarkTheme = useDarkTheme)
    }
  }
}

@Composable
fun GalleryTheme(content: @Composable () -> Unit) {
  val themeOverride = ThemeSettings.themeOverride
  val darkTheme: Boolean = themeOverride.value != Theme.THEME_LIGHT
  val view = LocalView.current

  StatusBarColorController(useDarkTheme = darkTheme)

  val colorScheme =
    when {
      darkTheme -> darkScheme
      else -> lightScheme
    }

  val customColorsPalette = if (darkTheme) darkCustomColors else lightCustomColors

  CompositionLocalProvider(LocalCustomColors provides customColorsPalette) {
    MaterialTheme(
      colorScheme = colorScheme,
      shapes = hyprMaterialShapes,
      typography = AppTypography,
    ) {
      // The press animation replaces the ripple, whose translucent layer reads as a grey fill.
      CompositionLocalProvider(
        LocalIndication provides HyprIndication,
        LocalRippleConfiguration provides null,
        content = content,
      )
    }
  }

  // Make sure the navigation bar stays transparent on manual theme changes.
  LaunchedEffect(darkTheme) {
    (view.context as? Activity)?.window?.let { window ->
      window.isNavigationBarContrastEnforced = false
    }
  }
}
