package com.google.ai.edge.gallery.ui.hypr

import androidx.compose.material3.SliderState
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.selection.toggleable
import androidx.compose.material3.ButtonColors
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ChipColors
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.IconButtonColors
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.MultiChoiceSegmentedButtonRowScope
import androidx.compose.material3.SegmentedButtonColors
import androidx.compose.material3.SegmentedButton as M3SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SelectableChipColors
import androidx.compose.material3.SingleChoiceSegmentedButtonRowScope
import androidx.compose.material3.SliderColors
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp
import com.google.ai.edge.gallery.ui.theme.HyprShapes

private const val DISABLED = 0.38f

@Composable
private fun outline(enabled: Boolean = true) =
  BorderStroke(
    1.dp,
    MaterialTheme.colorScheme.outline.copy(alpha = if (enabled) 1f else DISABLED),
  )

@Composable
private fun filledColors(): ButtonColors =
  ButtonDefaults.buttonColors(
    disabledContainerColor = MaterialTheme.colorScheme.primary.copy(alpha = DISABLED),
    disabledContentColor = MaterialTheme.colorScheme.onPrimary,
  )

@Composable
private fun plainColors(): ButtonColors =
  ButtonDefaults.textButtonColors(
    disabledContentColor = MaterialTheme.colorScheme.primary.copy(alpha = DISABLED)
  )

@Composable
fun Button(
  onClick: () -> Unit,
  modifier: Modifier = Modifier,
  enabled: Boolean = true,
  shape: Shape = HyprShapes.control,
  colors: ButtonColors = filledColors(),
  border: BorderStroke? = null,
  contentPadding: PaddingValues = ButtonDefaults.ContentPadding,
  interactionSource: MutableInteractionSource? = null,
  content: @Composable RowScope.() -> Unit,
) {
  val source = rememberSource(interactionSource)
  HyprPanel {
    androidx.compose.material3.Button(
      onClick = onClick,
      modifier = modifier.hyprPress(source),
      enabled = enabled,
      shape = shape,
      colors = colors,
      border = border,
      contentPadding = contentPadding,
      interactionSource = source,
      content = content,
    )
  }
}

@Composable
fun TextButton(
  onClick: () -> Unit,
  modifier: Modifier = Modifier,
  enabled: Boolean = true,
  shape: Shape = HyprShapes.control,
  colors: ButtonColors = plainColors(),
  border: BorderStroke? = null,
  contentPadding: PaddingValues = ButtonDefaults.TextButtonContentPadding,
  interactionSource: MutableInteractionSource? = null,
  content: @Composable RowScope.() -> Unit,
) {
  val source = rememberSource(interactionSource)
  androidx.compose.material3.TextButton(
    onClick = onClick,
    modifier = modifier.hyprPress(source),
    enabled = enabled,
    shape = shape,
    colors = colors,
    border = border,
    contentPadding = contentPadding,
    interactionSource = source,
    content = content,
  )
}

@Composable
fun OutlinedButton(
  onClick: () -> Unit,
  modifier: Modifier = Modifier,
  enabled: Boolean = true,
  shape: Shape = HyprShapes.control,
  colors: ButtonColors = plainColors(),
  border: BorderStroke? = outline(enabled),
  contentPadding: PaddingValues = ButtonDefaults.ContentPadding,
  interactionSource: MutableInteractionSource? = null,
  content: @Composable RowScope.() -> Unit,
) {
  val source = rememberSource(interactionSource)
  androidx.compose.material3.OutlinedButton(
    onClick = onClick,
    modifier = modifier.hyprPress(source),
    enabled = enabled,
    shape = shape,
    colors = colors,
    border = border,
    contentPadding = contentPadding,
    interactionSource = source,
    content = content,
  )
}

/** Gallery's tonal button is the unselected look here: black with an outline. */
@Composable
fun FilledTonalButton(
  onClick: () -> Unit,
  modifier: Modifier = Modifier,
  enabled: Boolean = true,
  shape: Shape = HyprShapes.control,
  colors: ButtonColors =
    ButtonDefaults.filledTonalButtonColors(
      disabledContainerColor = MaterialTheme.colorScheme.secondaryContainer,
      disabledContentColor = MaterialTheme.colorScheme.onSecondaryContainer.copy(alpha = DISABLED),
    ),
  border: BorderStroke? = outline(enabled),
  contentPadding: PaddingValues = ButtonDefaults.ContentPadding,
  interactionSource: MutableInteractionSource? = null,
  content: @Composable RowScope.() -> Unit,
) {
  val source = rememberSource(interactionSource)
  HyprPanel {
    androidx.compose.material3.FilledTonalButton(
      onClick = onClick,
      modifier = modifier.hyprPress(source),
      enabled = enabled,
      shape = shape,
      colors = colors,
      border = border,
      contentPadding = contentPadding,
      interactionSource = source,
      content = content,
    )
  }
}

@Composable
fun IconButton(
  onClick: () -> Unit,
  modifier: Modifier = Modifier,
  enabled: Boolean = true,
  colors: IconButtonColors = IconButtonDefaults.iconButtonColors(),
  interactionSource: MutableInteractionSource? = null,
  shape: Shape = HyprShapes.control,
  content: @Composable () -> Unit,
) {
  val source = rememberSource(interactionSource)
  androidx.compose.material3.IconButton(
    onClick = onClick,
    modifier = modifier.hyprPress(source),
    enabled = enabled,
    colors = colors,
    interactionSource = source,
    shape = shape,
    content = content,
  )
}

@Composable
fun FilledIconButton(
  onClick: () -> Unit,
  modifier: Modifier = Modifier,
  enabled: Boolean = true,
  shape: Shape = HyprShapes.control,
  colors: IconButtonColors =
    IconButtonDefaults.filledIconButtonColors(
      disabledContainerColor = MaterialTheme.colorScheme.primary.copy(alpha = DISABLED),
      disabledContentColor = MaterialTheme.colorScheme.onPrimary,
    ),
  interactionSource: MutableInteractionSource? = null,
  content: @Composable () -> Unit,
) {
  val source = rememberSource(interactionSource)
  androidx.compose.material3.FilledIconButton(
    onClick = onClick,
    modifier = modifier.hyprPress(source),
    enabled = enabled,
    shape = shape,
    colors = colors,
    interactionSource = source,
    content = content,
  )
}

@Composable
fun FilledTonalIconButton(
  onClick: () -> Unit,
  modifier: Modifier = Modifier,
  enabled: Boolean = true,
  shape: Shape = HyprShapes.control,
  colors: IconButtonColors =
    IconButtonDefaults.filledTonalIconButtonColors(
      disabledContainerColor = MaterialTheme.colorScheme.secondaryContainer,
      disabledContentColor = MaterialTheme.colorScheme.onSecondaryContainer.copy(alpha = DISABLED),
    ),
  interactionSource: MutableInteractionSource? = null,
  content: @Composable () -> Unit,
) {
  val source = rememberSource(interactionSource)
  androidx.compose.material3.FilledTonalIconButton(
    onClick = onClick,
    modifier = modifier.hyprPress(source).border(outline(enabled), shape),
    enabled = enabled,
    shape = shape,
    colors = colors,
    interactionSource = source,
    content = content,
  )
}

@Composable
fun OutlinedIconButton(
  onClick: () -> Unit,
  modifier: Modifier = Modifier,
  enabled: Boolean = true,
  shape: Shape = HyprShapes.control,
  colors: IconButtonColors = IconButtonDefaults.outlinedIconButtonColors(),
  border: BorderStroke? = outline(enabled),
  interactionSource: MutableInteractionSource? = null,
  content: @Composable () -> Unit,
) {
  val source = rememberSource(interactionSource)
  androidx.compose.material3.OutlinedIconButton(
    onClick = onClick,
    modifier = modifier.hyprPress(source),
    enabled = enabled,
    shape = shape,
    colors = colors,
    border = border,
    interactionSource = source,
    content = content,
  )
}

@Composable
fun SmallFloatingActionButton(
  onClick: () -> Unit,
  modifier: Modifier = Modifier,
  containerColor: Color = MaterialTheme.colorScheme.secondaryContainer,
  contentColor: Color = MaterialTheme.colorScheme.onSecondaryContainer,
  content: @Composable () -> Unit,
) {
  val source = rememberSource(null)
  androidx.compose.material3.SmallFloatingActionButton(
    onClick = onClick,
    modifier = modifier.hyprPress(source).border(outline(), HyprShapes.control),
    shape = HyprShapes.control,
    containerColor = containerColor,
    contentColor = contentColor,
    elevation =
      androidx.compose.material3.FloatingActionButtonDefaults.elevation(0.dp, 0.dp, 0.dp, 0.dp),
    interactionSource = source,
    content = content,
  )
}

@Composable
fun AssistChip(
  onClick: () -> Unit,
  label: @Composable () -> Unit,
  modifier: Modifier = Modifier,
  enabled: Boolean = true,
  leadingIcon: @Composable (() -> Unit)? = null,
  trailingIcon: @Composable (() -> Unit)? = null,
  shape: Shape = HyprShapes.control,
  colors: ChipColors = androidx.compose.material3.AssistChipDefaults.assistChipColors(),
  border: BorderStroke? = outline(enabled),
) {
  val source = rememberSource(null)
  androidx.compose.material3.AssistChip(
    onClick = onClick,
    label = label,
    modifier = modifier.hyprPress(source),
    enabled = enabled,
    leadingIcon = leadingIcon,
    trailingIcon = trailingIcon,
    shape = shape,
    colors = colors,
    border = border,
    interactionSource = source,
  )
}

@Composable
private fun chipColors(): SelectableChipColors =
  FilterChipDefaults.filterChipColors(
    selectedContainerColor = MaterialTheme.colorScheme.primary,
    selectedLabelColor = MaterialTheme.colorScheme.onPrimary,
    selectedLeadingIconColor = MaterialTheme.colorScheme.onPrimary,
    selectedTrailingIconColor = MaterialTheme.colorScheme.onPrimary,
  )

@Composable
fun FilterChip(
  selected: Boolean,
  onClick: () -> Unit,
  label: @Composable () -> Unit,
  modifier: Modifier = Modifier,
  enabled: Boolean = true,
  leadingIcon: @Composable (() -> Unit)? = null,
  trailingIcon: @Composable (() -> Unit)? = null,
  shape: Shape = HyprShapes.control,
  colors: SelectableChipColors = chipColors(),
  border: BorderStroke? = outline(enabled),
) {
  val source = rememberSource(null)
  androidx.compose.material3.FilterChip(
    selected = selected,
    onClick = onClick,
    label = label,
    modifier = modifier.hyprPress(source),
    enabled = enabled,
    leadingIcon = leadingIcon,
    trailingIcon = trailingIcon,
    shape = shape,
    colors = colors,
    border = border,
    interactionSource = source,
  )
}

@Composable
fun InputChip(
  selected: Boolean,
  onClick: () -> Unit,
  label: @Composable () -> Unit,
  modifier: Modifier = Modifier,
  trailingIcon: @Composable (() -> Unit)? = null,
) {
  val source = rememberSource(null)
  androidx.compose.material3.InputChip(
    selected = selected,
    onClick = onClick,
    label = label,
    modifier = modifier.hyprPress(source),
    trailingIcon = trailingIcon,
    shape = HyprShapes.control,
    colors =
      androidx.compose.material3.InputChipDefaults.inputChipColors(
        selectedContainerColor = MaterialTheme.colorScheme.primary,
        selectedLabelColor = MaterialTheme.colorScheme.onPrimary,
        selectedTrailingIconColor = MaterialTheme.colorScheme.onPrimary,
      ),
    border = outline(),
    interactionSource = source,
  )
}

@Composable
private fun segmentColors(): SegmentedButtonColors =
  SegmentedButtonDefaults.colors(
    activeContainerColor = MaterialTheme.colorScheme.primary,
    activeContentColor = MaterialTheme.colorScheme.onPrimary,
    activeBorderColor = MaterialTheme.colorScheme.outline,
    inactiveContainerColor = MaterialTheme.colorScheme.surface,
    inactiveContentColor = MaterialTheme.colorScheme.onSurface,
    inactiveBorderColor = MaterialTheme.colorScheme.outline,
  )

@Composable
fun SingleChoiceSegmentedButtonRowScope.SegmentedButton(
  selected: Boolean,
  onClick: () -> Unit,
  shape: Shape,
  modifier: Modifier = Modifier,
  enabled: Boolean = true,
  colors: SegmentedButtonColors = segmentColors(),
  contentPadding: PaddingValues = SegmentedButtonDefaults.ContentPadding,
  icon: @Composable () -> Unit = { SegmentedButtonDefaults.Icon(selected) },
  label: @Composable () -> Unit,
) {
  val source = rememberSource(null)
  M3SegmentedButton(
    selected = selected,
    onClick = onClick,
    shape = shape,
    modifier = modifier.hyprPress(source),
    enabled = enabled,
    colors = colors,
    contentPadding = contentPadding,
    interactionSource = source,
    icon = icon,
    label = label,
  )
}

@Composable
fun MultiChoiceSegmentedButtonRowScope.SegmentedButton(
  checked: Boolean,
  onCheckedChange: (Boolean) -> Unit,
  shape: Shape,
  modifier: Modifier = Modifier,
  enabled: Boolean = true,
  colors: SegmentedButtonColors = segmentColors(),
  contentPadding: PaddingValues = SegmentedButtonDefaults.ContentPadding,
  icon: @Composable () -> Unit = { SegmentedButtonDefaults.Icon(checked) },
  label: @Composable () -> Unit,
) {
  val source = rememberSource(null)
  M3SegmentedButton(
    checked = checked,
    onCheckedChange = onCheckedChange,
    shape = shape,
    modifier = modifier.hyprPress(source),
    enabled = enabled,
    colors = colors,
    contentPadding = contentPadding,
    interactionSource = source,
    icon = icon,
    label = label,
  )
}

/** Same footprint and touch area as the Material switch, drawn as two cut blocks. */
@Composable
fun Switch(
  checked: Boolean,
  onCheckedChange: ((Boolean) -> Unit)?,
  modifier: Modifier = Modifier,
  enabled: Boolean = true,
) {
  val source = rememberSource(null)
  val ink = MaterialTheme.colorScheme.primary
  val paper = MaterialTheme.colorScheme.onPrimary
  val x by animateDpAsState(if (checked) 25.dp else 3.dp, label = "switchThumb")
  val toggle =
    if (onCheckedChange == null) Modifier
    else
      Modifier.minimumInteractiveComponentSize()
        .toggleable(
          value = checked,
          onValueChange = onCheckedChange,
          enabled = enabled,
          role = Role.Switch,
          interactionSource = source,
          indication = null,
        )
  Box(
    modifier.hyprPress(source).then(toggle).size(width = 52.dp, height = 32.dp),
    contentAlignment = Alignment.Center,
  ) {
    Box(
      Modifier.size(width = 46.dp, height = 24.dp)
        .alpha(if (enabled) 1f else DISABLED)
        .background(if (checked) ink else paper, HyprShapes.switch)
        .border(1.dp, ink, HyprShapes.switch),
      contentAlignment = Alignment.CenterStart,
    ) {
      Box(
        Modifier.offset(x = x).size(18.dp).background(if (checked) paper else ink, HyprShapes.switch)
      )
    }
  }
}

/** A thin line with a 3dp filled part and a slanted handle. Behaviour is Material's. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun Slider(
  value: Float,
  onValueChange: (Float) -> Unit,
  modifier: Modifier = Modifier,
  enabled: Boolean = true,
  valueRange: ClosedFloatingPointRange<Float> = 0f..1f,
  steps: Int = 0,
  onValueChangeFinished: (() -> Unit)? = null,
  colors: SliderColors? = null,
) {
  val ink = MaterialTheme.colorScheme.primary.copy(alpha = if (enabled) 1f else DISABLED)
  val state =
    androidx.compose.runtime.remember(steps, valueRange) {
      SliderState(value = value, steps = steps, trackRange = valueRange)
    }
  state.value = value
  androidx.compose.material3.Slider(
    state = state,
    onValueChange = onValueChange,
    modifier = modifier,
    enabled = enabled,
    onValueChangeFinished = onValueChangeFinished,
    thumb = {
      val path = androidx.compose.runtime.remember { Path() }
      Box(
        Modifier.size(width = 12.dp, height = 44.dp).drawBehind {
          val lean = 0.2867f * 11.dp.toPx() // tan(16 degrees) over half the handle height.
          val top = center.y - 11.dp.toPx()
          val bottom = center.y + 11.dp.toPx()
          path.rewind()
          path.moveTo(lean, top)
          path.lineTo(size.width + lean, top)
          path.lineTo(size.width - lean, bottom)
          path.lineTo(-lean, bottom)
          path.close()
          drawPath(path, ink)
        }
      )
    },
    track = { slider ->
      val start = slider.trackRange.start
      val range = slider.trackRange.endInclusive - start
      Box(
        Modifier.size(width = 10000.dp, height = 16.dp).drawBehind {
          val fraction =
            if (range > 0f) ((slider.value - start) / range).coerceIn(0f, 1f) else 0f
          val rtl = layoutDirection == LayoutDirection.Rtl
          val done = size.width * fraction
          drawRect(ink, topLeft = center.copy(x = 0f), size = size.copy(height = 1.dp.toPx()))
          drawRect(
            ink,
            topLeft = center.copy(x = if (rtl) size.width - done else 0f, y = center.y - 1.dp.toPx()),
            size = size.copy(width = done, height = 3.dp.toPx()),
          )
        }
      )
    },
  )
}
