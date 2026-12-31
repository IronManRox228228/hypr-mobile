package com.google.ai.edge.gallery.ui.hypr

import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.RowScope
import androidx.compose.material3.CheckboxColors
import androidx.compose.material3.CheckboxDefaults
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.IconToggleButtonColors
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.MenuDefaults
import androidx.compose.material3.MenuItemColors
import androidx.compose.material3.NavigationBarItem as M3NavigationBarItem
import androidx.compose.material3.NavigationBarItemColors
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.RadioButtonColors
import androidx.compose.material3.RadioButtonDefaults
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.window.PopupPositionProvider
import androidx.compose.ui.window.PopupProperties

// Material's own items draw only a ripple when pressed, which the skin turns off. These add the
// press animation under the same names.

@Composable
fun Tab(
  selected: Boolean,
  onClick: () -> Unit,
  modifier: Modifier = Modifier,
  enabled: Boolean = true,
  text: @Composable (() -> Unit)? = null,
  icon: @Composable (() -> Unit)? = null,
  selectedContentColor: Color = LocalContentColor.current,
  unselectedContentColor: Color = selectedContentColor,
  interactionSource: MutableInteractionSource? = null,
) {
  val source = rememberSource(interactionSource)
  androidx.compose.material3.Tab(
    selected = selected,
    onClick = onClick,
    modifier = modifier.hyprPress(source),
    enabled = enabled,
    text = text,
    icon = icon,
    selectedContentColor = selectedContentColor,
    unselectedContentColor = unselectedContentColor,
    interactionSource = source,
  )
}

@Composable
fun Tab(
  selected: Boolean,
  onClick: () -> Unit,
  modifier: Modifier = Modifier,
  enabled: Boolean = true,
  selectedContentColor: Color = LocalContentColor.current,
  unselectedContentColor: Color = selectedContentColor,
  interactionSource: MutableInteractionSource? = null,
  content: @Composable ColumnScope.() -> Unit,
) {
  val source = rememberSource(interactionSource)
  androidx.compose.material3.Tab(
    selected = selected,
    onClick = onClick,
    modifier = modifier.hyprPress(source),
    enabled = enabled,
    selectedContentColor = selectedContentColor,
    unselectedContentColor = unselectedContentColor,
    interactionSource = source,
    content = content,
  )
}

@Composable
fun DropdownMenuItem(
  text: @Composable () -> Unit,
  onClick: () -> Unit,
  modifier: Modifier = Modifier,
  leadingIcon: @Composable (() -> Unit)? = null,
  trailingIcon: @Composable (() -> Unit)? = null,
  enabled: Boolean = true,
  colors: MenuItemColors = MenuDefaults.itemColors(),
  contentPadding: PaddingValues = MenuDefaults.DropdownMenuItemContentPadding,
  interactionSource: MutableInteractionSource? = null,
) {
  val source = rememberSource(interactionSource)
  androidx.compose.material3.DropdownMenuItem(
    text = text,
    onClick = onClick,
    modifier = modifier.hyprPress(source),
    leadingIcon = leadingIcon,
    trailingIcon = trailingIcon,
    enabled = enabled,
    colors = colors,
    contentPadding = contentPadding,
    interactionSource = source,
  )
}

@Composable
fun Checkbox(
  checked: Boolean,
  onCheckedChange: ((Boolean) -> Unit)?,
  modifier: Modifier = Modifier,
  enabled: Boolean = true,
  colors: CheckboxColors = CheckboxDefaults.colors(),
  interactionSource: MutableInteractionSource? = null,
) {
  val source = rememberSource(interactionSource)
  androidx.compose.material3.Checkbox(
    checked = checked,
    onCheckedChange = onCheckedChange,
    modifier = modifier.hyprPress(source),
    enabled = enabled,
    colors = colors,
    interactionSource = source,
  )
}

@Composable
fun RadioButton(
  selected: Boolean,
  onClick: (() -> Unit)?,
  modifier: Modifier = Modifier,
  enabled: Boolean = true,
  colors: RadioButtonColors = RadioButtonDefaults.colors(),
  interactionSource: MutableInteractionSource? = null,
) {
  val source = rememberSource(interactionSource)
  androidx.compose.material3.RadioButton(
    selected = selected,
    onClick = onClick,
    modifier = modifier.hyprPress(source),
    enabled = enabled,
    colors = colors,
    interactionSource = source,
  )
}

@Composable
fun RowScope.NavigationBarItem(
  selected: Boolean,
  onClick: () -> Unit,
  icon: @Composable () -> Unit,
  modifier: Modifier = Modifier,
  enabled: Boolean = true,
  label: @Composable (() -> Unit)? = null,
  alwaysShowLabel: Boolean = true,
  colors: NavigationBarItemColors = NavigationBarItemDefaults.colors(),
  interactionSource: MutableInteractionSource? = null,
) {
  val source = rememberSource(interactionSource)
  M3NavigationBarItem(
    selected = selected,
    onClick = onClick,
    icon = icon,
    modifier = modifier.hyprPress(source),
    enabled = enabled,
    label = label,
    alwaysShowLabel = alwaysShowLabel,
    colors = colors,
    interactionSource = source,
  )
}

@Composable
fun IconToggleButton(
  checked: Boolean,
  onCheckedChange: (Boolean) -> Unit,
  modifier: Modifier = Modifier,
  enabled: Boolean = true,
  colors: IconToggleButtonColors = IconButtonDefaults.iconToggleButtonColors(),
  interactionSource: MutableInteractionSource? = null,
  content: @Composable () -> Unit,
) {
  val source = rememberSource(interactionSource)
  androidx.compose.material3.IconToggleButton(
    checked = checked,
    onCheckedChange = onCheckedChange,
    modifier = modifier.hyprPress(source),
    enabled = enabled,
    colors = colors,
    interactionSource = source,
    content = content,
  )
}

/** A popup is a panel: nothing in it moves the sheet. */
@Composable
fun Popup(
  alignment: Alignment = Alignment.TopStart,
  offset: IntOffset = IntOffset(0, 0),
  onDismissRequest: (() -> Unit)? = null,
  properties: PopupProperties = PopupProperties(),
  content: @Composable () -> Unit,
) {
  HyprPanel {
    androidx.compose.ui.window.Popup(alignment, offset, onDismissRequest, properties, content)
  }
}

@Composable
fun Popup(
  popupPositionProvider: PopupPositionProvider,
  onDismissRequest: (() -> Unit)? = null,
  properties: PopupProperties = PopupProperties(),
  content: @Composable () -> Unit,
) {
  HyprPanel {
    androidx.compose.ui.window.Popup(popupPositionProvider, onDismissRequest, properties, content)
  }
}
