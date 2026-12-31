package com.google.ai.edge.gallery.ui.hypr

import androidx.compose.ui.graphics.RectangleShape
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Column
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.ScrollState
import androidx.compose.foundation.border
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.rememberScrollState
import androidx.compose.material3.BottomSheetDefaults
import androidx.compose.material3.CardColors
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.SheetState
import androidx.compose.material3.TopAppBarColors
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.TopAppBarScrollBehavior
import androidx.compose.material3.contentColorFor
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.DpOffset
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.DialogProperties
import androidx.compose.ui.window.PopupProperties
import com.google.ai.edge.gallery.ui.theme.HyprShapes

/** Marks [content] as lying on a panel rather than directly on the background. */
@Composable
fun HyprPanel(content: @Composable () -> Unit) {
  CompositionLocalProvider(LocalSheet provides null, content = content)
}

/** A column that is a panel: the dots make way for it and its controls leave the sheet still. */
@Composable
fun PanelColumn(modifier: Modifier = Modifier, content: @Composable ColumnScope.() -> Unit) {
  Column(modifier.sheetPanel()) { HyprPanel { content() } }
}

/** Bars and content of a screen lie on one dot sheet. */
@Composable
fun Scaffold(
  modifier: Modifier = Modifier,
  topBar: @Composable () -> Unit = {},
  bottomBar: @Composable () -> Unit = {},
  snackbarHost: @Composable () -> Unit = {},
  floatingActionButton: @Composable () -> Unit = {},
  dots: Boolean = true,
  /** Colours the dots. For the home screen. */
  accents: Boolean = false,
  content: @Composable (PaddingValues) -> Unit,
) {
  val screen: @Composable (Modifier, Color) -> Unit = { screenModifier, fill ->
    androidx.compose.material3.Scaffold(
      modifier = screenModifier,
      topBar = topBar,
      bottomBar = bottomBar,
      snackbarHost = snackbarHost,
      floatingActionButton = floatingActionButton,
      containerColor = fill,
      contentColor = MaterialTheme.colorScheme.onSurface,
      content = content,
    )
  }
  if (dots) {
    HyprSheetHost(modifier, accents) { screen(Modifier, Color.Transparent) }
  } else {
    screen(modifier, MaterialTheme.colorScheme.background)
  }
}

@Composable
private fun outline() = BorderStroke(1.dp, MaterialTheme.colorScheme.outline)

@Composable
fun Card(
  modifier: Modifier = Modifier,
  shape: Shape = HyprShapes.card,
  colors: CardColors = CardDefaults.cardColors(),
  border: BorderStroke? = outline(),
  content: @Composable ColumnScope.() -> Unit,
) {
  androidx.compose.material3.Card(
    modifier = modifier.sheetPanel(),
    shape = shape,
    colors = colors,
    border = border,
  ) {
    HyprPanel { content() }
  }
}

@Composable
fun Card(
  onClick: () -> Unit,
  modifier: Modifier = Modifier,
  enabled: Boolean = true,
  shape: Shape = HyprShapes.card,
  colors: CardColors = CardDefaults.cardColors(),
  border: BorderStroke? = outline(),
  interactionSource: MutableInteractionSource? = null,
  content: @Composable ColumnScope.() -> Unit,
) {
  val source = rememberSource(interactionSource)
  androidx.compose.material3.Card(
    onClick = onClick,
    modifier = modifier.sheetPanel().hyprPress(source),
    enabled = enabled,
    shape = shape,
    colors = colors,
    border = border,
    interactionSource = source,
  ) {
    HyprPanel { content() }
  }
}

// Call sites may still ask for tonal elevation or a shadow. Both are ignored: the skin has neither.
@Suppress("UNUSED_PARAMETER")
@Composable
fun Surface(
  modifier: Modifier = Modifier,
  shape: Shape = androidx.compose.ui.graphics.RectangleShape,
  color: Color = MaterialTheme.colorScheme.surface,
  contentColor: Color = contentColorFor(color),
  border: BorderStroke? = null,
  tonalElevation: Dp = 0.dp,
  shadowElevation: Dp = 0.dp,
  content: @Composable () -> Unit,
) {
  androidx.compose.material3.Surface(
    modifier = modifier,
    shape = shape,
    color = color,
    contentColor = contentColor,
    border = border,
  ) {
    HyprPanel(content)
  }
}

@Suppress("UNUSED_PARAMETER")
@Composable
fun Surface(
  onClick: () -> Unit,
  modifier: Modifier = Modifier,
  enabled: Boolean = true,
  shape: Shape = androidx.compose.ui.graphics.RectangleShape,
  color: Color = MaterialTheme.colorScheme.surface,
  contentColor: Color = contentColorFor(color),
  border: BorderStroke? = null,
  tonalElevation: Dp = 0.dp,
  shadowElevation: Dp = 0.dp,
  interactionSource: MutableInteractionSource? = null,
  content: @Composable () -> Unit,
) {
  val source = rememberSource(interactionSource)
  androidx.compose.material3.Surface(
    onClick = onClick,
    modifier = modifier.hyprPress(source),
    enabled = enabled,
    shape = shape,
    color = color,
    contentColor = contentColor,
    border = border,
    interactionSource = source,
  ) {
    HyprPanel(content)
  }
}

@Suppress("UNUSED_PARAMETER")
@Composable
fun Surface(
  checked: Boolean,
  onCheckedChange: (Boolean) -> Unit,
  modifier: Modifier = Modifier,
  enabled: Boolean = true,
  shape: Shape = androidx.compose.ui.graphics.RectangleShape,
  color: Color = MaterialTheme.colorScheme.surface,
  contentColor: Color = contentColorFor(color),
  border: BorderStroke? = null,
  tonalElevation: Dp = 0.dp,
  shadowElevation: Dp = 0.dp,
  content: @Composable () -> Unit,
) {
  val source = rememberSource(null)
  androidx.compose.material3.Surface(
    checked = checked,
    onCheckedChange = onCheckedChange,
    modifier = modifier.hyprPress(source),
    enabled = enabled,
    shape = shape,
    color = color,
    contentColor = contentColor,
    border = border,
    interactionSource = source,
  ) {
    HyprPanel(content)
  }
}

@Composable
fun AlertDialog(
  onDismissRequest: () -> Unit,
  confirmButton: @Composable () -> Unit,
  modifier: Modifier = Modifier,
  dismissButton: @Composable (() -> Unit)? = null,
  icon: @Composable (() -> Unit)? = null,
  title: @Composable (() -> Unit)? = null,
  text: @Composable (() -> Unit)? = null,
  shape: Shape = HyprShapes.panel,
  containerColor: Color = MaterialTheme.colorScheme.surface,
  properties: DialogProperties = DialogProperties(),
) {
  HyprPanel {
    androidx.compose.material3.AlertDialog(
      onDismissRequest = onDismissRequest,
      confirmButton = confirmButton,
      modifier = modifier.border(outline(), shape),
      dismissButton = dismissButton,
      icon = icon,
      title = title,
      text = text,
      shape = shape,
      containerColor = containerColor,
      tonalElevation = 0.dp,
      properties = properties,
    )
  }
}

@Composable
fun Dialog(
  onDismissRequest: () -> Unit,
  properties: DialogProperties = DialogProperties(),
  content: @Composable () -> Unit,
) {
  HyprPanel {
    androidx.compose.ui.window.Dialog(onDismissRequest, properties, content)
  }
}

/** The sheet's top edge with its one cut, drawn behind the drag handle. */
@Composable
private fun SheetTop(handle: @Composable () -> Unit) {
  val ink = MaterialTheme.colorScheme.outline
  Box(
    Modifier.fillMaxWidth().drawBehind {
      val cut = 22.dp.toPx()
      val half = 0.5.dp.toPx()
      val rtl = layoutDirection == LayoutDirection.Rtl
      fun x(value: Float) = if (rtl) size.width - value else value
      val path = Path()
      path.moveTo(x(half), size.height)
      path.lineTo(x(half), cut)
      path.lineTo(x(cut), half)
      path.lineTo(x(size.width - half), half)
      path.lineTo(x(size.width - half), size.height)
      drawPath(path, ink, style = Stroke(1.dp.toPx()))
    },
    contentAlignment = Alignment.Center,
  ) {
    handle()
  }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ModalBottomSheet(
  onDismissRequest: () -> Unit,
  modifier: Modifier = Modifier,
  sheetState: SheetState = rememberModalBottomSheetState(),
  shape: Shape = HyprShapes.sheet,
  containerColor: Color = MaterialTheme.colorScheme.surface,
  dragHandle: @Composable (() -> Unit)? = { BottomSheetDefaults.DragHandle() },
  content: @Composable ColumnScope.() -> Unit,
) {
  HyprPanel {
    androidx.compose.material3.ModalBottomSheet(
      onDismissRequest = onDismissRequest,
      modifier = modifier,
      sheetState = sheetState,
      shape = shape,
      containerColor = containerColor,
      tonalElevation = 0.dp,
      dragHandle = { SheetTop { dragHandle?.invoke() } },
      content = content,
    )
  }
}

@Composable
fun DropdownMenu(
  expanded: Boolean,
  onDismissRequest: () -> Unit,
  modifier: Modifier = Modifier,
  offset: DpOffset = DpOffset(0.dp, 0.dp),
  scrollState: ScrollState = rememberScrollState(),
  properties: PopupProperties = PopupProperties(focusable = true),
  shape: Shape = HyprShapes.control,
  containerColor: Color = MaterialTheme.colorScheme.surface,
  tonalElevation: Dp = 0.dp,
  shadowElevation: Dp = 0.dp,
  border: BorderStroke? = outline(),
  content: @Composable ColumnScope.() -> Unit,
) {
  HyprPanel {
    androidx.compose.material3.DropdownMenu(
      expanded = expanded,
      onDismissRequest = onDismissRequest,
      modifier = modifier,
      offset = offset,
      scrollState = scrollState,
      properties = properties,
      shape = shape,
      containerColor = containerColor,
      tonalElevation = 0.dp,
      shadowElevation = 0.dp,
      border = border,
      content = content,
    )
  }
}

@Composable
fun ModalDrawerSheet(content: @Composable ColumnScope.() -> Unit) {
  androidx.compose.material3.ModalDrawerSheet(
    modifier = Modifier.innerEdge(MaterialTheme.colorScheme.outline, atStart = false),
    drawerShape = RectangleShape,
    drawerContainerColor = MaterialTheme.colorScheme.surface,
    drawerTonalElevation = 0.dp,
  ) {
    HyprPanel { content() }
  }
}

/**
 * A panel that slides in from a screen edge is a plain rectangle flush with the screen, with one
 * line on the side that faces the rest of the screen: its start side or its end side.
 */
fun Modifier.innerEdge(color: Color, atStart: Boolean): Modifier = drawWithContent {
  drawContent()
  val line = 1.dp.toPx()
  val left = atStart == (layoutDirection == LayoutDirection.Ltr)
  val x = if (left) 0f else size.width - line
  drawRect(color, Offset(x, 0f), Size(line, size.height))
}

/** Bars have no fill of their own, so the background runs behind them until content scrolls. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun CenterAlignedTopAppBar(
  title: @Composable () -> Unit,
  modifier: Modifier = Modifier,
  navigationIcon: @Composable () -> Unit = {},
  actions: @Composable RowScope.() -> Unit = {},
  expandedHeight: Dp = TopAppBarDefaults.TopAppBarExpandedHeight,
  colors: TopAppBarColors =
    TopAppBarDefaults.topAppBarColors(
      containerColor = Color.Transparent,
      scrolledContainerColor = MaterialTheme.colorScheme.surface,
    ),
  scrollBehavior: TopAppBarScrollBehavior? = null,
) {
  androidx.compose.material3.CenterAlignedTopAppBar(
    title = title,
    modifier = modifier,
    navigationIcon = navigationIcon,
    actions = actions,
    expandedHeight = expandedHeight,
    colors = colors,
    scrollBehavior = scrollBehavior,
  )
}
