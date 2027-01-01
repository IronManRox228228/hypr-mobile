package com.google.ai.edge.gallery.ui.home

import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import com.google.ai.edge.gallery.ui.hypr.Text
import com.google.ai.edge.gallery.ui.hypr.hyprPanel
import com.google.ai.edge.gallery.ui.hypr.hyprPress
import com.google.ai.edge.gallery.ui.theme.HyprShapes

// The outline is 40 dp high inside a touch height of 48 dp.
private val TOUCH_HEIGHT = 48.dp
private val OUTLINE_INSET = 4.dp
// The same for "Clear" and "Save", so that the divider stays where it is.
private val ACTION_WIDTH = 72.dp
private const val DISABLED_ALPHA = 0.38f

/**
 * The access token field and its button in one outlined box. The button says "Clear", which removes
 * the saved token, until something is typed, and then "Save".
 */
@Composable
fun HfTokenBox(
  hasSavedToken: Boolean,
  onSave: (String) -> Unit,
  onClear: () -> Unit,
  modifier: Modifier = Modifier,
) {
  var typed by remember { mutableStateOf("") }
  var isFocused by remember { mutableStateOf(false) }
  val focusManager = LocalFocusManager.current
  val save = {
    if (typed.isNotEmpty()) {
      onSave(typed)
      typed = ""
      focusManager.clearFocus()
    }
  }
  val outlineWidth = if (isFocused) 2.dp else 1.dp
  val outlineColor =
    if (isFocused) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.outline

  Box(modifier = modifier.fillMaxWidth().hyprPanel()) {
    // The outline and the divider.
    Box(
      modifier =
        Modifier.matchParentSize()
          .padding(vertical = OUTLINE_INSET)
          .border(outlineWidth, outlineColor, HyprShapes.control)
          .drawBehind {
            val x = size.width - ACTION_WIDTH.toPx()
            drawLine(outlineColor, Offset(x, 0f), Offset(x, size.height), outlineWidth.toPx())
          }
    )
    Row(modifier = Modifier.fillMaxWidth().height(IntrinsicSize.Min)) {
      BasicTextField(
        value = typed,
        onValueChange = { typed = it },
        singleLine = true,
        keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done),
        keyboardActions = KeyboardActions(onDone = { save() }),
        textStyle =
          MaterialTheme.typography.bodySmall.copy(
            color = MaterialTheme.colorScheme.onSurface,
            lineHeight = TextUnit.Unspecified,
          ),
        cursorBrush = SolidColor(MaterialTheme.colorScheme.onSurface),
        modifier = Modifier.weight(1f).onFocusChanged { isFocused = it.isFocused },
      ) { innerTextField ->
        Box(
          modifier =
            Modifier.heightIn(min = TOUCH_HEIGHT).padding(start = 16.dp, end = 8.dp, top = 8.dp, bottom = 8.dp),
          contentAlignment = Alignment.CenterStart,
        ) {
          if (typed.isEmpty()) {
            Text(
              "Enter token",
              color = MaterialTheme.colorScheme.onSurfaceVariant,
              style = MaterialTheme.typography.bodySmall,
            )
          }
          innerTextField()
        }
      }
      val isSave = typed.isNotEmpty()
      val enabled = isSave || hasSavedToken
      val source = remember { MutableInteractionSource() }
      Box(
        modifier =
          Modifier.width(ACTION_WIDTH)
            .fillMaxHeight()
            .hyprPress(source)
            .clickable(
              interactionSource = source,
              indication = null,
              enabled = enabled,
              role = Role.Button,
              onClick = { if (isSave) save() else onClear() },
            ),
        contentAlignment = Alignment.Center,
      ) {
        Text(
          if (isSave) "Save" else "Clear",
          color =
            if (isSave) MaterialTheme.colorScheme.onSurface else MaterialTheme.colorScheme.error,
          style = MaterialTheme.typography.labelLarge,
          maxLines = 1,
          modifier = Modifier.alpha(if (enabled) 1f else DISABLED_ALPHA),
        )
      }
    }
  }
}
