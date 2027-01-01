package com.google.ai.edge.gallery.ui.common.chat

import android.app.ActivityManager
import android.content.Context
import android.os.Debug
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import com.google.ai.edge.gallery.ui.hypr.DropdownMenu
import com.google.ai.edge.gallery.ui.hypr.IconButton
import com.google.ai.edge.gallery.ui.hypr.Vinyl
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

private val Blue = Color(Vinyl.COLOURS[0])
private val Green = Color(Vinyl.COLOURS[1])
private val Yellow = Color(Vinyl.COLOURS[2])
private val Red = Color(Vinyl.COLOURS[3])
private const val TRACK_ALPHA = 0.25f
private const val COMPACTS_AT = 0.75f

internal fun memoryColour(values: RingValues): Color =
  if (values.memory?.isHigh == true) Yellow else Blue

internal fun contextColour(values: RingValues): Color =
  if (values.context?.isHigh == true) Red else Green

/** HYPR's memory now, and the phone's. PSS is slow to read, so not on the main thread. */
internal fun readMemory(context: Context): RingValues {
  val info = ActivityManager.MemoryInfo()
  context.getSystemService(ActivityManager::class.java)?.getMemoryInfo(info)
  val pss = Debug.getPss() * 1024
  return RingValues(
    memoryBytes = pss.takeIf { it > 0 },
    totalMemoryBytes = info.totalMem.takeIf { it > 0 },
  )
}

/**
 * The button with the two rings, outer for memory and inner for context, and the pop-up it opens.
 *
 * @param changed anything else after which the values are read again.
 * @param compacts whether this chat compresses itself when it gets full.
 */
@Composable
fun ContextRings(
  replying: Boolean,
  changed: Any,
  compacts: Boolean,
  read: suspend () -> RingValues,
  modifier: Modifier = Modifier,
) {
  var values by remember { mutableStateOf(RingValues()) }
  var open by remember { mutableStateOf(false) }
  val reader by rememberUpdatedState(read)

  LaunchedEffect(replying, changed, open) {
    readRings(replying, open, { withContext(Dispatchers.Default) { reader() } }) { values = it }
  }

  Box(modifier) {
    IconButton(
      onClick = { open = true },
      modifier = Modifier.semantics { contentDescription = values.spoken },
    ) {
      Rings(values)
    }
    DropdownMenu(expanded = open, onDismissRequest = { open = false }) {
      RingDetails(values, compacts)
    }
  }
}

@Composable
internal fun Rings(values: RingValues) {
  val memory by animateFloatAsState(values.memory?.fraction ?: 0f, tween(300), label = "memory")
  val context by animateFloatAsState(values.context?.fraction ?: 0f, tween(300), label = "context")

  Canvas(Modifier.size(24.dp)) {
    val width = 3.dp.toPx()
    fun ring(inset: Float, colour: Color, fraction: Float) {
      val corner = Offset(inset, inset)
      val box = Size(size.width - 2 * inset, size.height - 2 * inset)
      drawArc(colour.copy(alpha = TRACK_ALPHA), 0f, 360f, false, corner, box, style = Stroke(width))
      if (fraction > 0f) {
        val stroke = Stroke(width, cap = StrokeCap.Round)
        drawArc(colour, -90f, 360f * fraction, false, corner, box, style = stroke)
      }
    }
    ring(width / 2, memoryColour(values), memory)
    ring(width * 1.5f + 1.5.dp.toPx(), contextColour(values), context)
  }
}

@Composable
internal fun RingDetails(values: RingValues, compacts: Boolean) {
  Column(
    Modifier.width(280.dp).padding(horizontal = 16.dp, vertical = 8.dp),
    verticalArrangement = Arrangement.spacedBy(6.dp),
  ) {
    val small = MaterialTheme.typography.bodySmall
    Text("Memory", style = MaterialTheme.typography.titleSmall)
    Bar(values.memory?.fraction, memoryColour(values))
    Text(values.memoryText ?: "Not available", style = MaterialTheme.typography.bodyMedium)
    Text("HYPR's share of this phone's memory.", style = small)

    Text(
      "Context",
      Modifier.padding(top = 8.dp),
      style = MaterialTheme.typography.titleSmall,
    )
    Bar(
      values.context?.fraction,
      contextColour(values),
      marks = listOfNotNull(values.npuMark, COMPACTS_AT.takeIf { compacts }),
    )
    Text(values.contextText ?: "Not available", style = MaterialTheme.typography.bodyMedium)
    if (values.npuMark != null) {
      Text("The NPU reads the first 2,048 tokens; the CPU reads the rest.", style = small)
    }
    if (compacts) {
      Text("Compresses itself at 75%.", style = small)
    } else if (values.context?.isAlmostFull == true) {
      Text("This chat is almost full. Start a new one soon.", style = small)
    }
  }
}

@Composable
private fun Bar(fraction: Float?, colour: Color, marks: List<Float> = emptyList()) {
  val mark = MaterialTheme.colorScheme.onSurface
  Canvas(Modifier.fillMaxWidth().height(10.dp)) {
    val top = 2.dp.toPx()
    val thick = size.height - 2 * top
    drawRect(colour.copy(alpha = TRACK_ALPHA), Offset(0f, top), Size(size.width, thick))
    if (fraction != null) drawRect(colour, Offset(0f, top), Size(size.width * fraction, thick))
    for (at in marks) {
      drawRect(mark, Offset(size.width * at, 0f), Size(1.dp.toPx(), size.height))
    }
  }
}
