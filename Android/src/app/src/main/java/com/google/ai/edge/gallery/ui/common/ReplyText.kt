package com.google.ai.edge.gallery.ui.common

import androidx.compose.foundation.ScrollState
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ProvideTextStyle
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.runtime.snapshots.Snapshot
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.Layout
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.flow.takeWhile
import kotlinx.coroutines.withTimeoutOrNull

/** Whether a reply is formatted while it is still being written. Set at the start of each reply. */
object MarkdownWhileWriting {
  var live by mutableStateOf(false)
}

/** [finished] paragraphs, which no longer change, and what follows them. */
data class Paragraphs(val finished: List<String>, val tail: String)

/**
 * Splits a text that only grows into paragraphs at blank lines, but not inside a code fence. Only
 * what follows the finished paragraphs is read again.
 */
class ParagraphSplitter {
  private val finished = mutableListOf<String>()
  private var read = ""

  fun update(text: String): Paragraphs {
    if (!text.startsWith(read)) {
      finished.clear()
      read = ""
    }
    var consumed = read.length
    var lineStart = consumed
    var fence: String? = null
    val lines = mutableListOf<String>()
    while (true) {
      val end = text.indexOf('\n', lineStart)
      if (end < 0) break
      val line = text.substring(lineStart, end).removeSuffix("\r")
      lineStart = end + 1
      if (fence == null && line.isBlank()) {
        if (lines.isNotEmpty()) {
          finished += lines.joinToString("\n")
          lines.clear()
        }
        consumed = lineStart
        continue
      }
      lines += line
      val open = fence
      if (open == null) {
        fence = FENCE.find(line)?.groupValues?.get(1)
      } else if (closes(line, open)) {
        fence = null
      }
    }
    read = text.substring(0, consumed)
    val tail = text.substring(consumed).replace("\r", "").trimEnd('\n')
    return Paragraphs(finished.toList(), tail)
  }

  private fun closes(line: String, fence: String): Boolean {
    val mark = line.trim()
    return mark.length >= fence.length && mark.all { it == fence[0] }
  }

  private companion object {
    val FENCE = Regex("^ {0,3}(`{3,}|~{3,})")
  }
}

/**
 * A reply, or its thinking. While it is [writing] it is shown as plain text, one piece per
 * paragraph, so that a new piece of it costs the same however long it is. Then it is formatted once.
 */
@Composable
fun ReplyText(
  text: String,
  writing: Boolean,
  modifier: Modifier = Modifier,
  smallFontSize: Boolean = false,
  textColor: Color = MaterialTheme.colorScheme.onSurface,
  selectable: Boolean = true,
) {
  val plain = writing && !MarkdownWhileWriting.live
  val wasPlain = remember { booleanArrayOf(false) }
  var isFormatted by remember { mutableStateOf(false) }
  if (plain) {
    wasPlain[0] = true
    isFormatted = false
  }
  // The formatted text is empty until it has been parsed. The plain text stays until then.
  val showPlain = plain || (wasPlain[0] && !isFormatted)
  Layout(
    contents =
      listOf(
        {
          if (showPlain) {
            WrittenText(text, markdownBodyTextStyle(smallFontSize, textColor))
          }
        },
        {
          if (!plain) {
            Box(Modifier.onSizeChanged { if (it.height > 0) isFormatted = true }) {
              val formatted =
                @Composable {
                  MarkdownText(text = text, smallFontSize = smallFontSize, textColor = textColor)
                }
              if (selectable) SelectionContainer { formatted() } else formatted()
            }
          }
        },
      ),
    modifier = modifier,
  ) { (written, formatted), constraints ->
    val loose = constraints.copy(minWidth = 0, minHeight = 0)
    var shown = formatted.map { it.measure(loose) }
    if (shown.all { it.height == 0 }) {
      shown = written.map { it.measure(loose) }
    }
    val width = maxOf(constraints.minWidth, shown.maxOfOrNull { it.width } ?: 0)
    val height = maxOf(constraints.minHeight, shown.maxOfOrNull { it.height } ?: 0)
    layout(width, height) { shown.forEach { it.placeRelative(0, 0) } }
  }
}

@Composable
private fun WrittenText(text: String, style: TextStyle) {
  val splitter = remember { ParagraphSplitter() }
  val paragraphs = splitter.update(text)
  // The space the formatted text leaves between blocks.
  val space = with(LocalDensity.current) { 8.sp.toDp() }
  ProvideTextStyle(style) {
    Column(verticalArrangement = Arrangement.spacedBy(space)) {
      paragraphs.finished.forEachIndexed { index, paragraph ->
        key(index) { WrittenParagraph(paragraph) }
      }
      if (paragraphs.tail.isNotEmpty()) {
        key(paragraphs.finished.size) { WrittenParagraph(paragraphs.tail) }
      }
    }
  }
}

/** Skipped, and not measured again, for as long as [text] stays the same. */
@Composable
private fun WrittenParagraph(text: String) {
  Text(text)
}

/**
 * Formatting changes the height of a reply. A reader who was at the bottom of [scroll] when
 * [writing] ended is kept there. Anyone else stays at the same offset.
 */
@Composable
fun KeepAtBottomWhenWritingEnds(writing: Boolean, scroll: ScrollState) {
  val wasWriting = remember { booleanArrayOf(false) }
  // Read before the formatted text is laid out.
  val atBottom = remember(writing) { Snapshot.withoutReadObservation { !scroll.canScrollForward } }
  LaunchedEffect(writing) {
    val ended = wasWriting[0] && !writing
    wasWriting[0] = writing
    if (ended && atBottom) {
      // The formatted text takes a few frames to appear. A touch ends this.
      withTimeoutOrNull(1000) {
        snapshotFlow { scroll.maxValue }
          .takeWhile { !scroll.isScrollInProgress }
          .collect { scroll.scrollTo(it) }
      }
    }
  }
}
