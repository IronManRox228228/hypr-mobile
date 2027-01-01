package com.google.ai.edge.gallery.ui.common.chat

import androidx.compose.animation.Crossfade
import androidx.compose.animation.core.tween
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import com.google.ai.edge.gallery.ui.hypr.Text
import kotlin.random.Random

private const val FADE_MS = 150

/** What a reply is doing, with the words to say it and the one word for screen readers. */
enum class ReplyPhase(val words: List<String>, val description: String) {
  READING(listOf("Inhaling", "Speedreading", "Devouring"), "Reading"),
  WRITING(listOf("Yapping", "Cooking", "Flooring it", "Redlining"), "Writing"),
}

data class ReplyStatus(val phase: ReplyPhase, val word: String)

/** The status for [phase]. The word is picked once, and stays while the phase lasts. */
fun nextReplyStatus(
  current: ReplyStatus?,
  phase: ReplyPhase?,
  random: Random = Random.Default,
): ReplyStatus? =
  when (phase) {
    null -> null
    current?.phase -> current
    else -> ReplyStatus(phase, phase.words.random(random))
  }

/** The status word of a reply. It fades when it appears, changes or leaves, and is still between. */
@Composable
fun ReplyStatusLine(status: ReplyStatus?, modifier: Modifier = Modifier) {
  Crossfade(
    targetState = status,
    modifier = modifier.fillMaxWidth(),
    animationSpec = tween(FADE_MS),
    label = "reply-status",
  ) { shown ->
    if (shown != null) {
      Text(
        shown.word,
        modifier =
          Modifier.padding(horizontal = 16.dp, vertical = 4.dp).semantics {
            contentDescription = shown.phase.description
          },
        style = MaterialTheme.typography.labelMedium,
        color = MaterialTheme.colorScheme.onSurface,
      )
    }
  }
}
