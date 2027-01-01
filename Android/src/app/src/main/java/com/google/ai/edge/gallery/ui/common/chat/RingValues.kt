package com.google.ai.edge.gallery.ui.common.chat

import com.google.ai.edge.gallery.agent.sessions.CompactionMemory
import com.google.ai.edge.gallery.agent.sessions.TokenEstimate
import java.util.Locale
import kotlin.math.roundToInt
import kotlinx.coroutines.delay

/** How far the NPU reads a conversation. The CPU reads what comes after. */
internal const val NPU_READS_TOKENS = 2048

private const val BYTES_PER_GB = 1024.0 * 1024.0 * 1024.0

/** What the two rings show. A null is a value that is not known. */
data class RingValues(
  val memoryBytes: Long? = null,
  val totalMemoryBytes: Long? = null,
  val tokens: Int? = null,
  val tokenLimit: Int? = null,
  val npuReads: Boolean = false,
  /** Whether [tokens] is an estimate, as it is until the engine has read the chat. */
  val estimated: Boolean = false,
) {
  val memory: Share?
    get() = share(memoryBytes, totalMemoryBytes)

  val context: Share?
    get() = share(tokens?.toLong(), tokenLimit?.toLong())

  /** Where on the context bar the NPU stops reading, or null where that says nothing. */
  val npuMark: Float?
    get() =
      tokenLimit
        ?.takeIf { npuReads && it > NPU_READS_TOKENS }
        ?.let { NPU_READS_TOKENS.toFloat() / it }

  val memoryText: String?
    get() =
      memory?.let {
        String.format(
          Locale.US,
          "%.1f GB of %.1f GB (%d%%)",
          memoryBytes!! / BYTES_PER_GB,
          totalMemoryBytes!! / BYTES_PER_GB,
          it.percent,
        )
      }

  val contextText: String?
    get() =
      context?.let {
        String.format(
          Locale.US,
          "%s%,d of %,d tokens (%d%%)",
          if (estimated) "about " else "",
          tokens,
          tokenLimit,
          it.percent,
        )
      }

  /** One sentence for screen readers. */
  val spoken: String
    get() {
      fun of(share: Share?, about: String = "") =
        when {
          share == null -> "not available"
          share.isHigh -> "$about${share.percent} percent, high"
          else -> "$about${share.percent} percent"
        }
      val about = if (estimated) "about " else ""
      return "Memory ${of(memory)}, context ${of(context, about)}. Opens details."
    }

  /** [part] of [whole]. */
  data class Share(val part: Long, val whole: Long) {
    val fraction: Float
      get() = (part.toDouble() / whole).toFloat().coerceIn(0f, 1f)

    /** Above 70%, where the colour changes. Exactly 70% is not. */
    val isHigh: Boolean
      get() = part * 10 > whole * 7

    /** Above 90%. */
    val isAlmostFull: Boolean
      get() = part * 10 > whole * 9

    /** Rounded, but never to 70 or less when the colour says it is more. */
    val percent: Int
      get() {
        val rounded = (part * 100.0 / whole).roundToInt()
        return if (isHigh) maxOf(rounded, 71) else rounded
      }
  }

  private fun share(part: Long?, whole: Long?): Share? =
    if (part == null || whole == null || whole <= 0 || part < 0) null else Share(part, whole)
}

/**
 * The tokens to show. An engine that has read nothing counts 0, also for a restored chat or one
 * with a system prompt that it has yet to read, and then the number is not known.
 */
internal fun knownTokens(count: Int?, hasUnreadText: Boolean): Int? =
  count?.takeUnless { it < 0 || (it == 0 && hasUnreadText) }

/**
 * Reads the values and shows them, once, or every second while [repeat]. While a reply runs it does
 * neither, so that nothing is measured or redrawn then and the last values stay.
 */
internal suspend fun readRings(
  replying: Boolean,
  repeat: Boolean,
  read: suspend () -> RingValues,
  show: (RingValues) -> Unit,
) {
  if (replying) return
  do {
    show(read())
    if (repeat) delay(1000)
  } while (repeat)
}

/**
 * The tokens the model is given while the engine cannot say: after a compaction what that left, and
 * otherwise an estimate of the system prompt and the whole chat.
 */
internal fun estimatedContext(
  sessionId: String?,
  modelName: String,
  systemPrompt: String,
  messages: List<ChatMessage>,
): Int {
  sessionId?.let { CompactionMemory.state(it) }?.let { return it.contextTokens }
  val texts =
    listOf(systemPrompt) +
      messages.mapNotNull {
        when {
          it.side == ChatSide.SYSTEM -> null
          it is ChatMessageText -> it.content
          it is ChatMessageFile -> it.content
          else -> null
        }
      }
  val tokens = texts.filter { it.isNotBlank() }.sumOf { TokenEstimate.message(it) }
  return kotlin.math.ceil(tokens * CompactionMemory.scale(modelName)).toInt()
}
