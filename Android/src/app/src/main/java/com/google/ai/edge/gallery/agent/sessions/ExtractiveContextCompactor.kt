package com.google.ai.edge.gallery.agent.sessions

import android.util.Log
import com.google.ai.edge.gallery.data.ChatSessionRepository
import com.google.ai.edge.gallery.data.ConfigKeys
import com.google.ai.edge.gallery.data.DEFAULT_MAX_TOKEN
import com.google.ai.edge.gallery.data.Model
import com.google.ai.edge.gallery.proto.ChatMessageProto
import com.google.ai.edge.gallery.proto.ChatSideProto
import com.google.ai.edge.gallery.runtime.LlmConversationInstance
import com.google.ai.edge.gallery.runtime.runtimeHelper
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.ToolManager
import com.google.ai.edge.litertlm.ToolProvider
import javax.inject.Inject
import javax.inject.Singleton
import kotlin.math.ceil
import kotlin.math.floor
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive

private const val TAG = "HYPR"
private const val TRIGGER_RATIO = 0.75
private const val TARGET_RATIO = 0.45
/** Share of the limit the chat must grow by before it is compacted automatically again. */
private const val REGROWTH_RATIO = 0.15
/** Share of the limit the system prompt and tools must leave for history. */
private const val MIN_HISTORY_RATIO = 0.2
/** Above this share of the limit there is no room left to run, so no guard holds compaction back. */
private const val FULL_RATIO = 0.95
/** For a tool whose description cannot be read. */
private const val TOKENS_PER_UNREAD_TOOL = 256

/** The size of the tool descriptions, measured on the text the engine's template is given. */
internal fun toolTokens(tools: List<ToolProvider>): Int {
  if (tools.isEmpty()) return 0
  return try {
    TokenEstimate.of(ToolManager(tools).getToolsDescription().toString())
  } catch (e: Exception) {
    Log.w(TAG, "Could not read the tool descriptions", e)
    tools.size * TOKENS_PER_UNREAD_TOOL
  }
}

/** A stored message as text, or null for one the model never saw. */
internal fun toEntry(message: ChatMessageProto): Entry? {
  val user =
    when (message.side) {
      ChatSideProto.CHAT_SIDE_USER -> true
      ChatSideProto.CHAT_SIDE_MODEL -> false
      else -> return null
    }
  return when (message.messageType) {
    "TEXT",
    "FILE" -> Entry(user, message.seededContent)
    "IMAGE" -> Entry(user, "[image]")
    "AUDIO_CLIP" -> Entry(user, "[audio clip]")
    else -> null
  }
}

/** Whether debug.hypr.thin leaves thinning on, which it does unless it is "0". */
internal fun thinningFrom(value: String): Boolean = value != "0"

/** The setting in force now, from the system property debug.hypr.thin. */
internal fun readThinning(): Boolean =
  thinningFrom(
    runCatching {
        Class.forName("android.os.SystemProperties")
          .getMethod("get", String::class.java)
          .invoke(null, "debug.hypr.thin") as String
      }
      .getOrDefault("")
  )

/**
 * Compacts and gives the conversation the result, unless cancelled on the way. Returns null when
 * there is nothing to shorten.
 */
internal suspend fun compactAndReset(
  entries: List<Entry>,
  budget: Int,
  onStart: () -> Unit,
  thin: Boolean = true,
  reset: (List<Entry>) -> Unit,
): Compacted? {
  val compacted = Compaction.compact(entries, budget, thin = thin)
  if (!compacted.changed) return null
  onStart()
  currentCoroutineContext().ensureActive()
  reset(compacted.history)
  return compacted
}

/** Numbers as ranges, such as "0-3,7", to keep a log line short. */
internal fun ranges(ids: List<Int>): String {
  val parts = mutableListOf<String>()
  var i = 0
  while (i < ids.size) {
    var j = i
    while (j + 1 < ids.size && ids[j + 1] == ids[j] + 1) j++
    parts += if (i == j) "${ids[i]}" else "${ids[i]}-${ids[j]}"
    i = j + 1
  }
  return parts.joinToString(",")
}

/**
 * [ContextCompactor] that shortens the stored chat by rules alone, with no call to the model. Only
 * what the model is given shrinks. It starts from the whole stored chat every time.
 */
@Singleton
class ExtractiveContextCompactor
@Inject
constructor(private val chatSessionRepository: ChatSessionRepository) : ContextCompactor {

  override val algorithm: ContextCompactionAlgorithm = ContextCompactionAlgorithm.EXTRACTIVE

  override val estimatesUnprefilled: Boolean = true

  override suspend fun compactContextIfNeeded(
    sessionId: String,
    model: Model,
    sessionConfig: SessionConfig?,
    onCompactionStart: (() -> Unit)?,
    force: Boolean,
  ): CompactionResult =
    compactContextReportingSize(
        sessionId = sessionId,
        model = model,
        sessionConfig = sessionConfig,
        onCompactionStart = onCompactionStart,
        force = force,
      )
      .result

  override suspend fun compactContextReportingSize(
    sessionId: String,
    model: Model,
    sessionConfig: SessionConfig?,
    onCompactionStart: (() -> Unit)?,
    force: Boolean,
    onlyIfItDoesNotFit: Boolean,
  ): CompactionReport {
    val started = System.nanoTime()
    val notNeeded = CompactionReport(CompactionResult.NOT_NEEDED)
    val instance = model.instance as? LlmConversationInstance ?: return notNeeded
    val limit = limit(model, instance)
    if (limit <= 0) return notNeeded

    val entries =
      chatSessionRepository
        .getAllChatSessions()
        .firstOrNull { it.sessionId == sessionId }
        ?.messagesList
        .orEmpty()
        .mapNotNull(::toEntry)
    val systemInstruction = sessionConfig?.systemInstruction
    val tools = sessionConfig?.tools ?: emptyList()
    val systemText = systemInstruction?.toString().orEmpty()
    val overhead =
      (if (systemText.isEmpty()) 0 else TokenEstimate.message(systemText)) +
        toolTokens(tools)

    // What the engine holds now, to see how far the estimate is out.
    val count = tokenCount(instance)
    val state = CompactionMemory.state(sessionId)
    val held =
      if (state == null) overhead + Compaction.cost(entries)
      else state.contextEstimate + Compaction.cost(entries.drop(state.entryCount))
    if (count > 0) CompactionMemory.noteScale(model.name, count, held)
    val scale = CompactionMemory.scale(model.name)
    val before = if (count > 0) count else ceil(held * scale).toInt()
    if (!force && before <= limit * TRIGGER_RATIO) return notNeeded

    // A chat with no room left has to be compacted whatever the switch and the guards say.
    if (!force && before <= limit * FULL_RATIO) {
      if (onlyIfItDoesNotFit) return notNeeded
      val fixed = ceil(overhead * scale).toInt()
      if (limit - fixed < limit * MIN_HISTORY_RATIO) {
        Log.i(
          TAG,
          "Not compacting: system prompt and tools take about $fixed of $limit tokens, " +
            "too little is left for history",
        )
        return CompactionReport(CompactionResult.NOT_NEEDED, noRoom = true)
      }
      val grown = state?.let { before - it.baseline }
      if (grown != null && grown < limit * REGROWTH_RATIO) {
        Log.i(
          TAG,
          "Not compacting: grown by about $grown tokens since the last compaction, " +
            "needs ${ceil(limit * REGROWTH_RATIO).toInt()}",
        )
        return notNeeded
      }
    }

    val budget = floor(limit * TARGET_RATIO / scale).toInt() - overhead
    val thin = readThinning()
    val compacted =
      compactAndReset(entries, budget, { onCompactionStart?.invoke() }, thin) { history ->
        model.runtimeHelper.resetConversationOrThrow(
          model = model,
          supportImage = sessionConfig?.supportImage ?: false,
          supportAudio = sessionConfig?.supportAudio ?: false,
          systemInstruction = systemInstruction,
          tools = tools,
          enableConversationConstrainedDecoding =
            sessionConfig?.enableConversationConstrainedDecoding ?: false,
          initialMessages =
            history.map {
              if (it.user) Message.user(Contents.of(it.text))
              else Message.model(Contents.of(it.text))
            },
        )
      } ?: return notNeeded

    val after =
      CompactionMemory.State(
        dropped = compacted.dropped,
        contextEstimate = overhead + Compaction.cost(compacted.history),
        entryCount = entries.size,
        scale = scale,
      )
    CompactionMemory.put(sessionId, after)
    Log.i(
      TAG,
      "Compacted: tokens $before to about ${after.contextTokens} of $limit, " +
        "${(System.nanoTime() - started) / 1_000_000} ms, " +
        "kept ${compacted.keptIds.size} units [${ranges(compacted.keptIds)}], " +
        "filled ${compacted.filled} sentences, " +
        "thinning ${if (thin) "on" else "off"}: ${compacted.wordsDropped} words dropped, " +
        "about ${compacted.tokensSaved} tokens saved, " +
        "dropped ${compacted.dropped.size} [${ranges(compacted.dropped.map { it.id })}], " +
        "newest turn cut: ${compacted.cut}",
    )
    return CompactionReport(
      result = CompactionResult.COMPACTED,
      compactedCharCount = compacted.history.sumOf { it.text.length },
      tokensBefore = before,
      tokensAfter = after.contextTokens,
    )
  }

  override fun isTokenLimitReached(
    sessionId: String,
    model: Model,
    sessionConfig: SessionConfig?,
  ): Boolean {
    val instance = model.instance as? LlmConversationInstance ?: return false
    val limit = limit(model, instance)
    return limit > 0 && tokenCount(instance) > limit * TRIGGER_RATIO
  }

  private fun limit(model: Model, instance: LlmConversationInstance): Int =
    instance.contextLimit
      ?: model.getIntConfigValue(key = ConfigKeys.MAX_TOKENS, defaultValue = DEFAULT_MAX_TOKEN)

  private fun tokenCount(instance: LlmConversationInstance): Int =
    try {
      instance.getTokenCount()
    } catch (e: CancellationException) {
      throw e
    } catch (e: Exception) {
      0
    }
}
