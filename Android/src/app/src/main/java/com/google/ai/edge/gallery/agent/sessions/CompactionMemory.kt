package com.google.ai.edge.gallery.agent.sessions

import java.util.concurrent.ConcurrentHashMap

/**
 * What is known about the compacted chats, for as long as the app runs: what was dropped, and how
 * large the model's context is while the engine cannot yet say. Nothing here is saved, and the
 * stored chat is never changed.
 */
object CompactionMemory {
  /**
   * @property contextEstimate Estimated tokens the model is given, system prompt and tools included.
   * @property entryCount How many stored messages that covers.
   * @property scale The engine's count over the estimate, as last seen.
   */
  class State(
    val dropped: List<DroppedUnit>,
    val contextEstimate: Int,
    val entryCount: Int,
    val scale: Double,
  ) {
    internal val used: MutableSet<Int> = ConcurrentHashMap.newKeySet()
    @Volatile internal var checked = false

    /** [contextEstimate] corrected by [scale]. */
    val contextTokens: Int
      get() = kotlin.math.ceil(contextEstimate * scale).toInt()

    /** The size of the compacted context, from which later growth is counted. */
    @Volatile
    var baseline: Int = contextTokens
      private set

    /**
     * Takes the size of the compacted context from the engine's count after the first reply, of
     * which the exchange itself is about [exchangeEstimate] tokens. It is never taken as smaller
     * than the estimate.
     */
    fun learnBaseline(engineCount: Int, exchangeEstimate: Int) {
      if (engineCount <= 0) return
      val size = engineCount - kotlin.math.ceil(exchangeEstimate * scale).toInt()
      baseline = size.coerceAtLeast(contextTokens)
    }
  }

  private val states = ConcurrentHashMap<String, State>()
  private val scales = ConcurrentHashMap<String, Double>()

  fun state(sessionId: String): State? = states[sessionId]

  fun put(sessionId: String, state: State) {
    states[sessionId] = state
  }

  fun forget(sessionId: String) {
    states.remove(sessionId)
  }

  fun clear() {
    states.clear()
    scales.clear()
  }

  /** How far the estimate was out for [modelName]. Never below 1, so that it stays cautious. */
  fun scale(modelName: String): Double = scales[modelName] ?: 1.0

  fun noteScale(modelName: String, engineCount: Int, estimate: Int) {
    if (engineCount > 0 && estimate > 0) {
      scales[modelName] = (engineCount.toDouble() / estimate).coerceIn(1.0, 2.0)
    }
  }

  /**
   * [query] as the model should get it: in a compacted chat, with the dropped pieces it is about
   * ahead of it. A piece is added once in one compacted context. [added] hears which.
   */
  fun withLookup(sessionId: String, query: String, added: (List<DroppedUnit>) -> Unit = {}): String {
    val state = states[sessionId] ?: return query
    val found = Lookup.find(query, state.dropped, state.used)
    if (found.isEmpty()) return query
    found.forEach { state.used += it.id }
    added(found)
    return Lookup.before(query, found)
  }
}
