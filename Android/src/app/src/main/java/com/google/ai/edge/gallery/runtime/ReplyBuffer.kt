package com.google.ai.edge.gallery.runtime

private const val CHUNK_INTERVAL_MS = 500L

/** How often a reply reaches the screen. */
enum class ShowMode {
  /** Every token. */
  TOKEN,
  /** At most every [CHUNK_INTERVAL_MS], and once at the end. */
  CHUNK,
  /** Only when the reply is finished. */
  END;

  companion object {
    /** The mode asked for by a value of debug.hypr.show. */
    fun fromProperty(value: String): ShowMode =
      when (value) {
        "token" -> TOKEN
        "end" -> END
        else -> CHUNK
      }
  }
}

/** The mode in force now, from the system property debug.hypr.show. */
fun readShowMode(): ShowMode = ShowMode.fromProperty(readProperty("debug.hypr.show"))

/** Whether debug.hypr.markdown asks for formatting while a reply is written. It is "end" if unset. */
fun readMarkdownLive(): Boolean = readProperty("debug.hypr.markdown") == "live"

private fun readProperty(name: String): String =
  runCatching {
      Class.forName("android.os.SystemProperties")
        .getMethod("get", String::class.java)
        .invoke(null, name) as String
    }
    .getOrDefault("")

/** A run of reply text, or of thinking when [thinking] is not null. */
data class ReplyPiece(val text: String, val thinking: String?)

/**
 * Holds the tokens of a reply until the screen is due for them. Nothing but an append happens to a
 * token in between.
 *
 * @param onFirstToken Called once, when the engine has produced its first token.
 */
class ReplyBuffer(
  private val mode: ShowMode,
  private val onFirstToken: () -> Unit = {},
  private val clockMs: () -> Long = { System.nanoTime() / 1_000_000 },
) {
  private class Run(val isThinking: Boolean) {
    val text = StringBuilder()
  }

  private val runs = mutableListOf<Run>()
  private var started = false
  private var lastDueMs = 0L

  /**
   * Adds a token. Returns true when the screen is due for an update. The end of the reply is always
   * due, which is for the caller to see to.
   */
  @Synchronized
  fun add(text: String, thinking: String?): Boolean {
    val isThinking = !thinking.isNullOrEmpty()
    val added = if (isThinking) thinking.orEmpty() else text
    if (added.isEmpty()) return false
    val run =
      runs.lastOrNull()?.takeIf { it.isThinking == isThinking } ?: Run(isThinking).also(runs::add)
    run.text.append(added)
    val isFirst = !started
    if (isFirst) {
      started = true
      onFirstToken()
    }
    return when (mode) {
      ShowMode.TOKEN -> true
      ShowMode.CHUNK -> {
        val now = clockMs()
        (isFirst || now - lastDueMs >= CHUNK_INTERVAL_MS).also { if (it) lastDueMs = now }
      }
      ShowMode.END -> false
    }
  }

  /**
   * Hands what has not been shown yet to [show], in order. A second caller waits until the first has
   * shown its share, so a stopped reply cannot come out of order.
   */
  @Synchronized
  fun drain(show: (ReplyPiece) -> Unit) {
    val pending = runs.toList()
    runs.clear()
    for (run in pending) {
      val text = run.text.toString()
      show(if (run.isThinking) ReplyPiece("", text) else ReplyPiece(text, null))
    }
  }
}
