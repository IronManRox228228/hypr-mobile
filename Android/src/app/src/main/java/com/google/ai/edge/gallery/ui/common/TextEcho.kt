package com.google.ai.edge.gallery.ui.common

/**
 * For a text box that keeps its own text and also reports it to an owner that hands it back. The
 * text coming back can be some letters behind the box, and writing it into the box then loses the
 * letters typed since. This tells such an echo from a change the owner made itself.
 */
class TextEcho(initial: String) {
  /** What the owner holds once everything sent to it has come back. */
  private var latest = initial

  /** Sent and not yet seen to come back, oldest first. */
  private val pending = ArrayDeque<String>()

  /** The box holds [text]. True if that is news to the owner, who should be sent it. */
  fun typed(text: String): Boolean {
    if (text == latest) return false
    latest = text
    pending.addLast(text)
    return true
  }

  /**
   * The owner now holds [value], and the box [shown]. Returns the text to write into the box, or
   * null to leave it, its cursor and the keyboard's composing text alone.
   */
  fun arrived(value: String, shown: String): String? {
    if (value == latest) {
      pending.clear()
      return null
    }
    val at = pending.indexOf(value)
    if (at >= 0) {
      // An echo. Those sent before it will not come back any more.
      repeat(at + 1) { pending.removeFirst() }
      return null
    }
    pending.clear()
    latest = value
    return value.takeIf { it != shown }
  }
}
