package com.google.ai.edge.gallery.ui.hypr

/** Picks which display frames the sheet is drawn on. */
class FramePacer {
  private var next = 0L

  /** Frames per second to draw at; 0 means every frame of the display. */
  fun fps(generating: Boolean, rippling: Boolean): Int =
    when {
      generating -> SheetTuning.GENERATING_FPS
      rippling -> 0
      else -> SheetTuning.BREATHING_FPS
    }

  /** True if the frame at [now] is one to draw. The schedule does not drift with the display. */
  fun due(now: Long, fps: Int): Boolean {
    if (fps == 0) {
      next = 0L
      return true
    }
    val step = 1_000_000_000L / fps
    if (next == 0L) {
      next = now + step
      return true
    }
    if (now < next - SLACK) return false
    next += step
    if (next <= now) next = now + step
    return true
  }

  /** How long there is no need to watch the display for. */
  fun sleepMillis(now: Long): Long = ((next - now - WAKE_EARLY) / 1_000_000L).coerceAtLeast(0L)

  private companion object {
    const val SLACK = 3_000_000L
    const val WAKE_EARLY = 5_000_000L
  }
}
