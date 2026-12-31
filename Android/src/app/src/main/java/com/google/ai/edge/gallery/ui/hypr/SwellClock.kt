package com.google.ai.edge.gallery.ui.hypr

/**
 * The swell's own time, which follows the frames' while it runs. It slows smoothly to a stop when a
 * reply starts and speeds up again from the same place when it ends, so the dots never jump.
 */
class SwellClock {
  var nanos = 0L
    private set

  /** How far up to speed, from 0 to 1, changing evenly in time. */
  private var run = 1f

  /** How fast the swell's time passes, from 0 to 1: [run] with both ends rounded off. */
  val rate: Float
    get() = run * run * (3f - 2f * run)

  val stopped: Boolean
    get() = run == 0f

  /** Lets [elapsed] nanoseconds pass, slowing down if [stopping] and speeding up if not. */
  fun advance(elapsed: Long, stopping: Boolean) {
    // A long stall is not caught up with.
    val passed = elapsed.coerceIn(0L, MAX_STEP_NANOS)
    val before = rate
    val change = passed.toFloat() / SheetTuning.RAMP_NANOS
    run = (run + if (stopping) -change else change).coerceIn(0f, 1f)
    // Sums of frame times leave a rounding error behind, which would never count as stopped.
    if (run < 1e-4f) run = 0f
    nanos += ((before + rate) / 2.0 * passed).toLong()
  }

  private companion object {
    const val MAX_STEP_NANOS = 100_000_000L
  }
}
