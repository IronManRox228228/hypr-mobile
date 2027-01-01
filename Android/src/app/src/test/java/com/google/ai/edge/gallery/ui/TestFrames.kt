package com.google.ai.edge.gallery.ui

import android.os.Looper
import androidx.compose.runtime.BroadcastFrameClock
import androidx.compose.runtime.Recomposer
import androidx.compose.runtime.snapshots.Snapshot
import java.time.Duration
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import org.robolectric.Shadows.shadowOf

/**
 * Recomposes by hand. Compose's own frames come from an object that lives as long as the JVM, so
 * under Robolectric they can stop after the first test that used them, and a change of state then
 * never reaches the screen. Give [recomposer] to `setContent` and call [run] after a change.
 */
internal class TestFrames {
  private val clock = BroadcastFrameClock()
  private val scope = CoroutineScope(Dispatchers.Unconfined + clock)
  private var now = 0L
  val recomposer = Recomposer(scope.coroutineContext)

  init {
    scope.launch { recomposer.runRecomposeAndApplyChanges() }
  }

  /** Runs about a second of frames. */
  fun run() {
    repeat(60) {
      Snapshot.sendApplyNotifications()
      now += 16_000_000
      clock.sendFrame(now)
      shadowOf(Looper.getMainLooper()).idleFor(Duration.ofMillis(16))
    }
  }

  fun close() {
    recomposer.cancel()
    scope.cancel()
  }
}
