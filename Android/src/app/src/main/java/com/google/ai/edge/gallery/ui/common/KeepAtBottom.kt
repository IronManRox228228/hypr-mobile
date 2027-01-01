package com.google.ai.edge.gallery.ui.common

import androidx.compose.foundation.ScrollState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.runtime.snapshotFlow
import androidx.compose.runtime.snapshots.Snapshot
import kotlinx.coroutines.flow.takeWhile
import kotlinx.coroutines.withTimeoutOrNull

/** What changes under a reply when it ends: the speed lines appear, and the buttons. */
data class ReplyEnd(val inProgress: Boolean, val prefillLine: String, val decodeLine: String)

/**
 * A reader who is at the bottom of [scroll] when a reply ends is kept there, without an animation,
 * so that what appears under the reply is not below the edge. Anyone else is not moved.
 */
@Composable
fun KeepAtBottomWhenReplyEnds(end: ReplyEnd, scroll: ScrollState) {
  val last = remember { arrayOfNulls<ReplyEnd>(1) }
  // Read before what has just changed is laid out.
  val atBottom = remember(end) { Snapshot.withoutReadObservation { !scroll.canScrollForward } }
  LaunchedEffect(end) {
    val before = last[0]
    last[0] = end
    // Nothing ends on first sight, or when a reply starts.
    if (before == null || (end.inProgress && !before.inProgress) || !atBottom) return@LaunchedEffect
    // The end of the reply takes a few frames to be laid out. A touch ends this.
    withTimeoutOrNull(1000) {
      snapshotFlow { scroll.maxValue }
        .takeWhile { !scroll.isScrollInProgress }
        .collect { scroll.scrollTo(it) }
    }
  }
}
