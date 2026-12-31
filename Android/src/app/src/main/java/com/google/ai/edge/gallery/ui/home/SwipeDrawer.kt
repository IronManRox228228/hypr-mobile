package com.google.ai.edge.gallery.ui.home

import androidx.compose.animation.core.tween
import androidx.compose.foundation.gestures.AnchoredDraggableState
import androidx.compose.foundation.gestures.DraggableAnchors
import androidx.compose.foundation.gestures.Orientation
import androidx.compose.foundation.gestures.anchoredDraggable
import androidx.compose.foundation.gestures.animateTo
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.offset
import androidx.compose.material3.DrawerDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.input.nestedscroll.NestedScrollConnection
import androidx.compose.ui.input.nestedscroll.NestedScrollSource
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.dismiss
import androidx.compose.ui.semantics.paneTitle
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.Velocity
import androidx.compose.ui.unit.dp
import kotlin.math.roundToInt

/** A flick faster than this, in dp a second, decides where the drawer goes. */
private const val FLICK_DP = 400

/**
 * The home screen's drawer. Unlike Material's, it opens on a swipe anywhere on the screen, and
 * content that scrolls sideways hands the swipe over once it is at its start.
 *
 * Its position is how far it is open, in pixels: 0 when closed, its width when open. Positive drags
 * open it, which is to the right in left-to-right layouts and to the left in right-to-left ones.
 */
class SwipeDrawerState {
  internal val drag = AnchoredDraggableState(false)
  internal var width by mutableFloatStateOf(0f)

  val isOpen: Boolean
    get() = drag.targetValue

  internal val shown: Float
    get() = if (drag.offset.isNaN()) 0f else drag.offset

  internal fun resize(width: Float) {
    if (width == this.width || width <= 0f) return
    this.width = width
    drag.updateAnchors(
      DraggableAnchors {
        false at 0f
        true at width
      }
    )
  }

  suspend fun open() = drag.animateTo(true, tween(256))

  suspend fun close() = drag.animateTo(false, tween(256))
}

/** Where a drawer let go at [shown] of its [width] goes: true for open. */
fun settlesOpen(shown: Float, width: Float, velocity: Float, flick: Float): Boolean =
  when {
    velocity >= flick -> true
    velocity <= -flick -> false
    else -> shown > width / 2
  }

/**
 * Takes the sideways movement that scrollable content leaves over, which it does at its start, and
 * gives it to the drawer. [forward] turns a movement to the right into movement towards open.
 */
class DrawerScrollConnection(
  private val shown: () -> Float,
  private val width: () -> Float,
  private val drag: (Float) -> Float,
  private val settle: suspend (open: Boolean) -> Unit,
  private val forward: Float,
  private val flick: Float,
) : NestedScrollConnection {
  override fun onPreScroll(available: Offset, source: NestedScrollSource): Offset {
    // While the drawer is part way, a swipe back closes it before the content moves.
    val delta = available.x * forward
    if (source != NestedScrollSource.UserInput || delta >= 0f || shown() <= 0f) return Offset.Zero
    return Offset(drag(delta) * forward, 0f)
  }

  override fun onPostScroll(
    consumed: Offset,
    available: Offset,
    source: NestedScrollSource,
  ): Offset {
    // A fling does not open the drawer, only a finger on the screen.
    val delta = available.x * forward
    if (source != NestedScrollSource.UserInput || delta <= 0f || width() <= 0f) return Offset.Zero
    return Offset(drag(delta) * forward, 0f)
  }

  override suspend fun onPreFling(available: Velocity): Velocity {
    val at = shown()
    if (at <= 0f || at >= width()) return Velocity.Zero
    settle(settlesOpen(at, width(), available.x * forward, flick))
    return available
  }
}

/** [drawer] slides over [content] from the start edge. */
@Composable
fun SwipeDrawer(
  state: SwipeDrawerState,
  drawerTitle: String,
  onClose: () -> Unit,
  drawer: @Composable () -> Unit,
  content: @Composable () -> Unit,
) {
  val forward = if (LocalLayoutDirection.current == LayoutDirection.Rtl) -1f else 1f
  val flick = with(LocalDensity.current) { FLICK_DP.dp.toPx() }
  val connection =
    remember(state, forward, flick) {
      DrawerScrollConnection(
        shown = { state.shown },
        width = { state.width },
        drag = { state.drag.dispatchRawDelta(it) },
        settle = { if (it) state.open() else state.close() },
        forward = forward,
        flick = flick,
      )
    }
  val closed by remember(state) { derivedStateOf { state.shown <= 0f } }
  val scrim = DrawerDefaults.scrimColor

  Box(
    Modifier.fillMaxSize()
      .anchoredDraggable(state.drag, Orientation.Horizontal)
      .nestedScroll(connection)
  ) {
    content()
    if (!closed) {
      Box(
        Modifier.fillMaxSize()
          .drawBehind {
            drawRect(scrim, alpha = (state.shown / state.width).coerceIn(0f, 1f))
          }
          .pointerInput(onClose) { detectTapGestures { onClose() } }
      )
    }
    Box(
      // Start-relative, so this mirrors in right-to-left layouts.
      Modifier.offset {
          val width = if (state.width > 0f) state.width else 10_000f
          IntOffset((state.shown - width).roundToInt(), 0)
        }
        .onSizeChanged { state.resize(it.width.toFloat()) }
        .then(
          if (closed) Modifier.clearAndSetSemantics {}
          else
            Modifier.semantics {
              paneTitle = drawerTitle
              dismiss {
                onClose()
                true
              }
            }
        )
    ) {
      drawer()
    }
  }
}
