package com.google.ai.edge.gallery.ui.hypr

import android.content.Context
import android.graphics.Paint
import android.os.PowerManager
import android.provider.Settings
import android.util.Log
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Spacer
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.compositionLocalOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.layout.boundsInRoot
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.positionInRoot
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import kotlin.math.exp
import kotlin.math.hypot
import kotlinx.coroutines.flow.collectLatest

/**
 * The dot sheet behind this part of the screen, or null on a panel (message box, card, dialog,
 * sheet, menu, drawer) and on screens without one. A control only moves the sheet it can see here.
 */
val LocalSheet = compositionLocalOf<SheetHost?> { null }

/** The sheet lies still while a model is generating. */
object SheetStill {
  private var generating by mutableIntStateOf(0)

  val isGenerating: Boolean
    get() = generating > 0

  fun begin() {
    generating++
  }

  fun end() {
    generating = (generating - 1).coerceAtLeast(0)
  }
}

/** Keeps the sheet still while [active] is true. */
@Composable
fun StillWhile(active: Boolean) {
  DisposableEffect(active) {
    if (active) SheetStill.begin()
    onDispose { if (active) SheetStill.end() }
  }
}

private val SPACING = 8.dp
private const val DOT_COLOR = 0xFF62636B.toInt()
// Dot sizes in dp. The second is the size at rest.
private val SIZES = floatArrayOf(0.6f, 0.85f, 1.15f, 1.5f)
private const val TAG = "HyprSheet"
private const val MAX_PANELS = 32
private const val STEP_NANOS = 1_000_000_000L / SheetSim.STEPS_PER_SECOND

class SheetHost(private val mayMove: () -> Boolean) {
  val sim = SheetSim()
  var origin = Offset.Zero
  var wake by mutableIntStateOf(0)
    private set

  /** Read only while drawing, so a new value redraws the dots and recomposes nothing. */
  private var frame by mutableIntStateOf(0)

  private val panelKeys = arrayOfNulls<Any>(MAX_PANELS)
  private val panels = FloatArray(MAX_PANELS * 4)
  private var panelsChanged = true
  private var pushX = FloatArray(0)
  private var pushY = FloatArray(0)
  private val points = Array(SIZES.size) { FloatArray(0) }
  private val counts = IntArray(SIZES.size)
  private val paints by lazy {
    Array(SIZES.size) {
      Paint().apply {
        color = DOT_COLOR
        strokeCap = Paint.Cap.SQUARE
        isAntiAlias = true
      }
    }
  }
  private var spacing = 0f
  private var draws = 0

  /** [bounds] is in root coordinates. */
  fun press(bounds: Rect) {
    if (spacing <= 0f || !mayMove()) return
    val r = bounds.translate(-origin.x, -origin.y)
    sim.press(r.left / spacing + 1, r.top / spacing + 1, r.right / spacing + 1, r.bottom / spacing + 1)
    wake++
  }

  fun release() {
    if (!sim.holding) return
    sim.release()
    wake++
  }

  fun cancel() {
    if (!sim.holding) return
    sim.cancel()
    wake++
  }

  fun rest() {
    sim.reset()
    alpha = 1f
    frame++
  }

  private var alpha = 1f

  /**
   * Runs the physics steps that fit into the time owed and returns the rest of it. The sheet is
   * drawn that far between the last two steps, so it moves smoothly at any display rate while the
   * ripples keep the same speed.
   */
  fun advance(owed: Long): Long {
    var left = owed
    while (left >= STEP_NANOS) {
      sim.step()
      left -= STEP_NANOS
    }
    alpha = if (sim.moving) left.toFloat() / STEP_NANOS else 1f
    frame++
    return left
  }

  /** Dots make way for the panels that lie on the sheet. */
  fun setPanel(key: Any, bounds: Rect?) {
    var slot = panelKeys.indexOf(key)
    if (slot < 0) {
      if (bounds == null) return
      slot = panelKeys.indexOf(null)
      if (slot < 0) return
      panelKeys[slot] = key
    }
    val at = slot * 4
    if (bounds == null) {
      panelKeys[slot] = null
      panels.fill(0f, at, at + 4)
    } else {
      val l = bounds.left - origin.x
      val t = bounds.top - origin.y
      val r = bounds.right - origin.x
      val b = bounds.bottom - origin.y
      if (panels[at] == l && panels[at + 1] == t && panels[at + 2] == r && panels[at + 3] == b) return
      panels[at] = l
      panels[at + 1] = t
      panels[at + 2] = r
      panels[at + 3] = b
    }
    panelsChanged = true
    frame++
  }

  private fun computePush(density: Float) {
    pushX.fill(0f)
    pushY.fill(0f)
    val reach = 34f * density
    for (slot in 0 until MAX_PANELS) {
      if (panelKeys[slot] == null) continue
      val l = panels[slot * 4]
      val t = panels[slot * 4 + 1]
      val r = panels[slot * 4 + 2]
      val b = panels[slot * 4 + 3]
      val firstColumn = ((l - reach) / spacing).toInt().coerceAtLeast(0)
      val lastColumn = ((r + reach) / spacing + 2).toInt().coerceAtMost(sim.columns - 1)
      val firstRow = ((t - reach) / spacing).toInt().coerceAtLeast(0)
      val lastRow = ((b + reach) / spacing + 2).toInt().coerceAtMost(sim.rows - 1)
      for (j in firstRow..lastRow) for (i in firstColumn..lastColumn) {
        val x = (i - 1) * spacing
        val y = (j - 1) * spacing
        val dx = if (x < l) x - l else if (x > r) x - r else 0f
        val dy = if (y < t) y - t else if (y > b) y - b else 0f
        val d = hypot(dx, dy)
        if (d > 0f && d < reach) {
          val f = 5f * density * exp(-d / (11f * density)) / d
          pushX[j * sim.columns + i] += dx * f
          pushY[j * sim.columns + i] += dy * f
        }
      }
    }
  }

  fun draw(scope: DrawScope) =
    with(scope) {
      frame // Subscribes this draw to new frames.
      spacing = SPACING.toPx()
      val columns = (size.width / spacing).toInt() + 3
      val rows = (size.height / spacing).toInt() + 3
      if (columns != sim.columns || rows != sim.rows) {
        sim.resize(columns, rows)
        pushX = FloatArray(columns * rows)
        pushY = FloatArray(columns * rows)
        for (s in SIZES.indices) points[s] = FloatArray(columns * rows * 2)
        panelsChanged = true
      }
      if (panelsChanged) {
        computePush(density)
        panelsChanged = false
      }
      counts.fill(0)
      val bend = 5f * density
      for (j in 1 until rows - 1) for (i in 1 until columns - 1) {
        val k = j * columns + i
        val dot = 0.85f + sim.heightAt(k, alpha) * 0.4f
        val s = if (dot < 0.72f) 0 else if (dot < 1f) 1 else if (dot < 1.32f) 2 else 3
        val at = counts[s]
        points[s][at] = (i - 1) * spacing + pushX[k] + (sim.heightAt(k - 1, alpha) - sim.heightAt(k + 1, alpha)) * bend
        points[s][at + 1] = (j - 1) * spacing + pushY[k] + (sim.heightAt(k - columns, alpha) - sim.heightAt(k + columns, alpha)) * bend
        counts[s] = at + 2
      }
      drawIntoCanvas { canvas ->
        for (s in SIZES.indices) {
          paints[s].strokeWidth = SIZES[s] * density
          canvas.nativeCanvas.drawPoints(points[s], 0, counts[s], paints[s])
        }
      }
      // For proving on a phone that nothing draws at rest, release builds included:
      // adb shell setprop log.tag.HyprSheet DEBUG
      if (Log.isLoggable(TAG, Log.DEBUG)) Log.d(TAG, "draw ${++draws}")
    }
}

/** False with battery saver on, or with animations turned off in the system settings. */
private fun systemAllowsMotion(context: Context): Boolean =
  !context.getSystemService(PowerManager::class.java).isPowerSaveMode &&
    Settings.Global.getFloat(context.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f) !=
      0f

/** A black screen with the dot sheet behind [content]. */
@Composable
fun HyprSheetHost(modifier: Modifier = Modifier, content: @Composable () -> Unit) {
  val context = LocalContext.current
  val host =
    remember(context) {
      SheetHost(mayMove = { !SheetStill.isGenerating && systemAllowsMotion(context) })
    }
  LaunchedEffect(host) {
    snapshotFlow { host.wake to SheetStill.isGenerating }
      .collectLatest { (_, generating) ->
        if (generating) {
          if (host.sim.moving || host.sim.holding) host.rest()
          return@collectLatest
        }
        var last = 0L
        var owed = 0L
        while (host.sim.moving) {
          // One draw for every frame of the display, whatever its rate.
          withFrameNanos { now ->
            // The first frame runs one step. A long stall is not caught up with.
            val passed = if (last == 0L) STEP_NANOS else (now - last).coerceAtMost(STEP_NANOS * 3)
            last = now
            owed = host.advance(owed + passed)
          }
        }
      }
  }
  Box(
    modifier
      .background(MaterialTheme.colorScheme.background)
      .onGloballyPositioned { host.origin = it.positionInRoot() },
    propagateMinConstraints = true,
  ) {
    Spacer(Modifier.matchParentSize().graphicsLayer().drawBehind { host.draw(this) })
    CompositionLocalProvider(LocalSheet provides host, content = content)
  }
}

/** Registers a panel lying on the sheet, so that the dots make way for it. */
@Composable
fun Modifier.sheetPanel(): Modifier {
  val host = LocalSheet.current ?: return this
  val key = remember { Any() }
  DisposableEffect(host, key) { onDispose { host.setPanel(key, null) } }
  return onGloballyPositioned { host.setPanel(key, it.boundsInRoot()) }
}
