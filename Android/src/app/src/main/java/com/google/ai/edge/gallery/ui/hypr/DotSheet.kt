package com.google.ai.edge.gallery.ui.hypr

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.database.ContentObserver
import android.graphics.Paint
import android.os.Handler
import android.os.Looper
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
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.runtime.staticCompositionLocalOf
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
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.layout.positionInRoot
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.repeatOnLifecycle
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.hypot
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.flow.first

/**
 * The dot sheet behind this part of the screen, or null on a panel (message box, card, dialog,
 * sheet, menu, drawer) and on screens without one. A control only moves the sheet it can see here.
 */
val LocalSheet = compositionLocalOf<SheetHost?> { null }

/** The app's one sheet, which every screen with dots shows a part of. */
private val LocalAppSheet = staticCompositionLocalOf<SheetHost?> { null }

/** True inside a screen that already draws the sheet. */
private val LocalSheetDrawn = compositionLocalOf { false }

/**
 * Whether a model is generating. Nothing on screen animates then: presses add no ripples, the sheet
 * comes to a stop, loaders stand still and whatever appears or scrolls by itself does so at once.
 */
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

/** Marks a reply as being generated while [active] is true. */
@Composable
fun StillWhile(active: Boolean) {
  DisposableEffect(active) {
    if (active) SheetStill.begin()
    onDispose { if (active) SheetStill.end() }
  }
}

private val SPACING = 8.dp
// Dots are drawn in this many sizes, one drawPoints call each.
private const val SIZE_STEPS = 16
private const val SIZE_STEP_DP =
  (SheetTuning.MAX_SIZE_DP - SheetTuning.MIN_SIZE_DP) / (SIZE_STEPS - 1)
private const val TAG = "HyprSheet"
private const val OFF_TAG = "HyprSheetOff"
private const val MAX_PANELS = 64
private const val STEP_NANOS = 1_000_000_000L / SheetSim.STEPS_PER_SECOND

/**
 * The state of the sheet: ripples, swell and the room made for panels. The grid covers the window,
 * and all bounds are in root coordinates, so it stays where it is while screens change over it.
 */
class SheetHost(private val mayMove: () -> Boolean) {
  val sim = SheetSim()
  private val swell = Swell()
  private val clock = SwellClock()
  private val colours = ColourField()

  var wake by mutableIntStateOf(0)
    private set

  /** Screens showing the sheet. Nothing is animated while there are none. */
  var screens by mutableIntStateOf(0)

  /** False with battery saver on, animations turned off, or the sheet disabled for a measurement. */
  var animated by mutableStateOf(true)

  /** Read only while drawing, so a new value redraws the dots and recomposes nothing. */
  private var frame by mutableIntStateOf(0)

  private val panelKeys = arrayOfNulls<Any>(MAX_PANELS)
  private val panels = FloatArray(MAX_PANELS * 4)
  private var panelsChanged = true
  /** Counts the changes of the panels, to wake a stopped sheet. */
  private var panelChanges by mutableIntStateOf(0)
  private var targetX = FloatArray(0)
  private var targetY = FloatArray(0)
  private var pushX = FloatArray(0)
  private var pushY = FloatArray(0)
  private var easing = false
  private val points = Array(SIZE_STEPS) { FloatArray(0) }
  private val counts = IntArray(SIZE_STEPS)
  // For the coloured screen, whose dots are drawn by size and colour: each dot's place and group,
  // and then all places sorted by group.
  private var places = FloatArray(0)
  private var groups = IntArray(0)
  private var sorted = FloatArray(0)
  private val ends = IntArray(SIZE_STEPS * DotPalette.colours.size)
  private val colourPaint by lazy {
    Paint().apply {
      strokeCap = Paint.Cap.SQUARE
      isAntiAlias = true
    }
  }
  private val paints by lazy {
    Array(SIZE_STEPS) {
      Paint().apply {
        color = DotPalette.dot(coloured = false, 0)
        strokeCap = Paint.Cap.SQUARE
        isAntiAlias = true
      }
    }
  }
  private var spacing = 0f
  private var density = 1f
  private var alpha = 1f
  private var owed = 0L
  private var last = 0L
  private var stepping = false
  private var draws = 0

  /** Fits the grid to a window of [width] by [height] pixels. */
  fun resize(width: Int, height: Int, density: Float) {
    this.density = density
    spacing = SPACING.value * density
    val columns = (width / spacing).toInt() + 3
    val rows = (height / spacing).toInt() + 3
    if (columns == sim.columns && rows == sim.rows) return
    sim.resize(columns, rows)
    swell.resize(columns, rows, SPACING.value)
    swell.moveTo(clock.nanos)
    colours.resize(columns, rows, SPACING.value)
    places = FloatArray(columns * rows * 2)
    groups = IntArray(columns * rows)
    sorted = FloatArray(columns * rows * 2)
    targetX = FloatArray(columns * rows)
    targetY = FloatArray(columns * rows)
    pushX = FloatArray(columns * rows)
    pushY = FloatArray(columns * rows)
    for (s in 0 until SIZE_STEPS) points[s] = FloatArray(columns * rows * 2)
    panelsChanged = true
    panelChanges++
    frame++
  }

  fun press(bounds: Rect) {
    if (spacing <= 0f || !animated || !mayMove()) return
    sim.press(
      bounds.left / spacing + 1,
      bounds.top / spacing + 1,
      bounds.right / spacing + 1,
      bounds.bottom / spacing + 1,
    )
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

  /** Flattens the sheet, for when it may not animate. */
  fun rest() {
    sim.reset()
    alpha = 1f
    stepping = false
    owed = 0L
    last = 0L
    frame++
  }

  /**
   * Brings the sheet to the frame time [now]. The ripples' physics run at a fixed step, and the
   * sheet is drawn part of the way between the last two, so ripples keep their speed at any rate.
   */
  fun tick(now: Long) {
    val passed = if (last == 0L) 0L else now - last
    last = now
    val generating = !mayMove()
    val before = clock.rate
    clock.advance(passed, stopping = generating)
    // A ripple settles as the swell stops.
    if (generating) {
      if (clock.stopped) sim.reset() else if (before > 0f) sim.damp(clock.rate / before)
    }
    if (sim.moving) {
      // The first frame of a ripple runs one step. A long stall is not caught up with.
      owed += if (stepping) passed.coerceAtMost(STEP_NANOS * 3) else STEP_NANOS
      while (owed >= STEP_NANOS) {
        sim.step()
        owed -= STEP_NANOS
      }
      stepping = sim.moving
      alpha = if (stepping) owed.toFloat() / STEP_NANOS else 1f
    } else {
      stepping = false
      owed = 0L
      alpha = 1f
    }
    swell.moveTo(clock.nanos)
    updateTarget()
    if (generating && clock.stopped) {
      pushToTarget()
      // The time until the next tick is not passed on to the swell.
      last = 0L
    } else if (easing) {
      ease(passed / 1e9f)
    }
    frame++
  }

  /** True while a reply is being generated and everything has come to a stop. */
  val paused: Boolean
    get() = !mayMove() && clock.stopped && !sim.moving

  /** Counts the redraws asked for. */
  internal val redraws: Int
    get() = frame

  /**
   * Animates the sheet until cancelled, taking frames from [nextFrame]. While [paused] it asks for
   * none, and only redraws when a panel has changed.
   */
  suspend fun animate(pacer: FramePacer, nextFrame: suspend ((Long) -> Unit) -> Unit) {
    while (true) {
      if (paused) {
        snapshotFlow { panelChanges }.first { panelsChanged }
        updateTarget()
        pushToTarget()
        frame++
        delay(SheetTuning.STILL_REDRAW_MILLIS)
      } else {
        val fps = pacer.fps(sim.moving)
        if (fps > 0) delay(pacer.sleepMillis(System.nanoTime()))
        nextFrame { now -> if (pacer.due(now, fps)) tick(now) }
      }
    }
  }

  /** Moves the dots around the panels at once. */
  private fun pushToTarget() {
    targetX.copyInto(pushX)
    targetY.copyInto(pushY)
    easing = false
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
      val l = bounds.left
      val t = bounds.top
      val r = bounds.right
      val b = bounds.bottom
      if (panels[at] == l && panels[at + 1] == t && panels[at + 2] == r && panels[at + 3] == b) return
      panels[at] = l
      panels[at + 1] = t
      panels[at + 2] = r
      panels[at + 3] = b
    }
    panelsChanged = true
    panelChanges++
    // An animated sheet picks this up with its next frame.
    if (!animated) frame++
  }

  private fun updateTarget() {
    if (!panelsChanged || spacing <= 0f) return
    panelsChanged = false
    easing = true
    targetX.fill(0f)
    targetY.fill(0f)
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
          targetX[j * sim.columns + i] += dx * f
          targetY[j * sim.columns + i] += dy * f
        }
      }
    }
  }

  private fun ease(seconds: Float) {
    val part = 1f - exp(-seconds / SheetTuning.PUSH_EASE_SECONDS)
    var far = 0f
    for (k in pushX.indices) {
      pushX[k] += (targetX[k] - pushX[k]) * part
      pushY[k] += (targetY[k] - pushY[k]) * part
      far = maxOf(far, abs(targetX[k] - pushX[k]), abs(targetY[k] - pushY[k]))
    }
    easing = far > 0.1f
  }

  /**
   * Draws the part of the sheet behind a screen whose top left corner is at [origin], its dots in
   * colour if [coloured] and grey if not.
   */
  fun draw(scope: DrawScope, origin: Offset, coloured: Boolean) =
    with(scope) {
      frame // Subscribes this draw to new frames.
      val columns = sim.columns
      val rows = sim.rows
      if (columns == 0) return@with
      val moves = animated
      if (!moves) {
        updateTarget()
        pushToTarget()
      }
      counts.fill(0)
      var dots = 0
      if (coloured) {
        ends.fill(0)
        colours.moveTo(clock.nanos)
      }
      val bend = 5f * density
      val move = SheetTuning.MOVE_DP * density
      for (j in 1 until rows - 1) for (i in 1 until columns - 1) {
        val k = j * columns + i
        var size = SheetTuning.STILL_SIZE_DP
        var x = (i - 1) * spacing + pushX[k]
        var y = (j - 1) * spacing + pushY[k]
        if (moves) {
          swell.at(i, j)
          size = SheetTuning.sizeFor(swell.height)
          x += swell.x * move
          y += swell.y * move
        }
        size += sim.heightAt(k, alpha) * 0.4f
        x += (sim.heightAt(k - 1, alpha) - sim.heightAt(k + 1, alpha)) * bend
        y += (sim.heightAt(k - columns, alpha) - sim.heightAt(k + columns, alpha)) * bend
        val s =
          ((size - SheetTuning.MIN_SIZE_DP) / SIZE_STEP_DP + 0.5f).toInt().coerceIn(0, SIZE_STEPS - 1)
        if (coloured) {
          val group = s * DotPalette.colours.size + colours.at(i, j)
          places[dots * 2] = x - origin.x
          places[dots * 2 + 1] = y - origin.y
          groups[dots++] = group
          ends[group] += 2
        } else {
          val at = counts[s]
          points[s][at] = x - origin.x
          points[s][at + 1] = y - origin.y
          counts[s] = at + 2
        }
      }
      drawIntoCanvas { canvas ->
        val native = canvas.nativeCanvas
        native.save()
        native.clipRect(0f, 0f, size.width, size.height)
        if (coloured) {
          drawColoured(native, dots)
        } else {
          for (s in 0 until SIZE_STEPS) {
            paints[s].strokeWidth = (SheetTuning.MIN_SIZE_DP + s * SIZE_STEP_DP) * density
            native.drawPoints(points[s], 0, counts[s], paints[s])
          }
        }
        native.restore()
      }
      // For watching the draw rate on a phone, release builds included:
      // adb shell setprop log.tag.HyprSheet DEBUG
      if (Log.isLoggable(TAG, Log.DEBUG)) Log.d(TAG, "draw ${++draws}")
    }

  /** Sorts the first [dots] places by group, and draws each group that has any in one call. */
  private fun drawColoured(canvas: android.graphics.Canvas, dots: Int) {
    // From the size of each group to where it starts, and after the copy to where it ends.
    var start = 0
    for (group in ends.indices) {
      val size = ends[group]
      ends[group] = start
      start += size
    }
    for (dot in 0 until dots) {
      val at = ends[groups[dot]]
      sorted[at] = places[dot * 2]
      sorted[at + 1] = places[dot * 2 + 1]
      ends[groups[dot]] = at + 2
    }
    val palette = DotPalette.colours.size
    var from = 0
    for (group in ends.indices) {
      val count = ends[group] - from
      if (count > 0) {
        colourPaint.color = DotPalette.dot(coloured = true, group % palette)
        colourPaint.strokeWidth =
          (SheetTuning.MIN_SIZE_DP + group / palette * SIZE_STEP_DP) * density
        canvas.drawPoints(sorted, from, count, colourPaint)
      }
      from = ends[group]
    }
  }
}

/** False with battery saver on, or with animations turned off in the system settings. */
private fun systemAllowsMotion(context: Context): Boolean =
  !context.getSystemService(PowerManager::class.java).isPowerSaveMode &&
    Settings.Global.getFloat(context.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f) !=
      0f

/**
 * Holds the app's one sheet and animates it while the app is visible. Put it around everything.
 * `adb shell setprop log.tag.HyprSheetOff DEBUG` before the app starts leaves the dots still.
 */
@Composable
fun HyprSheetRoot(modifier: Modifier = Modifier, content: @Composable () -> Unit) {
  val context = LocalContext.current
  val density = LocalDensity.current.density
  val lifecycle = LocalLifecycleOwner.current.lifecycle
  val off = remember { Log.isLoggable(OFF_TAG, Log.DEBUG) }
  val host = remember { SheetHost(mayMove = { !SheetStill.isGenerating }) }

  DisposableEffect(context) {
    fun check() {
      host.animated = !off && systemAllowsMotion(context)
      if (!host.animated) host.rest()
    }
    val receiver =
      object : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent) = check()
      }
    val observer =
      object : ContentObserver(Handler(Looper.getMainLooper())) {
        override fun onChange(selfChange: Boolean) = check()
      }
    ContextCompat.registerReceiver(
      context,
      receiver,
      IntentFilter(PowerManager.ACTION_POWER_SAVE_MODE_CHANGED),
      ContextCompat.RECEIVER_NOT_EXPORTED,
    )
    context.contentResolver.registerContentObserver(
      Settings.Global.getUriFor(Settings.Global.ANIMATOR_DURATION_SCALE),
      false,
      observer,
    )
    check()
    onDispose {
      context.unregisterReceiver(receiver)
      context.contentResolver.unregisterContentObserver(observer)
    }
  }

  LaunchedEffect(host, lifecycle) {
    val pacer = FramePacer()
    lifecycle.repeatOnLifecycle(Lifecycle.State.STARTED) {
      // A press restarts the loop, so that it does not wait out a sleep.
      snapshotFlow {
          listOf(host.wake, host.animated, host.screens > 0, SheetStill.isGenerating)
        }
        .collectLatest {
          if (!host.animated || host.screens == 0) return@collectLatest
          host.animate(pacer) { frame -> withFrameNanos(frame) }
        }
    }
  }

  Box(
    modifier.onSizeChanged { host.resize(it.width, it.height, density) },
    propagateMinConstraints = true,
  ) {
    CompositionLocalProvider(LocalAppSheet provides host, content = content)
  }
}

/** A black screen with the dot sheet behind [content], its dots in colour if [accents]. */
@Composable
fun HyprSheetHost(
  modifier: Modifier = Modifier,
  accents: Boolean = false,
  content: @Composable () -> Unit,
) {
  val host = LocalAppSheet.current
  if (LocalSheetDrawn.current) {
    // A screen in a window of its own, such as a dialog, is a panel and needs its own black.
    val fill =
      if (LocalSheet.current == null) Modifier.background(MaterialTheme.colorScheme.background)
      else Modifier
    Box(modifier.then(fill), propagateMinConstraints = true) { content() }
    return
  }
  var origin by remember { mutableStateOf(Offset.Zero) }
  if (host != null) {
    DisposableEffect(host) {
      host.screens++
      onDispose { host.screens-- }
    }
  }
  Box(
    modifier
      .background(MaterialTheme.colorScheme.background)
      .onGloballyPositioned { origin = it.positionInRoot() },
    propagateMinConstraints = true,
  ) {
    if (host == null) {
      content()
    } else {
      Spacer(Modifier.matchParentSize().graphicsLayer().drawBehind { host.draw(this, origin, accents) })
      CompositionLocalProvider(
        LocalSheet provides host,
        LocalSheetDrawn provides true,
        content = content,
      )
    }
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
