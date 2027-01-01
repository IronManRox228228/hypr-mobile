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
import androidx.compose.ui.graphics.CompositingStrategy
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.input.pointer.PointerEventPass
import androidx.compose.ui.input.pointer.pointerInput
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
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.roundToInt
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
// A dot whose place is this far inside an opaque card cannot show: further than the card's cut
// corners and a dot's largest move outside a ripple.
private val HIDDEN_INSET = 24.dp
// While panels have moved this recently, ripples are drawn no faster than the swell.
private const val MOVED_NANOS = 200_000_000L
private const val STEP_NANOS = 1_000_000_000L / SheetSim.STEPS_PER_SECOND

/**
 * The state of the sheet: ripples, swell and the room made for panels. The grid covers the window,
 * and all bounds are in root coordinates, so it stays where it is while screens change over it.
 */
class SheetHost(
  private val mayMove: () -> Boolean,
  private val seed: Long = 0L,
) {
  val sim = SheetSim()
  private val swell = Swell()
  private val clock = SwellClock()
  private var lastTouch = 0L
  private var touched = false

  /** True once nothing has touched the screen for [SheetTuning.IDLE_NANOS]. */
  var idle = false
    private set

  private class Spots(
    val id: String,
    val colour: Int,
    var bounds: Rect,
    var visible: Rect,
    var at: FloatArray,
    /** False for spots that belong to a screen: nothing there hides a dot. */
    val card: Boolean = true,
  )

  private val spots = LinkedHashMap<Any, Spots>()
  private var spotsChanged = true
  /** Each place's dot colour: 0 for grey, or one more than the index of a scrap colour. */
  private var tints = ByteArray(0)
  /** The places behind a card, whose dots are not worked out while nothing ripples. */
  private var hidden = BooleanArray(0)
  /** Set when a panel has moved without changing size, as in a scroll. */
  private var shifted = false
  private var movedAt = 0L
  private var moved = false
  /** The frame the points were worked out for. */
  private var built = -1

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
  // One list of points for each size, in grey and then in each scrap colour.
  private val points = Array(SIZE_STEPS * (Vinyl.COLOURS.size + 1)) { FloatArray(0) }
  private val counts = IntArray(points.size)
  private val paints by lazy {
    Array(SIZE_STEPS) {
      Paint().apply {
        color = SheetTuning.DOT_COLOR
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
    tints = ByteArray(columns * rows)
    hidden = BooleanArray(columns * rows)
    spotsChanged = true
    targetX = FloatArray(columns * rows)
    targetY = FloatArray(columns * rows)
    pushX = FloatArray(columns * rows)
    pushY = FloatArray(columns * rows)
    for (s in points.indices) points[s] = FloatArray(columns * rows * 2)
    panelsChanged = true
    panelChanges++
    frame++
  }

  /** A finger on the screen at the frame time [now]: a resting sheet starts again. */
  fun touch(now: Long) {
    lastTouch = now
    touched = true
    if (idle) {
      idle = false
      wake++
    }
  }

  /**
   * Gathers coloured dots around the scraps of the card [key], which is at [bounds] in root
   * coordinates. [at] holds x and y of each scrap's spot in turn, in pixels from the card's corner.
   * The card is opaque, and [visible] is the part of it that is not scrolled out of sight.
   */
  fun setSpots(
    key: Any,
    id: String,
    colour: Int,
    bounds: Rect,
    at: FloatArray,
    visible: Rect = bounds,
  ) {
    val card = spots[key]
    if (card == null) {
      spots[key] = Spots(id, colour, bounds, visible, at)
    } else {
      if (card.bounds == bounds && card.visible == visible && card.at.contentEquals(at)) return
      card.bounds = bounds
      card.visible = visible
      card.at = at
    }
    changed()
  }

  /**
   * Gathers coloured dots around spots that have no card under them, as on a screen's edges. No dot
   * is hidden for them. [at] holds x and y in turn, in pixels from the corner of [bounds].
   */
  fun setScreenSpots(key: Any, id: String, colour: Int, bounds: Rect, at: FloatArray) {
    spots[key] = Spots(id, colour, bounds, bounds, at, card = false)
    changed()
  }

  fun removeSpots(key: Any) {
    if (spots.remove(key) != null) changed()
  }

  private fun changed() {
    spotsChanged = true
    panelChanges++
    if (!animated) frame++
  }

  /** The colour index of the dot in column [i] and row [j], or -1 for a grey one. */
  internal fun tintAt(i: Int, j: Int): Int {
    updateTints()
    return tints[j * sim.columns + i] - 1
  }

  /** Whether the dot in column [i] and row [j] is left out as being behind a card. */
  internal fun isHidden(i: Int, j: Int): Boolean {
    updateTints()
    return hidden[j * sim.columns + i]
  }

  private fun updateTints() {
    if (!spotsChanged || spacing <= 0f) return
    spotsChanged = false
    tints.fill(0)
    hidden.fill(false)
    val inset = HIDDEN_INSET.value * density
    for (card in spots.values) {
      if (!card.card) continue
      val bounds = card.bounds
      val visible = card.visible
      val left = maxOf(bounds.left + inset, visible.left)
      val top = maxOf(bounds.top + inset, visible.top)
      val right = minOf(bounds.right - inset, visible.right)
      val bottom = minOf(bounds.bottom - inset, visible.bottom)
      if (left >= right || top >= bottom) continue
      // Column i is at (i - 1) * spacing.
      val firstColumn = (ceil(left / spacing).toInt() + 1).coerceAtLeast(0)
      val lastColumn = (floor(right / spacing).toInt() + 1).coerceAtMost(sim.columns - 1)
      val firstRow = (ceil(top / spacing).toInt() + 1).coerceAtLeast(0)
      val lastRow = (floor(bottom / spacing).toInt() + 1).coerceAtMost(sim.rows - 1)
      for (j in firstRow..lastRow) for (i in firstColumn..lastColumn) {
        hidden[j * sim.columns + i] = true
      }
    }
    val limit = Vinyl.SPREAD_LIMIT * density
    for (card in spots.values) {
      val bounds = card.bounds
      val at = card.at
      for (s in at.indices step 2) {
        val x = bounds.left + at[s]
        val y = bounds.top + at[s + 1]
        val firstColumn = ((x - limit) / spacing).toInt().coerceAtLeast(0)
        val lastColumn = ((x + limit) / spacing + 2).toInt().coerceAtMost(sim.columns - 1)
        val firstRow = ((y - limit) / spacing).toInt().coerceAtLeast(0)
        val lastRow = ((y + limit) / spacing + 2).toInt().coerceAtMost(sim.rows - 1)
        for (j in firstRow..lastRow) for (i in firstColumn..lastColumn) {
          val dotX = (i - 1) * spacing
          val dotY = (j - 1) * spacing
          val under = dotX in bounds.left..bounds.right && dotY in bounds.top..bounds.bottom
          if (card.card && under) continue
          // Counted from the card's corner, so that the colours scroll with the card.
          val column = ((dotX - bounds.left) / spacing).roundToInt()
          val row = ((dotY - bounds.top) / spacing).roundToInt()
          val distance = hypot(dotX - x, dotY - y) / density
          if (Vinyl.takesColour(seed, card.id, column, row, distance)) {
            tints[j * sim.columns + i] = (card.colour + 1).toByte()
          }
        }
      }
    }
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
    if (!touched) {
      lastTouch = now
      touched = true
    }
    idle = now - lastTouch >= SheetTuning.IDLE_NANOS
    val stopping = generating || idle
    val before = clock.rate
    clock.advance(passed, stopping)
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
    if (shifted) {
      shifted = false
      moved = true
      movedAt = now
    } else if (moved && now - movedAt >= MOVED_NANOS) {
      moved = false
    }
    updateTarget()
    if (stopping && clock.stopped) {
      pushToTarget()
      // The time until the next tick is not passed on to the swell.
      last = 0L
    } else if (easing) {
      ease(passed / 1e9f)
    }
    frame++
  }

  /** True while a reply is being generated, or the sheet is idle, and everything has stopped. */
  val paused: Boolean
    get() = (!mayMove() || idle) && clock.stopped && !sim.moving

  /** Whether ripples are drawn on every display frame: not while the screen's panels move. */
  internal val rippling: Boolean
    get() = sim.moving && !moved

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
        snapshotFlow { panelChanges }.first { panelsChanged || spotsChanged }
        updateTints()
        updateTarget()
        pushToTarget()
        frame++
        delay(SheetTuning.STILL_REDRAW_MILLIS)
      } else {
        val fps = pacer.fps(rippling)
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
      // A press shrinks a panel, a scroll or a transition only moves it.
      val width = panels[at + 2] - panels[at]
      val height = panels[at + 3] - panels[at + 1]
      if (width > 0f && abs(r - l - width) < 0.5f && abs(b - t - height) < 0.5f) shifted = true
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

  /** Draws the part of the sheet behind a screen whose top left corner is at [origin]. */
  fun draw(scope: DrawScope, origin: Offset) =
    with(scope) {
      val now = frame // Subscribes this draw to new frames.
      if (sim.columns == 0) return@with
      // A screen that is only moving, or a second one in the same frame, draws the same points.
      if (now != built) {
        built = now
        place()
      }
      drawIntoCanvas { canvas ->
        val native = canvas.nativeCanvas
        native.save()
        native.clipRect(0f, 0f, size.width, size.height)
        native.translate(-origin.x, -origin.y)
        for (group in points.indices) {
          if (counts[group] == 0) continue
          val step = group % SIZE_STEPS
          val tint = group / SIZE_STEPS
          paints[step].color = if (tint == 0) SheetTuning.DOT_COLOR else Vinyl.COLOURS[tint - 1]
          paints[step].strokeWidth = (SheetTuning.MIN_SIZE_DP + step * SIZE_STEP_DP) * density
          native.drawPoints(points[group], 0, counts[group], paints[step])
        }
        native.restore()
      }
      // For watching the draw rate on a phone, release builds included:
      // adb shell setprop log.tag.HyprSheet DEBUG
      if (Log.isLoggable(TAG, Log.DEBUG)) Log.d(TAG, "draw ${++draws}")
    }

  /** Works out where each dot that can be seen is and how large, in root coordinates. */
  private fun place() {
    val columns = sim.columns
    val rows = sim.rows
    val moves = animated
    if (!moves) {
      updateTarget()
      pushToTarget()
    }
    updateTints()
    counts.fill(0)
    // A ripple can carry a dot out from behind a card.
    val all = sim.moving
    val bend = 5f * density
    val move = SheetTuning.MOVE_DP * density
    for (j in 1 until rows - 1) for (i in 1 until columns - 1) {
      val k = j * columns + i
      if (hidden[k] && !all) continue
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
      val group = tints[k] * SIZE_STEPS + s
      val at = counts[group]
      points[group][at] = x
      points[group][at + 1] = y
      counts[group] = at + 2
    }
  }
}

private const val SEED_PREFS = "hypr"
private const val SEED_KEY = "scrapSeed"

/** The number that decides this install's scraps, made at the first start. */
fun scrapSeed(context: Context): Long {
  val prefs = context.getSharedPreferences(SEED_PREFS, Context.MODE_PRIVATE)
  if (prefs.contains(SEED_KEY)) return prefs.getLong(SEED_KEY, 0L)
  val seed = java.security.SecureRandom().nextLong()
  prefs.edit().putLong(SEED_KEY, seed).apply()
  return seed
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
  val host = remember {
    SheetHost(mayMove = { !SheetStill.isGenerating }, seed = scrapSeed(context))
  }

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
      // Coming back to the app counts as a touch.
      host.touch(System.nanoTime())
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
    modifier
      .onSizeChanged { host.resize(it.width, it.height, density) }
      // Sees every touch first and takes none.
      .pointerInput(host) {
        awaitPointerEventScope {
          while (true) {
            awaitPointerEvent(PointerEventPass.Initial)
            host.touch(System.nanoTime())
          }
        }
      },
    propagateMinConstraints = true,
  ) {
    CompositionLocalProvider(LocalAppSheet provides host, content = content)
  }
}

/** A black screen with the dot sheet behind [content]. */
@Composable
fun HyprSheetHost(modifier: Modifier = Modifier, content: @Composable () -> Unit) {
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
      // Kept as a picture of its own, so that the dots are drawn when they change and not again for
      // every frame of a scroll above them.
      Spacer(
        Modifier.matchParentSize()
          .graphicsLayer(compositingStrategy = CompositingStrategy.Offscreen)
          .drawBehind { host.draw(this, origin) }
      )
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
