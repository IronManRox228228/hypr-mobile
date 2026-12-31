package com.google.ai.edge.gallery.ui.hypr

import androidx.compose.ui.node.requireLayoutCoordinates
import androidx.compose.ui.layout.boundsInRoot
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.foundation.IndicationNodeFactory
import androidx.compose.foundation.interaction.InteractionSource
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.PressInteraction
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.drawscope.ContentDrawScope
import androidx.compose.ui.graphics.drawscope.scale
import androidx.compose.ui.node.CompositionLocalConsumerModifierNode
import androidx.compose.ui.node.DelegatableNode
import androidx.compose.ui.node.DrawModifierNode
import androidx.compose.ui.node.ModifierNodeElement
import androidx.compose.ui.node.currentValueOf
import androidx.compose.ui.platform.LocalWindowInfo
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch

const val PRESS_SCALE = 0.93f
const val PRESS_SCALE_WIDE = 0.98f

/** Full-width elements move less, so that their edges do not visibly jump. */
fun pressScaleFor(width: Float, windowWidth: Int): Float =
  if (windowWidth > 0 && width >= windowWidth * 0.8f) PRESS_SCALE_WIDE else PRESS_SCALE

/**
 * Shrinks the element while [source] is pressed and springs back on release. Put it first in the
 * modifier chain, so that the background and outline shrink with the content. Touch bounds do not
 * change.
 */
@Composable
fun Modifier.hyprPress(source: InteractionSource): Modifier =
  this then HyprPressElement(source, LocalSheet.current)

@Composable
fun rememberSource(source: MutableInteractionSource?): MutableInteractionSource =
  source ?: remember { MutableInteractionSource() }

/** The press animation for every plain `clickable`, in place of the ripple. */
object HyprIndication : IndicationNodeFactory {
  override fun create(interactionSource: InteractionSource): DelegatableNode =
    HyprPressNode(interactionSource, sheet = null, sheetFromLocals = true)

  override fun hashCode(): Int = 1

  override fun equals(other: Any?): Boolean = other === this
}

private data class HyprPressElement(val source: InteractionSource, val sheet: SheetHost?) :
  ModifierNodeElement<HyprPressNode>() {
  override fun create() = HyprPressNode(source, sheet, sheetFromLocals = false)

  override fun update(node: HyprPressNode) = node.update(source, sheet)
}

// The sheet is the one seen where the element sits: null on a panel, so nothing there moves it.
private class HyprPressNode(
  private var source: InteractionSource,
  private var sheet: SheetHost?,
  private val sheetFromLocals: Boolean,
) : Modifier.Node(), DrawModifierNode, CompositionLocalConsumerModifierNode {
  private var held: SheetHost? = null
  private val scale = Animatable(1f)
  private var width = 0f
  private var job: Job? = null

  override fun onAttach() = listen()

  override fun onDetach() {
    held?.cancel()
    held = null
  }

  fun update(newSource: InteractionSource, newSheet: SheetHost?) {
    sheet = newSheet
    if (newSource === source) return
    source = newSource
    job?.cancel()
    if (isAttached) listen()
  }

  private fun listen() {
    job =
      coroutineScope.launch {
        var down: Job? = null
        source.interactions.collect { interaction ->
          when (interaction) {
            is PressInteraction.Press -> {
              val target = pressScaleFor(width, currentValueOf(LocalWindowInfo).containerSize.width)
              down = launch { scale.animateTo(target, tween(70)) }
              held = if (sheetFromLocals) currentValueOf(LocalSheet) else sheet
              if (held != null && isOnPanel()) held = null
              held?.press(requireLayoutCoordinates().boundsInRoot())
            }
            is PressInteraction.Release,
            is PressInteraction.Cancel -> {
              if (interaction is PressInteraction.Release) held?.release() else held?.cancel()
              held = null
              val pressed = down
              launch {
                pressed?.join()
                scale.animateTo(1f, spring(dampingRatio = 0.35f, stiffness = 600f))
              }
            }
          }
        }
      }
  }

  override fun ContentDrawScope.draw() {
    width = size.width
    scale(scale.value) { this@draw.drawContent() }
  }
}
