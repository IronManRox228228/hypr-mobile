package com.google.ai.edge.gallery.ui.hypr

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.node.DelegatableNode
import androidx.compose.ui.node.ModifierNodeElement
import androidx.compose.ui.node.TraversableNode
import androidx.compose.ui.node.requireLayoutCoordinates
import androidx.compose.ui.node.traverseAncestors
import androidx.compose.ui.layout.boundsInRoot

private const val PANEL_KEY = "hyprPanel"

/**
 * Marks a surface that is not the background, for panels built by hand from a fill or an outline.
 * Controls on it do not move the dot sheet, its text needs no backing, and the dots make way for it.
 */
@Composable fun Modifier.hyprPanel(): Modifier = sheetPanel().then(PanelElement)

private object PanelElement : ModifierNodeElement<PanelNode>() {
  override fun create() = PanelNode()

  override fun update(node: PanelNode) {}

  override fun hashCode(): Int = 1

  override fun equals(other: Any?): Boolean = other === this
}

private class PanelNode : Modifier.Node(), TraversableNode {
  override val traverseKey: Any = PANEL_KEY
}

/**
 * True when this element lies on a panel marked with [hyprPanel]. A mark with the element's own
 * bounds is the element itself: a card that is pressed as a whole still lies on the background.
 */
internal fun DelegatableNode.isOnPanel(): Boolean {
  val own = requireLayoutCoordinates().boundsInRoot()
  var found = false
  traverseAncestors(PANEL_KEY) { panel ->
    found = (panel as PanelNode).requireLayoutCoordinates().boundsInRoot() != own
    !found
  }
  return found
}
