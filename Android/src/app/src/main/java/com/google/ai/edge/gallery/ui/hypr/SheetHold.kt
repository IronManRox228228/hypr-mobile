package com.google.ai.edge.gallery.ui.hypr

import androidx.compose.ui.geometry.Rect

/** One control's hold on the sheet. */
class SheetHold {
  private var held: SheetHost? = null

  fun press(host: SheetHost?, bounds: Rect) {
    held = host
    host?.press(bounds)
  }

  fun release() {
    held?.release()
    held = null
  }

  /** The press was taken over by scrolling. */
  fun cancel() {
    held?.cancel()
    held = null
  }

  /**
   * The control has left the screen, often because it was tapped and another screen opened. The
   * sheet is released as for a tap, so that the ripple is still seen there.
   */
  fun leave() = release()
}
