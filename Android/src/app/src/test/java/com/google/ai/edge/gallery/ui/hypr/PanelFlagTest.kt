package com.google.ai.edge.gallery.ui.hypr

import androidx.compose.runtime.AbstractApplier
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Composition
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Recomposer
import kotlinx.coroutines.Dispatchers
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Test

class PanelFlagTest {
  private class NoNodes : AbstractApplier<Unit>(Unit) {
    override fun insertTopDown(index: Int, instance: Unit) {}

    override fun insertBottomUp(index: Int, instance: Unit) {}

    override fun remove(index: Int, count: Int) {}

    override fun move(from: Int, to: Int, count: Int) {}

    override fun onClear() {}
  }

  private fun compose(content: @Composable () -> Unit) {
    val recomposer = Recomposer(Dispatchers.Unconfined)
    val composition = Composition(NoNodes(), recomposer)
    composition.setContent(content)
    composition.dispose()
    recomposer.cancel()
  }

  @Test
  fun aControlOnAPanelSeesNoSheet() {
    val host = SheetHost(mayMove = { true }, debug = false)
    var onBackground: SheetHost? = null
    var onPanel: SheetHost? = host
    var onNestedPanel: SheetHost? = host
    compose {
      CompositionLocalProvider(LocalSheet provides host) {
        onBackground = LocalSheet.current
        HyprPanel {
          onPanel = LocalSheet.current
          HyprPanel { onNestedPanel = LocalSheet.current }
        }
      }
    }
    assertSame(host, onBackground)
    assertNull(onPanel)
    assertNull(onNestedPanel)
  }
}
