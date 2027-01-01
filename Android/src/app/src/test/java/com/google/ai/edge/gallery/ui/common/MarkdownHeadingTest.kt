package com.google.ai.edge.gallery.ui.common

import android.app.Application
import android.content.ComponentName
import android.provider.Settings
import android.view.View
import android.view.ViewGroup
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.ViewRootForTest
import androidx.compose.ui.semantics.SemanticsActions
import androidx.compose.ui.semantics.SemanticsNode
import androidx.compose.ui.semantics.getAllSemanticsNodes
import androidx.compose.ui.semantics.getOrNull
import androidx.compose.ui.text.TextLayoutResult
import com.google.ai.edge.gallery.ui.TestFrames
import com.google.ai.edge.gallery.ui.theme.GalleryTheme
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], application = Application::class, qualifiers = "w360dp-h700dp-night-hdpi")
class MarkdownHeadingTest {
  private val frames = TestFrames()

  @After fun close() = frames.close()

  private fun show(content: @Composable () -> Unit): ComponentActivity {
    val app = RuntimeEnvironment.getApplication()
    Settings.Global.putFloat(app.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 0f)
    shadowOf(app.packageManager)
      .addActivityIfNotPresent(ComponentName(app, ComponentActivity::class.java))
    val activity = Robolectric.buildActivity(ComponentActivity::class.java).setup().get()
    activity.setContent(parent = frames.recomposer, content = content)
    frames.run()
    return activity
  }

  @Test
  fun everyHeadingHasTheColourOfTheBodyText() {
    val text = (1..6).joinToString("\n\n") { "#".repeat(it) + " Heading $it" } + "\n\nBody."
    var body = Color.Unspecified
    val activity = show {
      GalleryTheme {
        body = MaterialTheme.colorScheme.onSurface
        MarkdownText(text)
      }
    }
    // The text is parsed off the main thread.
    var tries = 0
    while (colours(activity).size < 7 && tries++ < 50) {
      frames.run()
      Thread.sleep(20)
    }

    assertEquals(List(7) { body }, colours(activity))
  }

  /** The colour each piece of text is drawn in. */
  private fun colours(activity: ComponentActivity): List<Color> =
    composeRoot(activity.window.decorView)!!
      .semanticsOwner
      .getAllSemanticsNodes(mergingEnabled = false)
      .mapNotNull { node: SemanticsNode ->
        val layouts = mutableListOf<TextLayoutResult>()
        node.config.getOrNull(SemanticsActions.GetTextLayoutResult)?.action?.invoke(layouts)
        layouts.firstOrNull()?.layoutInput?.style?.color
      }

  private fun composeRoot(view: View): ViewRootForTest? =
    view as? ViewRootForTest
      ?: (view as? ViewGroup)?.let { group ->
        (0 until group.childCount).firstNotNullOfOrNull { composeRoot(group.getChildAt(it)) }
      }
}
