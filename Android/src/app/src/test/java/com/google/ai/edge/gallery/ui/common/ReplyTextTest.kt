package com.google.ai.edge.gallery.ui.common

import android.app.Application
import android.content.ComponentName
import android.provider.Settings
import android.view.View
import android.view.ViewGroup
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.ViewRootForTest
import androidx.compose.ui.semantics.SemanticsNode
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.semantics.getAllSemanticsNodes
import androidx.compose.ui.semantics.getOrNull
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
class ReplyTextTest {
  private val frames = TestFrames()
  private var writing by mutableStateOf(true)

  @After fun close() = frames.close()

  @Test
  fun plainWhileWriting_formattedOnceItEnds() {
    val app = RuntimeEnvironment.getApplication()
    Settings.Global.putFloat(app.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 0f)
    shadowOf(app.packageManager)
      .addActivityIfNotPresent(ComponentName(app, ComponentActivity::class.java))
    val controller = Robolectric.buildActivity(ComponentActivity::class.java).setup()
    val activity = controller.get()
    activity.setContent(parent = frames.recomposer) {
      GalleryTheme { ReplyText(text = "A **bold** word.\n\nSecond.", writing = writing) }
    }
    frames.run()
    assertEquals(listOf("A **bold** word.", "Second."), texts(activity))

    writing = false
    // The text is parsed off the main thread.
    var tries = 0
    while (texts(activity) != listOf("A bold word.", "Second.") && tries++ < 50) {
      frames.run()
      Thread.sleep(20)
    }

    assertEquals(listOf("A bold word.", "Second."), texts(activity))
    controller.pause().stop().destroy()
  }

  private fun texts(activity: ComponentActivity): List<String> =
    composeRoot(activity.window.decorView)!!
      .semanticsOwner
      .getAllSemanticsNodes(mergingEnabled = false)
      .flatMap { it.config.getOrNull(SemanticsProperties.Text).orEmpty() }
      .map { it.text }

  private fun composeRoot(view: View): ViewRootForTest? =
    view as? ViewRootForTest
      ?: (view as? ViewGroup)?.let { group ->
        (0 until group.childCount).firstNotNullOfOrNull { composeRoot(group.getChildAt(it)) }
      }

  private fun nodes(activity: ComponentActivity): List<SemanticsNode> =
    composeRoot(activity.window.decorView)!!
      .semanticsOwner
      .getAllSemanticsNodes(mergingEnabled = true)
}
