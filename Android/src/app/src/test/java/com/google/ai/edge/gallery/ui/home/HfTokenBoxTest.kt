package com.google.ai.edge.gallery.ui.home

import android.app.Application
import android.content.ComponentName
import android.graphics.Bitmap
import android.graphics.Canvas
import android.provider.Settings
import android.view.View
import android.view.ViewGroup
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.ViewRootForTest
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.SemanticsActions
import androidx.compose.ui.semantics.SemanticsNode
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.semantics.getAllSemanticsNodes
import androidx.compose.ui.semantics.getOrNull
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.unit.dp
import com.google.ai.edge.gallery.ui.TestFrames
import com.google.ai.edge.gallery.ui.hypr.HyprSheetHost
import com.google.ai.edge.gallery.ui.hypr.HyprSheetRoot
import com.google.ai.edge.gallery.ui.theme.GalleryTheme
import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

/** The access token box of the settings: what it does, and pictures of it. No real token is used. */
@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [35], application = Application::class, qualifiers = "w360dp-h100dp-night-hdpi")
class HfTokenBoxTest {
  private val saved = mutableListOf<String>()
  private var cleared = 0

  @Test
  fun noToken() = withBox(hasSavedToken = false) { activity ->
    assertTrue(button(activity).config.contains(SemanticsProperties.Disabled))
    picture(activity, "token_none.png")
  }

  @Test
  fun savedToken_clearRemovesIt() = withBox(hasSavedToken = true) { activity ->
    picture(activity, "token_saved.png")

    click(button(activity))

    assertEquals(1, cleared)
  }

  @Test
  fun typedText_showsSave_andEmptiesAfterSaving() = withBox(hasSavedToken = true) { activity ->
    type(activity, "not-a-real-token-".repeat(5))
    assertEquals("Save", label(button(activity)))
    picture(activity, "token_typed.png")

    click(button(activity))

    assertEquals(listOf("not-a-real-token-".repeat(5)), saved)
    assertEquals(0, cleared)
    assertEquals("", field(activity).config[SemanticsProperties.EditableText].text)
    assertEquals("Clear", label(button(activity)))
  }

  @Test
  fun keyboardDone_savesOnlyWhatWasTyped() = withBox(hasSavedToken = true) { activity ->
    done(activity)
    assertEquals(emptyList<String>(), saved)
    assertEquals(0, cleared)

    type(activity, "not-a-real-token")
    done(activity)

    assertEquals(listOf("not-a-real-token"), saved)
  }

  @Test
  fun largerFont() = withBox(hasSavedToken = true, fontScale = 1.3f) { activity ->
    picture(activity, "token_font130.png")
  }

  private fun withBox(
    hasSavedToken: Boolean,
    fontScale: Float = 1f,
    check: (ComponentActivity) -> Unit,
  ) {
    RuntimeEnvironment.setFontScale(fontScale)
    val app = RuntimeEnvironment.getApplication()
    Settings.Global.putFloat(app.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 0f)
    shadowOf(app.packageManager)
      .addActivityIfNotPresent(ComponentName(app, ComponentActivity::class.java))
    val controller = Robolectric.buildActivity(ComponentActivity::class.java).setup()
    val activity = controller.get()
    activity.setContent(parent = frames.recomposer) {
      GalleryTheme {
        HyprSheetRoot(Modifier.fillMaxSize()) {
          HyprSheetHost(Modifier.fillMaxSize()) {
            // Merges its descendants, as the column around the box in the settings does.
            Column(Modifier.fillMaxWidth().padding(16.dp).semantics(mergeDescendants = true) {}) {
              HfTokenBox(hasSavedToken, onSave = { saved += it }, onClear = { cleared++ })
            }
          }
        }
      }
    }
    idle()

    // The field and the button are each reachable on their own, and tall enough to touch.
    val density = app.resources.displayMetrics.density
    assertTrue(button(activity).size.height / density >= 48)
    assertTrue(field(activity).size.height / density >= 48)
    check(activity)
    controller.pause().stop().destroy()
    frames.close()
  }

  private val frames = TestFrames()

  private fun idle() = frames.run()

  private fun composeRoot(view: View): ViewRootForTest? =
    view as? ViewRootForTest
      ?: (view as? ViewGroup)?.let { group ->
        (0 until group.childCount).firstNotNullOfOrNull { composeRoot(group.getChildAt(it)) }
      }

  private fun nodes(activity: ComponentActivity): List<SemanticsNode> =
    composeRoot(activity.window.decorView)!!
      .semanticsOwner
      .getAllSemanticsNodes(mergingEnabled = true)

  private fun button(activity: ComponentActivity) =
    nodes(activity).single { it.config.getOrNull(SemanticsProperties.Role) == Role.Button }

  private fun field(activity: ComponentActivity) =
    nodes(activity).single { it.config.contains(SemanticsActions.SetText) }

  private fun label(node: SemanticsNode) =
    node.config[SemanticsProperties.Text].joinToString("") { it.text }

  private fun click(node: SemanticsNode) {
    node.config[SemanticsActions.OnClick].action!!.invoke()
    idle()
  }

  private fun type(activity: ComponentActivity, text: String) {
    field(activity).config[SemanticsActions.SetText].action!!.invoke(AnnotatedString(text))
    idle()
  }

  private fun done(activity: ComponentActivity) {
    field(activity).config[SemanticsActions.OnImeAction].action!!.invoke()
    idle()
  }

  private fun picture(activity: ComponentActivity, name: String) {
    val view = activity.window.decorView
    val bitmap = Bitmap.createBitmap(view.width, view.height, Bitmap.Config.ARGB_8888)
    view.draw(Canvas(bitmap))
    val folder = File("build/test-results/pictures").apply { mkdirs() }
    File(folder, name).outputStream().use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
  }
}
