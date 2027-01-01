package com.google.ai.edge.gallery.ui.hypr

import android.app.Application
import android.content.ComponentName
import android.graphics.Bitmap
import android.graphics.Canvas
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.google.ai.edge.gallery.ui.TestFrames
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

/**
 * The coloured dots of a screen without torn cards: pictures of stand-ins for the chat and the model
 * list, and that the colours leave with the screen.
 */
@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [35], application = Application::class, qualifiers = "w408dp-h900dp-night-hdpi")
class ScreenDotsPictureTest {
  @Test
  fun chat() =
    screen("chat:llm_chat", "dots_chat.png") {
      Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        repeat(4) {
          Text("What is on the other side of the Moon?", style = MaterialTheme.typography.bodyLarge)
          Text(
            "The far side has thicker crust, more craters and few of the dark plains.",
            style = MaterialTheme.typography.bodyMedium,
          )
        }
      }
    }

  @Test
  fun modelList() =
    screen("models:llm_chat", "dots_models.png") {
      Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        repeat(4) {
          Card(Modifier.fillMaxWidth()) {
            Text("A model", Modifier.padding(16.dp), style = MaterialTheme.typography.titleMedium)
            Text("Download", Modifier.padding(16.dp), style = MaterialTheme.typography.labelLarge)
          }
        }
      }
    }

  private fun screen(id: String, name: String, content: @Composable () -> Unit) {
    val app = RuntimeEnvironment.getApplication()
    // With animations off the dots stand still and the screen comes to rest.
    Settings.Global.putFloat(app.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 0f)
    shadowOf(app.packageManager)
      .addActivityIfNotPresent(ComponentName(app, ComponentActivity::class.java))
    val controller = Robolectric.buildActivity(ComponentActivity::class.java).setup()
    val activity = controller.get()
    var shown by mutableStateOf(true)
    var sheet: SheetHost? = null
    val frames = TestFrames()
    activity.setContent(parent = frames.recomposer) {
      GalleryTheme {
        HyprSheetRoot(Modifier.fillMaxSize()) {
          HyprSheetHost(Modifier.fillMaxSize()) {
            sheet = LocalSheet.current
            if (shown) {
              ScreenDots(id)
              content()
            }
          }
        }
      }
    }
    fun idle() = frames.run()
    fun tints(): Set<Int> {
      val host = sheet!!
      return List(host.sim.rows * host.sim.columns) {
          host.tintAt(it % host.sim.columns, it / host.sim.columns)
        }
        .toSet()
    }
    idle()

    val view = activity.window.decorView
    val bitmap = Bitmap.createBitmap(view.width, view.height, Bitmap.Config.ARGB_8888)
    view.draw(Canvas(bitmap))
    val folder = File("build/test-results/pictures").apply { mkdirs() }
    File(folder, name).outputStream().use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
    assertTrue(tints().containsAll(listOf(0, 1, 2, 3)))

    shown = false
    idle()

    assertEquals(setOf(-1), tints())
    controller.pause().stop().destroy()
    frames.close()
  }
}
