package com.google.ai.edge.gallery.ui.common.chat

import android.app.Application
import android.content.ComponentName
import android.graphics.Bitmap
import android.graphics.Canvas
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.google.ai.edge.gallery.ui.TestFrames
import com.google.ai.edge.gallery.ui.hypr.HyprSheetHost
import com.google.ai.edge.gallery.ui.hypr.HyprSheetRoot
import com.google.ai.edge.gallery.ui.theme.GalleryTheme
import java.io.File
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

private const val GB = 1024L * 1024 * 1024

private val NORMAL =
  RingValues(
    memoryBytes = 31 * GB / 10,
    totalMemoryBytes = 74 * GB / 10,
    tokens = 1210,
    tokenLimit = 4096,
    npuReads = true,
  )
private val HIGH = NORMAL.copy(memoryBytes = 6 * GB, tokens = 3900)

/** Pictures of the rings after a back button, and of what their pop-up holds. */
@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [35], application = Application::class, qualifiers = "w360dp-h700dp-night-hdpi")
class ContextRingsPictureTest {
  @Test fun header() = picture("rings_header.png", 1f) { Header() }

  @Test fun popUp() = picture("rings_popup.png", 1f) { PopUps() }

  @Test
  fun largerFont() =
    picture("rings_font130.png", 1.3f) {
      Column {
        Header()
        PopUps()
      }
    }

  @Composable
  private fun Header() {
    Row(
      Modifier.fillMaxWidth().padding(8.dp),
      horizontalArrangement = Arrangement.spacedBy(8.dp),
      verticalAlignment = Alignment.CenterVertically,
    ) {
      Text("<-")
      for (values in listOf(NORMAL, HIGH, RingValues())) {
        ContextRings(replying = false, changed = values, compacts = false, read = { values })
      }
    }
  }

  @Composable
  private fun PopUps() {
    Column(verticalArrangement = Arrangement.spacedBy(16.dp)) {
      RingDetails(NORMAL, compacts = false)
      RingDetails(HIGH, compacts = false)
    }
  }

  private fun picture(name: String, fontScale: Float, content: @Composable () -> Unit) {
    val app = RuntimeEnvironment.getApplication()
    RuntimeEnvironment.setFontScale(fontScale)
    // With animations off the rings are at their values at once.
    Settings.Global.putFloat(app.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 0f)
    shadowOf(app.packageManager)
      .addActivityIfNotPresent(ComponentName(app, ComponentActivity::class.java))
    val controller = Robolectric.buildActivity(ComponentActivity::class.java).setup()
    val activity = controller.get()
    val frames = TestFrames()
    activity.setContent(parent = frames.recomposer) {
      GalleryTheme {
        HyprSheetRoot(Modifier.fillMaxSize()) {
          HyprSheetHost(Modifier.fillMaxSize()) {
            Box(Modifier.fillMaxSize()) {
              androidx.compose.material3.Surface(color = MaterialTheme.colorScheme.surface) {
                content()
              }
            }
          }
        }
      }
    }
    // The values are read off the main thread.
    repeat(5) {
      Thread.sleep(100)
      frames.run()
    }

    val view = activity.window.decorView
    val bitmap = Bitmap.createBitmap(view.width, view.height, Bitmap.Config.ARGB_8888)
    view.draw(Canvas(bitmap))
    val folder = File("build/test-results/pictures").apply { mkdirs() }
    File(folder, name).outputStream().use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
    controller.pause().stop().destroy()
    frames.close()
  }
}
