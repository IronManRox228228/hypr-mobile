package com.google.ai.edge.gallery.ui.home

import android.app.Application
import android.content.ComponentName
import android.graphics.Bitmap
import android.graphics.Canvas
import android.os.Looper
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Forum
import androidx.compose.ui.Modifier
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.unit.dp
import com.google.ai.edge.gallery.R
import com.google.ai.edge.gallery.data.BuiltInTaskId
import com.google.ai.edge.gallery.data.Category
import com.google.ai.edge.gallery.data.Task
import com.google.ai.edge.gallery.ui.hypr.HyprSheetHost
import com.google.ai.edge.gallery.ui.hypr.HyprSheetRoot
import com.google.ai.edge.gallery.ui.theme.GalleryTheme
import java.io.File
import java.time.Duration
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
 * Draws the home screen's real cards and writes them to build/test-results/pictures, which the build
 * uploads with the test results.
 */
@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
// 612 pixels wide at 1.5 pixels a dp.
@Config(sdk = [35], application = Application::class, qualifiers = "w408dp-h900dp-night-hdpi")
class HomeCardPictureTest {
  @Test fun cardsAtTheUsualFontSize() = picture(1f, "cards_font100.png", tallest = 200)

  @Test fun cardsAtALargerFontSize() = picture(1.3f, "cards_font130.png", tallest = 260)

  /** Draws the cards at [fontScale], none of the square ones taller than [tallest] dp. */
  private fun picture(fontScale: Float, name: String, tallest: Int) {
    RuntimeEnvironment.setFontScale(fontScale)
    val app = RuntimeEnvironment.getApplication()
    // With animations off the dots stand still and the screen comes to rest.
    Settings.Global.putFloat(app.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 0f)
    shadowOf(app.packageManager)
      .addActivityIfNotPresent(ComponentName(app, ComponentActivity::class.java))
    val controller = Robolectric.buildActivity(ComponentActivity::class.java).setup()
    val activity = controller.get()

    fun task(label: Int, description: Int?, index: Int, newFeature: Boolean = false) =
      Task(
        id = "task$label",
        label = app.getString(label),
        category = Category.LLM,
        icon = Icons.Outlined.Forum,
        description = "",
        shortDescription = description?.let { app.getString(it) } ?: "",
        models = mutableListOf(),
        newFeature = newFeature,
        index = index,
      )

    val featured =
      task(R.string.task_name_decision_lab, R.string.task_short_desc_decision_lab, 0, true)
        .copy(id = BuiltInTaskId.DECISION_LAB)
    val tasks =
      listOf(
        task(R.string.task_label_agent_skills, R.string.task_short_desc_agent_skills, 0),
        task(R.string.smartalbum_welcome_title, R.string.task_short_desc_smart_album, 1),
        task(R.string.xrteacher_xr_task_title, R.string.xrteacher_task_short_description, 2),
        task(R.string.mobile_actions_title, R.string.mobile_actions_description, 3),
        // As Scrapbook, which has no description.
        task(R.string.task_label_tiny_garden, null, 4),
      )
    val heights = mutableListOf<Int>()
    activity.setContent {
      GalleryTheme {
        HyprSheetRoot(Modifier.fillMaxSize()) {
          HyprSheetHost(Modifier.fillMaxSize()) {
            // Scrolls as the home screen does, so that no card is given the screen's height.
            Column(
              Modifier.fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 24.dp, vertical = 16.dp),
              verticalArrangement = Arrangement.spacedBy(16.dp),
            ) {
              TaskCard(
                task = featured,
                index = 0,
                animate = false,
                onClick = {},
                modifier = Modifier.fillMaxWidth(),
                description = featured.shortDescription,
              )
              for (i in tasks.indices step 2) {
                TaskCardRow(
                  first = tasks[i],
                  second = tasks.getOrNull(i + 1),
                  firstIndex = i,
                  animate = false,
                  navigateToTaskScreen = {},
                  cardModifier = Modifier.onSizeChanged { heights.add(it.height) },
                )
              }
            }
          }
        }
      }
    }
    shadowOf(Looper.getMainLooper()).idleFor(Duration.ofSeconds(2))

    val view = activity.window.decorView
    val bitmap = Bitmap.createBitmap(view.width, view.height, Bitmap.Config.ARGB_8888)
    view.draw(Canvas(bitmap))
    val folder = File("build/test-results/pictures").apply { mkdirs() }
    File(folder, name).outputStream().use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
    controller.pause().stop().destroy()

    assertEquals(612, view.width)
    val density = app.resources.displayMetrics.density
    assertTrue("$heights", heights.size >= tasks.size)
    assertTrue("$heights", heights.all { it / density > 150 && it / density < tallest })
  }
}
