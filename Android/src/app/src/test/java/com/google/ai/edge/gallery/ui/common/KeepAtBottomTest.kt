package com.google.ai.edge.gallery.ui.common

import android.app.Application
import android.content.ComponentName
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.ScrollState
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.google.ai.edge.gallery.ui.TestFrames
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], application = Application::class, qualifiers = "w360dp-h700dp-night-hdpi")
class KeepAtBottomTest {
  private val scroll = ScrollState(0)
  private var end by mutableStateOf(ReplyEnd(inProgress = true, prefillLine = "", decodeLine = ""))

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

  private fun showReply() {
    show {
      KeepAtBottomWhenReplyEnds(end, scroll)
      Column(Modifier.width(200.dp).height(200.dp).verticalScroll(scroll)) {
        Box(Modifier.width(200.dp).height(400.dp))
        if (end.decodeLine.isNotEmpty()) Box(Modifier.width(200.dp).height(40.dp))
        if (!end.inProgress) Box(Modifier.width(200.dp).height(28.dp))
      }
    }
  }

  private fun scrollTo(value: Int) {
    runBlocking { launch(Dispatchers.Unconfined) { scroll.scrollTo(value) } }
    frames.run()
  }

  @Test
  fun atTheBottom_staysThereAsTheLinesAndButtonsAppear() {
    showReply()
    scrollTo(scroll.maxValue)
    val before = scroll.maxValue

    end = end.copy(decodeLine = "Decode: 12 tokens per second")
    frames.run()
    assertTrue(scroll.maxValue > before)
    assertEquals(scroll.maxValue, scroll.value)

    end = end.copy(inProgress = false)
    frames.run()
    assertEquals(scroll.maxValue, scroll.value)
  }

  @Test
  fun scrolledUp_nothingMoves() {
    showReply()
    scrollTo(scroll.maxValue / 2)
    val place = scroll.value

    end = end.copy(inProgress = false, decodeLine = "Decode: 12 tokens per second")
    frames.run()

    assertEquals(place, scroll.value)
  }
}
