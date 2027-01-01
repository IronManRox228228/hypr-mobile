package com.google.ai.edge.gallery.ui.llmchat

import android.app.Application
import com.google.ai.edge.gallery.data.Accelerator
import com.google.ai.edge.gallery.data.ConfigKeys
import com.google.ai.edge.gallery.data.DraftGuesses
import com.google.ai.edge.gallery.data.Model
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], application = Application::class)
class DraftGuessesSentTest {
  private val sent = mutableListOf<Int>()
  private val send = DraftGuesses.send
  private val model =
    Model(name = "fake").apply {
      configValues =
        mapOf(
          ConfigKeys.ACCELERATOR.label to Accelerator.CPU.label,
          ConfigKeys.DRAFT_GUESSES.label to "3",
        )
    }

  @Before
  fun setUp() {
    DraftGuesses.send = { sent += it }
  }

  @After
  fun tearDown() {
    DraftGuesses.send = send
  }

  @Test
  fun theValueIsSentAfterTheModelLoads_andAgainBeforeEachReply() {
    // An engine that was never initialized touches no native code.
    val instance =
      LlmModelInstance(engine = Engine(EngineConfig(modelPath = "none")), conversation = null)

    LlmChatModelHelper.finishLoad(model, instance)
    assertEquals(listOf(3), sent)

    LlmChatModelHelper.runInference(
      model = model,
      input = "Hello",
      resultListener = { _, _, _ -> },
      cleanUpListener = {},
      onError = {},
    )
    assertEquals(listOf(3, 3), sent)
  }
}
