package com.google.ai.edge.gallery.agent.sessions

import android.app.Application
import com.google.ai.edge.gallery.proto.ChatSideProto
import com.google.ai.edge.gallery.runtime.testingModelHelper
import com.google.ai.edge.litertlm.Message
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

private const val LIMIT = 1000

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], application = Application::class)
class SessionManagerCompactionTest {
  private val runtime = FakeRuntime()
  private val conversation = FakeConversation(LIMIT)
  private val model = loadedModel(conversation)
  private val sessions = FakeSessions(chat(30))

  private var manager = newManager()

  private fun newManager() =
    DefaultLlmSessionManager(
      RuntimeEnvironment.getApplication(),
      sessions,
      ExtractiveContextCompactor(sessions),
      Dispatchers.Unconfined,
    )

  @Before
  fun setUp() {
    testingModelHelper = runtime
    CompactionMemory.clear()
  }

  @After
  fun tearDown() {
    testingModelHelper = null
    CompactionMemory.clear()
  }

  /** Restores the chat as the app does: the whole of it is seeded, then checked for size. */
  private fun restore(switchOn: Boolean) = runBlocking {
    val history =
      sessions.messages.map {
        if (it.side == ChatSideProto.CHAT_SIDE_USER) Message.user(it.content)
        else Message.model(it.content)
      }
    manager.resetSession(CHAT, SessionConfig(model = model, taskId = "llm_chat"), history, false)
    manager.compactContextWithOutcome(
      sessionId = CHAT,
      model = model,
      source = ContextCompactionSource.CHAT_HISTORY,
      onlyIfItDoesNotFit = !switchOn,
    )
  }

  @Test
  fun theSwitchDecidesWhetherARestoredChatThatFitsIsCompacted() {
    conversation.count = 800

    assertNull(restore(switchOn = false))
    assertNotNull(restore(switchOn = true)?.tokensAfter)
  }

  private fun send(text: String) = runBlocking {
    manager.generateResponse(
      sessionId = CHAT,
      model = model,
      input = text,
      resultListener = { _, _, _ -> },
      cleanUpListener = {},
      onError = { error(it) },
    )
  }

  /** What is held only in memory goes when the app does. */
  private fun restartApp() {
    CompactionMemory.clear()
    manager = newManager()
  }

  @Test
  fun aLookedUpPieceGoesAheadOfTheMessage() {
    restore(switchOn = true)

    send("Where is the spare key?")

    val sent = runtime.input
    assertTrue(sent, sent.startsWith("Earlier in this chat:\n- User said: The spare key"))
    assertTrue(sent, sent.endsWith("\n\nWhere is the spare key?"))
  }

  @Test
  fun aRestoredChatGetsItsLookupBackAfterARestart() {
    sessions.messages = chat(80)
    restore(switchOn = true)
    send("Where is the spare key?")
    val before = runtime.input

    restartApp()
    restore(switchOn = true)
    send("Where is the spare key?")

    assertTrue(before, "flowerpot" in before)
    assertEquals(before, runtime.input)
  }

  @Test
  fun aRestoredChatThatIsLeftWholeNeedsNoLookup() {
    conversation.count = 800

    restore(switchOn = false)
    send("Where is the spare key?")

    assertEquals(sessions.messages.size, runtime.seeded.size)
    assertEquals("Where is the spare key?", runtime.input)
  }
}
