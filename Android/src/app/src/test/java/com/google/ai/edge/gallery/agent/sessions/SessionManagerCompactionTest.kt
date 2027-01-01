package com.google.ai.edge.gallery.agent.sessions

import com.google.ai.edge.gallery.runtime.testingModelHelper
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment

private const val LIMIT = 1000

@RunWith(RobolectricTestRunner::class)
class SessionManagerCompactionTest {
  private val runtime = FakeRuntime()
  private val conversation = FakeConversation(LIMIT)
  private val model = loadedModel(conversation)
  private val sessions = FakeSessions(chat(30))

  private val manager by lazy {
    DefaultLlmSessionManager(
      RuntimeEnvironment.getApplication(),
      sessions,
      ExtractiveContextCompactor(sessions),
      Dispatchers.Unconfined,
    )
  }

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

  private fun restore(switchOn: Boolean) = runBlocking {
    manager.resetSession(CHAT, SessionConfig(model = model, taskId = "llm_chat"), listOf(), false)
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

}
