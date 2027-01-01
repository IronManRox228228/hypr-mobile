package com.google.ai.edge.gallery.ui.llmchat

import android.app.Application
import com.google.ai.edge.gallery.agent.AgentRuntimeConfig
import com.google.ai.edge.gallery.agent.DefaultAgentRuntimeExecutor
import com.google.ai.edge.gallery.agent.sessions.CHAT
import com.google.ai.edge.gallery.agent.sessions.CompactionMemory
import com.google.ai.edge.gallery.agent.sessions.DefaultLlmSessionManager
import com.google.ai.edge.gallery.agent.sessions.ExtractiveContextCompactor
import com.google.ai.edge.gallery.agent.sessions.FakeConversation
import com.google.ai.edge.gallery.agent.sessions.FakeRuntime
import com.google.ai.edge.gallery.agent.sessions.FakeSessions
import com.google.ai.edge.gallery.data.Model
import com.google.ai.edge.gallery.data.markInitialized
import com.google.ai.edge.gallery.runtime.testingModelHelper
import com.google.ai.edge.gallery.skills.NoOpSkillsProvider
import com.google.ai.edge.gallery.tools.RuntimeToolDispatcher
import com.google.ai.edge.gallery.tools.RuntimeToolsProvider
import com.google.ai.edge.gallery.ui.common.chat.ChatMessageDivider
import com.google.ai.edge.gallery.ui.common.chat.ChatMessageText
import com.google.ai.edge.gallery.ui.common.chat.ChatSide
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config

private const val FACT = "My sister is called Ilvara and I am allergic to cashews."
private const val QUESTION = "What is my sister called?"

/** A reload of the model in the middle of a chat, as a changed setting causes one. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], application = Application::class)
class ReseedAfterReloadTest {
  private var limit = 4000
  private val runtime =
    FakeRuntime().also { runtime ->
      runtime.onLoad = { model ->
        if (model.instance == null) model.markInitialized(FakeConversation(limit))
      }
    }
  private val model = Model(name = "fake")
  private val sessions = FakeSessions()
  private val manager =
    DefaultLlmSessionManager(
      RuntimeEnvironment.getApplication(),
      sessions,
      ExtractiveContextCompactor(sessions),
      Dispatchers.Unconfined,
    )
  private val executor =
    DefaultAgentRuntimeExecutor(
      NoOpSkillsProvider(),
      RuntimeToolsProvider(),
      RuntimeToolDispatcher(),
      manager,
    )
  private val viewModel by lazy {
    object :
      LlmChatViewModelBase(
        runtimeExecutor = executor,
        llmSessionManager = manager,
        ioDispatcher = Dispatchers.Unconfined,
        defaultDispatcher = Dispatchers.Unconfined,
      ) {}
  }

  @Before
  fun setUp() {
    testingModelHelper = runtime
    CompactionMemory.clear()
    manager.activeSessionId = CHAT
    load()
  }

  @After
  fun tearDown() {
    testingModelHelper = null
    CompactionMemory.clear()
  }

  private fun load() = runBlocking {
    executor.initialize(
      RuntimeEnvironment.getApplication(),
      AgentRuntimeConfig(model = model, taskId = "llm_chat"),
    ) {}
  }

  /** What saving a setting such as Max tokens does. */
  private fun reload() {
    executor.cleanUp {}
    load()
  }

  private fun send(text: String) {
    viewModel.addMessage(model, ChatMessageText(content = text, side = ChatSide.USER))
    viewModel.generateResponse(model = model, input = text, onError = { error(it) })
    var tries = 0
    while ((runtime.input != text || viewModel.uiState.value.inProgress) && tries++ < 500) {
      shadowOf(android.os.Looper.getMainLooper()).idle()
      Thread.sleep(10)
    }
    assertEquals(text, runtime.input)
  }

  private fun seeded() = runtime.seeded.joinToString("\n") { it.toString() }

  private fun notes() =
    viewModel.uiState.value.messagesByModel[model.name].orEmpty().count {
      it is ChatMessageDivider
    }

  @Test
  fun theChatIsSeededAgainBeforeTheNextMessage() {
    send(FACT)

    limit = 2000
    reload()
    send(QUESTION)

    assertTrue(seeded(), "Ilvara" in seeded())
    assertTrue(seeded(), QUESTION !in seeded())
    assertEquals(0, notes())
  }

  @Test
  fun withoutAReloadTheConversationIsLeftAsItIs() {
    send(FACT)
    val resets = runtime.resets

    send(QUESTION)

    assertEquals(resets, runtime.resets)
  }

  @Test
  fun aChatTooLargeForTheNewLimitIsCompacted_withTheSwitchOff() {
    repeat(20) { send("Question $it is about the weather in spring and what it means.") }

    limit = 150
    reload()
    send(QUESTION)

    assertEquals(1, notes())
    assertTrue("${runtime.seeded.size}", runtime.seeded.size < 40)
  }

  @Test
  fun aResetWaitsForALoadThatIsUnderWay() = runBlocking {
    val loaded = CompletableDeferred<Unit>()
    executor.cleanUp {}
    runtime.onLoad = { model ->
      model.markInitialized(FakeConversation(limit))
      loaded.await()
    }
    val config = AgentRuntimeConfig(sessionId = CHAT, model = model, taskId = "llm_chat")
    val context = RuntimeEnvironment.getApplication()

    val loading = launch(Dispatchers.Unconfined) { executor.initialize(context, config) {} }
    // The model already looks loaded here, and the next message asks for its history.
    val seeding =
      launch(Dispatchers.Unconfined) {
        executor.resetSession(
          config.copy(initialMessages = listOf(com.google.ai.edge.litertlm.Message.user(FACT)))
        )
      }
    loaded.complete(Unit)
    loading.join()
    seeding.join()

    assertTrue(seeded(), "Ilvara" in seeded())
  }
}
