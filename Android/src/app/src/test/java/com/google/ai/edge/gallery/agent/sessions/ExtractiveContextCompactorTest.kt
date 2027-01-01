package com.google.ai.edge.gallery.agent.sessions

import com.google.ai.edge.gallery.runtime.testingModelHelper
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

private const val LIMIT = 1000

class ExtractiveContextCompactorTest {
  private val runtime = FakeRuntime()
  private val conversation = FakeConversation(LIMIT)
  private val model = loadedModel(conversation)
  private val sessions = FakeSessions(chat(30))
  private val compactor = ExtractiveContextCompactor(sessions)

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

  private fun compact(
    config: SessionConfig? = null,
    force: Boolean = false,
    onlyIfItDoesNotFit: Boolean = false,
  ) = runBlocking {
    compactor.compactContextReportingSize(CHAT, model, config, null, force, onlyIfItDoesNotFit)
  }

  private fun withTools(description: String) =
    SessionConfig(model = model, taskId = "agent", tools = listOf(describedTool(description)))

  @Test
  fun toolsAreMeasuredByTheirDescriptions() {
    val short = toolTokens(listOf(describedTool("Looks something up.")))
    val long = toolTokens(listOf(describedTool("Looks something up. ".repeat(50))))

    assertEquals(0, toolTokens(listOf()))
    assertTrue("$short", short in 20..80)
    assertTrue("$short $long", long > short + 200)
  }

  @Test
  fun notAgainUntilTheChatHasGrown() {
    conversation.count = 800
    assertEquals(CompactionResult.COMPACTED, compact().result)
    // The first reply shows that the fixed part is far larger than was thought.
    CompactionMemory.state(CHAT)!!.learnBaseline(800, 20)

    // The next one leaves it over the trigger, but barely larger.
    conversation.count = 820
    assertEquals(CompactionResult.NOT_NEEDED, compact().result)
    assertEquals(1, runtime.resets)

    conversation.count = 940
    assertEquals(CompactionResult.COMPACTED, compact().result)
  }

  @Test
  fun aFullChatIsCompactedEvenWithoutGrowth() {
    conversation.count = 800
    compact()
    CompactionMemory.state(CHAT)!!.learnBaseline(950, 20)

    conversation.count = 970
    assertEquals(CompactionResult.COMPACTED, compact().result)
  }

  @Test
  fun withTheSwitchOff_aRestoredChatThatFitsIsLeftAlone() {
    // A restored chat, not yet read by the engine.
    conversation.count = 800

    assertEquals(CompactionResult.NOT_NEEDED, compact(onlyIfItDoesNotFit = true).result)
    assertEquals(0, runtime.resets)
    assertEquals(CompactionResult.COMPACTED, compact().result)
  }

  @Test
  fun thinningIsOffUnlessThePropertyIsOne() {
    assertTrue(!thinningFrom(""))
    assertTrue(!thinningFrom("0"))
    assertTrue(thinningFrom("1"))
  }

  @Test
  fun withTheSwitchOff_aRestoredChatThatDoesNotFitIsCompacted() {
    sessions.messages = chat(80)
    conversation.count = 0

    val report = compact(onlyIfItDoesNotFit = true)

    assertEquals(CompactionResult.COMPACTED, report.result)
    assertTrue("${report.tokensBefore}", report.tokensBefore!! > LIMIT)
    assertTrue("${report.tokensAfter}", report.tokensAfter!! < LIMIT / 2)
  }

  @Test
  fun toolsThatLeaveNoRoomStopAutomaticCompaction() {
    val config = withTools("Looks something up in a very long list of things. ".repeat(70))
    assertTrue(toolTokens(config.tools) > LIMIT * 8 / 10)
    conversation.count = 900

    val report = compact(config)

    assertEquals(CompactionResult.NOT_NEEDED, report.result)
    assertTrue(report.noRoom)
    assertEquals(0, runtime.resets)
    // The button on the banner is the user's own choice.
    assertEquals(CompactionResult.COMPACTED, compact(config, force = true).result)
  }
}
