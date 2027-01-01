package com.google.ai.edge.gallery.ui.common.chat

import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

private const val GB = 1024L * 1024 * 1024

class RingValuesTest {
  private fun context(tokens: Int?, limit: Int? = 1000, npu: Boolean = false) =
    RingValues(tokens = tokens, tokenLimit = limit, npuReads = npu)

  @Test
  fun bothValuesAreWrittenTheSameWay() {
    val values =
      RingValues(
        memoryBytes = 31 * GB / 10,
        totalMemoryBytes = 74 * GB / 10,
        tokens = 1210,
        tokenLimit = 2048,
      )

    assertEquals("3.1 GB of 7.4 GB (42%)", values.memoryText)
    assertEquals("1,210 of 2,048 tokens (59%)", values.contextText)
    assertEquals("Memory 42 percent, context 59 percent. Opens details.", values.spoken)
  }

  @Test
  fun anEstimateSaysAbout() {
    val values = RingValues(tokens = 1210, tokenLimit = 2048, estimated = true)

    assertEquals("about 1,210 of 2,048 tokens (59%)", values.contextText)
    assertTrue("context about 59 percent" in values.spoken)
  }

  @Test
  fun unknownValuesStayUnknown() {
    val values = RingValues(memoryBytes = GB, tokens = 5)

    assertNull(values.memory)
    assertNull(values.contextText)
    assertEquals("Memory not available, context not available. Opens details.", values.spoken)
  }

  @Test
  fun exactlySeventyPercentIsNotHigh_andThePercentNeverSaysOtherwise() {
    assertFalse(context(700).context!!.isHigh)
    assertEquals(70, context(700).context!!.percent)
    assertTrue(context(7001, 10000).context!!.isHigh)
    assertEquals(71, context(7001, 10000).context!!.percent)
    assertEquals(70, context(6999, 10000).context!!.percent)
    assertFalse(context(6999, 10000).context!!.isHigh)
    assertEquals(contextColour(context(700)), contextColour(context(0)))
    assertTrue(contextColour(context(701)) != contextColour(context(700)))
    assertTrue(context(901).context!!.isAlmostFull)
    assertFalse(context(900).context!!.isAlmostFull)
  }

  @Test
  fun theNpuMarkShowsOnlyWhenTheChatRunsPastWhatTheNpuReads() {
    assertEquals(0.5f, context(1, 4096, npu = true).npuMark)
    assertNull(context(1, 2048, npu = true).npuMark)
    assertNull(context(1, 4096).npuMark)
  }

  @Test
  fun aCountOfZeroWithUnreadTextIsUnknown_andANewChatIsEmpty() {
    assertNull(knownTokens(0, hasUnreadText = true))
    assertEquals(0, knownTokens(0, hasUnreadText = false))
    assertEquals(812, knownTokens(812, hasUnreadText = true))
    assertNull(knownTokens(null, hasUnreadText = false))
  }

  @Test
  fun nothingIsReadOrShownWhileAReplyRuns() = runBlocking {
    var reads = 0
    val shown = mutableListOf<RingValues>()
    val read = suspend {
      reads++
      RingValues(tokens = reads)
    }

    readRings(replying = true, repeat = false, read) { shown += it }
    readRings(replying = true, repeat = true, read) { shown += it }

    assertEquals(0, reads)
    assertTrue(shown.isEmpty())

    readRings(replying = false, repeat = false, read) { shown += it }

    assertEquals(listOf(RingValues(tokens = 1)), shown)
  }
}
