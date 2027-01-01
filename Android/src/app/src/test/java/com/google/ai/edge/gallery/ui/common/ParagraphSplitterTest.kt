package com.google.ai.edge.gallery.ui.common

import com.google.ai.edge.gallery.ui.common.chat.ContextCompactionStatus
import com.google.ai.edge.gallery.ui.common.chat.isBeingWritten
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ParagraphSplitterTest {
  private fun split(text: String) = ParagraphSplitter().update(text)

  @Test
  fun splitsAtBlankLines() {
    assertEquals(Paragraphs(listOf("One\ntwo", "Three"), "Four"), split("One\ntwo\n\n\nThree\n \nFour"))
  }

  @Test
  fun emptyText() {
    assertEquals(Paragraphs(listOf(), ""), split(""))
    assertEquals(Paragraphs(listOf(), ""), split("\n\n"))
  }

  @Test
  fun aBlankLineThatMayStillGrowDoesNotFinishAParagraph() {
    assertEquals(Paragraphs(listOf(), "One\n "), split("One\n "))
  }

  @Test
  fun crlfIsReadAsLineEnds() {
    assertEquals(Paragraphs(listOf("One\ntwo"), "Three"), split("One\r\ntwo\r\n\r\nThree\r\n"))
  }

  @Test
  fun aCodeFenceKeepsItsBlankLines() {
    val code = "```kotlin\nval a = 1\n\n~~~\nval b = 2\n```"

    assertEquals(Paragraphs(listOf(code), "After"), split("$code\n\nAfter"))
    assertEquals(Paragraphs(listOf(), "```\na\n\nb"), split("```\na\n\nb"))
  }

  @Test
  fun appendingNeverChangesFinishedParagraphs() {
    val text = "# Title\r\n\r\nSome **bold** words.\n\n```\ncode\n\nmore\n```\n\n- one\n- two\n\nEnd."
    val splitter = ParagraphSplitter()
    var before = listOf<String>()
    for (length in 0..text.length) {
      val now = splitter.update(text.substring(0, length))
      assertEquals(before, now.finished.take(before.size))
      // The same as reading it all at once.
      assertEquals(split(text.substring(0, length)), now)
      before = now.finished
    }
    assertEquals(4, before.size)
  }

  @Test
  fun aDifferentTextStartsAfresh() {
    val splitter = ParagraphSplitter()
    splitter.update("One\n\nTwo")

    assertEquals(Paragraphs(listOf("Other"), ""), splitter.update("Other\n\n"))
  }

  @Test
  fun onlyTheLastMessageOfARunningReplyIsBeingWritten() {
    assertTrue(isBeingWritten(inProgress = true, compaction = null, isLast = true))
    // Ended, stopped or failed.
    assertFalse(isBeingWritten(inProgress = false, compaction = null, isLast = true))
    // Something followed it, such as an error or a tool's panel.
    assertFalse(isBeingWritten(inProgress = true, compaction = null, isLast = false))
    assertFalse(isBeingWritten(true, ContextCompactionStatus.COMPACTING, isLast = true))
  }
}
