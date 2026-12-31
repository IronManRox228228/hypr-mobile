package com.google.ai.edge.gallery.ui.common.chat

import com.google.ai.edge.gallery.ui.hypr.SheetStill
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class StillWhileReplyingTest {
  private val prompt = ChatMessageText(content = "hi", side = ChatSide.USER)
  private val reply = ChatMessageText(content = "hello", side = ChatSide.AGENT)

  @Test
  fun theScreenIsStillWhileAnyModelIsGenerating() {
    assertFalse(SheetStill.isGenerating)
    SheetStill.begin()
    SheetStill.begin()
    SheetStill.end()
    assertTrue(SheetStill.isGenerating)
    SheetStill.end()
    assertFalse(SheetStill.isGenerating)
  }

  @Test
  fun aPromptJustSentIsJumpedTo() {
    assertTrue(isJustSent(listOf(prompt)))
    assertTrue(isJustSent(listOf(reply, prompt)))
    assertTrue(isJustSent(listOf(prompt, ChatMessageLoading())))
  }

  @Test
  fun anOldChatIsNot() {
    assertFalse(isJustSent(listOf(prompt, reply)))
    assertFalse(isJustSent(emptyList()))
  }
}
