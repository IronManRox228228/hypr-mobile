package com.google.ai.edge.gallery.ui.common.chat

import com.google.ai.edge.gallery.proto.ChatMessageProto
import com.google.ai.edge.gallery.proto.ChatSideProto
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class DecodeLineMessageTest {
  private val line = "Decode: CPU, 12 tokens, 12.4 tok/s"

  @Test
  fun stoppedReply_getsTheLine() {
    val messages =
      listOf(
        ChatMessageText(content = "question", side = ChatSide.USER),
        ChatMessageText(content = "half a rep", side = ChatSide.AGENT, prefillLine = "Prefill: CPU"),
      )

    val reply = withDecodeLine(messages, line)!!.last() as ChatMessageText

    assertEquals(line, reply.decodeLine)
    assertEquals("half a rep", reply.content)
    assertEquals("Prefill: CPU", reply.prefillLine)
  }

  @Test
  fun stoppedBeforeAnyText_changesNothing() {
    assertNull(withDecodeLine(listOf(ChatMessageText("question", ChatSide.USER)), line))
  }

  @Test
  fun lineIsSavedWithTheChat() = runBlocking {
    val reply = ChatMessageText(content = "reply", side = ChatSide.AGENT, decodeLine = line)

    val saved = ChatMessageMapper.serializeMessage(reply, sessionId = "s")!!
    val restored = ChatMessageMapper.deserializeProtoMessage(saved) as ChatMessageText

    assertEquals(line, restored.decodeLine)
  }

  @Test
  fun chatSavedWithoutTheLine_stillLoads() = runBlocking {
    val old =
      ChatMessageProto.newBuilder()
        .setMessageType("TEXT")
        .setContent("reply")
        .setSide(ChatSideProto.CHAT_SIDE_MODEL)
        .setPrefillLine("Prefill: CPU")
        .build()

    val restored = ChatMessageMapper.deserializeProtoMessage(old) as ChatMessageText

    assertEquals("reply", restored.content)
    assertEquals("Prefill: CPU", restored.prefillLine)
    assertEquals("", restored.decodeLine)
  }
}
