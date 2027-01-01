package com.google.ai.edge.gallery.ui.common.chat

/**
 * [messages] with [decodeLine] under the last one, or null when the last one is not a text reply. A
 * reply that was stopped before it wrote any text has nowhere to show the line.
 */
fun withDecodeLine(messages: List<ChatMessage>, decodeLine: String): List<ChatMessage>? {
  val reply = messages.lastOrNull() as? ChatMessageText ?: return null
  if (reply.side != ChatSide.AGENT) return null
  return messages.dropLast(1) + reply.clone().apply { this.decodeLine = decodeLine }
}
