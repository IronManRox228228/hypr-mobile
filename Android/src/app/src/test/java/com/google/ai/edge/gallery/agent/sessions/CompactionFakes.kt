package com.google.ai.edge.gallery.agent.sessions

import android.content.Context
import android.graphics.Bitmap
import com.google.ai.edge.gallery.data.ChatSessionRepository
import com.google.ai.edge.gallery.data.Model
import com.google.ai.edge.gallery.data.markInitialized
import com.google.ai.edge.gallery.proto.ChatMessageProto
import com.google.ai.edge.gallery.proto.ChatSessionProto
import com.google.ai.edge.gallery.proto.ChatSideProto
import com.google.ai.edge.gallery.runtime.CleanUpListener
import com.google.ai.edge.gallery.runtime.LlmConversationInstance
import com.google.ai.edge.gallery.runtime.LlmModelHelper
import com.google.ai.edge.gallery.runtime.ResultListener
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.OpenApiTool
import com.google.ai.edge.litertlm.ToolProvider
import com.google.ai.edge.litertlm.tool
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flowOf

internal const val CHAT = "chat"

/** A loaded engine that only says how full it is. */
internal class FakeConversation(override val contextLimit: Int) : LlmConversationInstance {
  var count = 0

  override fun getTokenCount(): Int = count

  override fun sendMessage(prompt: String, maxOutputTokens: Int?): Message =
    throw UnsupportedOperationException()
}

/** Keeps what it was last given, and replies with [reply]. */
internal class FakeRuntime : LlmModelHelper {
  var resets = 0
  var seeded: List<Message> = listOf()
  var input = ""
  var reply = "Noted."
  /** What loading an engine does. */
  var onLoad: suspend (Model) -> Unit = {}

  override fun initialize(
    context: Context,
    model: Model,
    taskId: String,
    supportImage: Boolean,
    supportAudio: Boolean,
    onDone: (String) -> Unit,
    systemInstruction: Contents?,
    tools: List<ToolProvider>,
    enableConversationConstrainedDecoding: Boolean,
    initialMessages: List<Message>,
    coroutineScope: CoroutineScope?,
    enableResponseFormat: Boolean,
  ) {}

  override suspend fun loadModel(
    context: Context,
    model: Model,
    taskId: String,
    supportImage: Boolean,
    supportAudio: Boolean,
    onProgress: (String) -> Unit,
  ): String? {
    onLoad(model)
    return null
  }

  override fun resetConversation(
    model: Model,
    supportImage: Boolean,
    supportAudio: Boolean,
    systemInstruction: Contents?,
    tools: List<ToolProvider>,
    enableConversationConstrainedDecoding: Boolean,
    initialMessages: List<Message>,
    enableResponseFormat: Boolean,
  ) {
    resets++
    seeded = initialMessages
  }

  override fun resetConversationOrThrow(
    model: Model,
    supportImage: Boolean,
    supportAudio: Boolean,
    systemInstruction: Contents?,
    tools: List<ToolProvider>,
    enableConversationConstrainedDecoding: Boolean,
    initialMessages: List<Message>,
    enableResponseFormat: Boolean,
  ) {
    resets++
    seeded = initialMessages
  }

  override fun cleanUp(model: Model, onDone: () -> Unit) {
    model.instance = null
    onDone()
  }

  override fun runInference(
    model: Model,
    input: String,
    resultListener: ResultListener,
    cleanUpListener: CleanUpListener,
    onError: (message: String) -> Unit,
    images: List<Bitmap>,
    audioClips: List<ByteArray>,
    coroutineScope: CoroutineScope?,
    extraContext: Map<String, String>,
    responseJsonSchema: String?,
  ) {
    this.input = input
    resultListener(reply, true, null)
  }

  override fun stopResponse(model: Model) {}
}

internal class FakeSessions(var messages: List<ChatMessageProto> = listOf()) :
  ChatSessionRepository {
  private fun all() =
    listOf(ChatSessionProto.newBuilder().setSessionId(CHAT).addAllMessages(messages).build())

  override val chatSessions: Flow<List<ChatSessionProto>>
    get() = flowOf(all())

  override suspend fun getAllChatSessions(): List<ChatSessionProto> = all()

  override suspend fun saveChatSession(session: ChatSessionProto) {
    if (session.sessionId == CHAT) messages = session.messagesList
  }

  override suspend fun deleteChatSession(sessionId: String) {}

  override suspend fun clearAllChatSessions() {}
}

internal fun stored(user: Boolean, text: String): ChatMessageProto =
  ChatMessageProto.newBuilder()
    .setMessageType("TEXT")
    .setSide(if (user) ChatSideProto.CHAT_SIDE_USER else ChatSideProto.CHAT_SIDE_MODEL)
    .setContent(text)
    .build()

/** A chat with one fact near its start, followed by [turns] unrelated exchanges. */
internal fun chat(turns: Int): List<ChatMessageProto> =
  listOf(
    stored(true, "The spare key is under the blue flowerpot."),
    stored(false, "Understood. I will keep that in mind."),
  ) +
    (1..turns).flatMap {
      listOf(
        stored(true, "Question $it is about the weather in spring and what it means."),
        stored(false, "Answer $it is about clouds, rain and the wind from the west."),
      )
    }

internal fun loadedModel(conversation: FakeConversation): Model =
  Model(name = "fake").also { it.markInitialized(conversation) }

internal fun describedTool(description: String): ToolProvider =
  tool(
    object : OpenApiTool {
      override fun getToolDescriptionJsonString(): String =
        """{"name":"look_up","description":"$description","parameters":{"type":"object"}}"""

      override fun execute(paramsJsonString: String): String = ""
    }
  )
