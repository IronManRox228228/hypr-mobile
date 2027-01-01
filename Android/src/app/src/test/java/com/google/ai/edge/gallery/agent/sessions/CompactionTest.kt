package com.google.ai.edge.gallery.agent.sessions

import com.google.ai.edge.gallery.proto.ChatMessageProto
import com.google.ai.edge.gallery.proto.ChatSideProto
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CompactionTest {
  private fun user(text: String) = Entry(true, text)

  private fun model(text: String) = Entry(false, text)

  private fun filler(n: Int) =
    (1..n).flatMap {
      listOf(
        user("Question number $it asks about the weather. Is it going to rain?"),
        model("Answer $it says yes. It goes on for a while. It adds more detail than needed."),
      )
    }

  private fun check(result: Compacted, budget: Int) {
    assertTrue("${Compaction.cost(result.history)} > $budget", Compaction.cost(result.history) <= budget)
    result.history.forEachIndexed { i, entry ->
      assertEquals("turn $i", i % 2 == 0, entry.user)
      assertTrue(entry.text.isNotBlank())
    }
    assertEquals(0, result.history.size % 2)
  }

  private fun compact(entries: List<Entry>, budget: Int) =
    Compaction.compact(entries, budget).also { check(it, budget) }

  @Test
  fun theSameInputGivesTheSameOutput() {
    assertEquals(compact(filler(30), 400), compact(filler(30), 400))
  }

  @Test
  fun aShortChatIsLeftAlone() {
    val result = compact(filler(2), 1000)

    assertEquals(filler(2), result.history)
    assertTrue(!result.changed)
  }

  @Test
  fun theNewestTurnsStayWordForWord_andTheRestIsIntroducedAsEarlier() {
    val result = compact(filler(30), 500)

    assertEquals(filler(30).takeLast(2), result.history.takeLast(2))
    assertTrue(result.history.first().text.startsWith(Compaction.HEADER))
    assertEquals(Compaction.ACKNOWLEDGEMENT, result.history[1].text)
    assertTrue(result.changed)
  }

  @Test
  fun whatTheUserSaidAboutThemselvesOutlastsTheRest() {
    val entries =
      listOf(user("My name is Asha and I am vegetarian. The sky looks grey."), model("Noted.")) +
        filler(30)

    val text = compact(entries, 300).history.first().text

    assertTrue(text, "My name is Asha and I am vegetarian." in text)
    assertTrue(text, "The sky looks grey." !in text)
  }

  @Test
  fun repliesGoBeforeTheUsersSentences() {
    val text = compact(filler(30), 500).history.first().text

    assertTrue("User said:" in text)
    assertTrue(text, "You said:" !in text)
  }

  @Test
  fun aVeryLongLastMessageLosesTheReplyFirstAndThenItself() {
    val long = "word ".repeat(3000)

    val replyOnly = compact(listOf(user("Short question?"), model(long)), 200)
    assertEquals("Short question?", replyOnly.history[0].text)
    assertTrue(replyOnly.history[1].text.endsWith("[cut]"))
    assertTrue(replyOnly.cut)

    val both = compact(listOf(user(long), model(long)), 200)
    assertTrue(both.history[0].text.endsWith("[cut]"))
    assertTrue(both.dropped.isNotEmpty())
  }

  @Test
  fun codeBecomesOneLine() {
    val code = "```python\n" + "print(1)\n".repeat(42) + "```"

    val result = compact(listOf(user(code), model(code)) + filler(3), 250)

    assertTrue(result.history.first().text, "[code, 42 lines, python]" in result.history.first().text)
    assertTrue(result.history.none { "print(1)" in it.text })
  }

  @Test
  fun aPastedBlockBecomesOneLine() {
    val log = (1..40).joinToString("\n") { "2027-01-01 12:00:$it worker started pid $it" }

    val text = compact(listOf(user(log), model("Seen.")) + filler(3), 300).history.first().text

    assertTrue(text, "[pasted text, 40 lines]" in text)
  }

  @Test
  fun ofAReplyTheOpeningHeadingsAndListItemsStay() {
    val reply =
      "Here is the plan. Extra words here.\n\n## Steps\n- Boil water. Then wait.\n- Add rice. Stir."
    val entries = listOf(user("How do I cook rice?"), model(reply)) + filler(12)

    val text = compact(entries, 1200.coerceAtMost(Compaction.cost(entries) - 1)).history.first().text

    for (kept in listOf("Here is the plan.", "## Steps", "- Boil water.", "- Add rice.")) {
      assertTrue("$kept in $text", kept in text)
    }
    for (left in listOf("Extra words here.", "Then wait.", "Stir.")) assertTrue(left !in text)
  }

  @Test
  fun emptyMessagesEmojiAndOtherScriptsAreSafe() {
    val entries =
      listOf(
        model("A reply with nothing before it."),
        user(""),
        user("मेरा नाम आशा है। मुझे चाय पसंद है।"),
        model("   "),
        model("ठीक है।"),
        user("😀".repeat(500)),
        model("你好。".repeat(100)),
        user("A question with no reply yet"),
      )

    for (budget in listOf(-5, 0, 10, 30, 80, 300, 900, 5000)) {
      val result = Compaction.compact(entries, budget)
      check(result, budget.coerceAtLeast(0))
      // No half of a pair of surrogates at a cut.
      assertTrue(result.history.none { e -> e.text.encodeToByteArray().decodeToString() != e.text })
    }
  }

  @Test
  fun anythingTheModelNeverSawIsLeftOut_andPicturesAndSoundBecomeNotes() {
    fun stored(type: String, side: ChatSideProto, content: String = "") =
      ChatMessageProto.newBuilder().setMessageType(type).setSide(side).setContent(content).build()

    val entries =
      listOf(
          stored("IMAGE", ChatSideProto.CHAT_SIDE_USER),
          stored("AUDIO_CLIP", ChatSideProto.CHAT_SIDE_USER),
          stored("TEXT", ChatSideProto.CHAT_SIDE_USER, "What is this?"),
          stored("THINKING", ChatSideProto.CHAT_SIDE_MODEL, "hmm"),
          stored("INFO", ChatSideProto.CHAT_SIDE_MODEL, "tool ran"),
          stored("TEXT", ChatSideProto.CHAT_SIDE_MODEL, "A cat."),
        )
        .mapNotNull(::toEntry)

    assertEquals(
      listOf(user("[image]"), user("[audio clip]"), user("What is this?"), model("A cat.")),
      entries,
    )
    assertEquals(
      listOf(user("[image]\n\n[audio clip]\n\nWhat is this?"), model("A cat.")),
      compact(entries, 500).history,
    )
  }

  @Test
  fun aSecondCompactionStartsFromTheWholeStoredChat() {
    val first = filler(20)
    val more = first + filler(20)

    val once = compact(more, 400)

    // The introduction of the earlier part is not itself taken for part of the chat.
    assertEquals(1, once.history.count { Compaction.HEADER in it.text })
    assertEquals(once, compact(more, 400))
  }

  @Test
  fun randomChatsAlwaysGiveValidTurnsWithinTheBudget() {
    val random = java.util.Random(7)
    val pieces =
      listOf(
        "I am here. ", "Remember this! ", "```kotlin\n", "x = 1\n", "```\n", "- item. more\n",
        "# Head\n", "\n\n", "नमस्ते। ", "😀", "好。", "word ".repeat(40), " ", "2024 ",
      )
    repeat(400) {
      val entries =
        List(random.nextInt(14)) {
          Entry(
            random.nextBoolean(),
            List(random.nextInt(12)) { pieces[random.nextInt(pieces.size)] }.joinToString(""),
          )
        }
      val budget = random.nextInt(600)
      check(Compaction.compact(entries, budget), budget)
    }
  }

  @Test
  fun aStopBeforeTheResetLeavesTheConversationAlone() = runBlocking {
    var reset = false
    val job = Job()
    try {
      withContext(job) {
        compactAndReset(filler(30), 300, onStart = { job.cancel() }) { reset = true }
      }
    } catch (e: CancellationException) {}

    assertTrue(!reset)
  }

  @Test
  fun nothingToShortenResetsNothing() = runBlocking {
    assertNull(compactAndReset(filler(1), 1000, {}) { throw AssertionError("reset") })
  }

  @Test
  fun idsAreLoggedAsRanges() {
    assertEquals("0-2,5,7-8", ranges(listOf(0, 1, 2, 5, 7, 8)))
  }
}
