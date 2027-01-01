package com.google.ai.edge.gallery.agent.sessions

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class CompactionFillTest {
  private fun user(text: String) = Entry(true, text)

  private fun model(text: String) = Entry(false, text)

  private val newest = listOf(user("What was it about?"), model("A lighthouse."))

  /** A reply in plain paragraphs, which keeps only its opening by the selection rules. */
  private fun story(name: String, count: Int = 30) =
    (1..count).chunked(5).joinToString("\n\n") { group ->
      group.joinToString(" ") { "$name sentence $it tells what happened next by the sea." }
    }

  private val entries =
    listOf(
      user("Write about the old keeper."),
      model(story("Older")),
      user("Now write about the boat."),
      model(story("Newer")),
    ) + newest

  private fun compact(budget: Int) =
    Compaction.compact(entries, budget).also {
      assertTrue("${Compaction.cost(it.history)} > $budget", Compaction.cost(it.history) <= budget)
      assertEquals(it, Compaction.compact(entries, budget))
    }

  private fun Compacted.text() = history.first().text

  private fun Compacted.shown(name: String) =
    Regex("$name sentence (\\d+) ").findAll(text()).map { it.groupValues[1].toInt() }.toList()

  @Test
  fun spareRoomIsFilledWithMoreOfTheNewestReplyFromItsStart() {
    val result = compact(450)

    val newer = result.shown("Newer")
    assertTrue("$newer", newer.size > 5)
    assertEquals((1..newer.size).toList(), newer)
    assertEquals(listOf(1), result.shown("Older"))
    assertTrue("${Compaction.cost(result.history)}", Compaction.cost(result.history) > 360)
  }

  @Test
  fun anOlderReplyIsFilledOnlyOnceTheNewerOneIsIn() {
    val result = compact(900)

    assertEquals((1..30).toList(), result.shown("Newer"))
    val older = result.shown("Older")
    assertTrue("$older", older.size > 3)
    assertEquals((1..older.size).toList(), older)
    // The older reply is still written before the newer one.
    assertTrue(result.text().indexOf("Older sentence 2 ") < result.text().indexOf("Newer sentence 1 "))
  }

  @Test
  fun aFilledSentenceIsNoLongerDropped() {
    val result = compact(450)

    val shown = result.shown("Newer").size
    val dropped = result.dropped.map { it.text }
    assertTrue(dropped.none { it.startsWith("Newer sentence $shown ") })
    assertTrue(dropped.any { it.startsWith("Newer sentence ${shown + 1} ") })
  }

  @Test
  fun nothingIsFilledWhileASentenceOfTheUsersIsLeftOut() {
    val asked = (1..40).joinToString(" ") { "Detail $it of the request matters a lot here." }

    val result =
      Compaction.compact(listOf(user(asked), model(story("Newer"))) + newest, 400)

    assertTrue(result.dropped.any { it.user })
    assertTrue("Newer sentence" !in result.history.first().text)
  }
}
