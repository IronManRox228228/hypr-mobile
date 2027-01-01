package com.google.ai.edge.gallery.agent.sessions

import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class LookupTest {
  private val entries =
    listOf(
      Entry(true, "The spare key is under the blue flowerpot."),
      Entry(false, "Understood. I will keep that in mind."),
    ) +
      (1..20).flatMap {
        listOf(
          Entry(true, "Question $it is about the weather in spring."),
          Entry(false, "Answer $it is about clouds."),
        )
      }

  private fun compacted(): CompactionMemory.State {
    val result = Compaction.compact(entries, 120)
    return CompactionMemory.State(result.dropped, 100, entries.size, 1.0).also {
      CompactionMemory.put("chat", it)
    }
  }

  @After fun clear() = CompactionMemory.clear()

  @Test
  fun aDroppedFactIsFound_andPutBeforeTheMessage() {
    val stored = entries.toList()
    compacted()

    val sent = CompactionMemory.withLookup("chat", "Where is the spare key?")

    assertTrue(sent, sent.startsWith("Earlier in this chat:\n- User said: The spare key"))
    assertTrue(sent.endsWith("\n\nWhere is the spare key?"))
    assertEquals(stored, entries)
  }

  @Test
  fun noMatchAddsNothing_andNeitherDoesAChatThatWasNotCompacted() {
    compacted()

    assertEquals("Explain quantum tunnelling", CompactionMemory.withLookup("chat", "Explain quantum tunnelling"))
    assertEquals("Where is the key?", CompactionMemory.withLookup("other", "Where is the key?"))
  }

  @Test
  fun aPieceIsAddedOnlyOnce() {
    compacted()
    CompactionMemory.withLookup("chat", "Where is the spare key?")

    val again = CompactionMemory.withLookup("chat", "Where is the spare key?")

    assertTrue(again, "flowerpot" !in again)
  }

  @Test
  fun atMostThreePiecesWithinTheLimit() {
    val dropped =
      (0 until 40).map { DroppedUnit(it, true, if (it < 8) "zebra fact $it" else "other $it") }

    val found = Lookup.find("zebra", dropped, emptySet())

    assertEquals(3, found.size)
    assertTrue(TokenEstimate.of(Lookup.before("", found)) <= Lookup.MAX_TOKENS)
  }

  @Test
  fun wordsAreFoundInAnyCaseAndScript() {
    val dropped =
      listOf(DroppedUnit(0, true, "मेरी बिल्ली का नाम मोती है")) +
        (1..20).map { DroppedUnit(it, false, "unrelated sentence $it") }

    assertEquals(listOf(0), Lookup.find("बिल्ली का नाम?", dropped, emptySet()).map { it.id })
    assertEquals(listOf("zebra", "crossing"), Lookup.words("The ZEBRA is at the Crossing"))
  }

  @Test
  fun theEstimateOnlyEverRaises() {
    CompactionMemory.noteScale("m", 50, 100)
    assertEquals(1.0, CompactionMemory.scale("m"), 0.0)
    CompactionMemory.noteScale("m", 150, 100)
    assertEquals(1.5, CompactionMemory.scale("m"), 0.0)
  }
}
