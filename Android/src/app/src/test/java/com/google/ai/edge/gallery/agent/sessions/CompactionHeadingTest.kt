package com.google.ai.edge.gallery.agent.sessions

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CompactionHeadingTest {
  /** What follows a title, so long that a sentence costs far more than its heading. */
  private val body =
    "with quite a lot of further words that explain the step at length, so that the whole " +
      "sentence costs far more than its title does, and then goes on to say a good deal more " +
      "about why that step matters here."

  /** Keeps what says KEEP and drops the rest. */
  private val scorer = UnitScorer { unit, _ -> if ("KEEP" in unit.text) 1f else 0f }

  private val newest = listOf(Entry(true, "Ok?"), Entry(false, "Yes."))

  private fun turn(reply: String, question: String = "How is it done? $body") =
    listOf(Entry(true, question), Entry(false, reply))

  /**
   * Compacts [older] with room for the newest turn, the pieces [kept] and [spare] tokens besides.
   */
  private fun compact(
    older: List<Entry>,
    kept: List<String>,
    spare: Int = 40,
    user: Boolean = false,
  ): Compacted {
    val prefix = if (user) "User said: " else "You said: "
    val budget =
      Compaction.cost(newest) +
        TokenEstimate.message(Compaction.HEADER + "\n") +
        TokenEstimate.message(Compaction.ACKNOWLEDGEMENT) +
        kept.sumOf { TokenEstimate.of("$prefix$it\n") } +
        spare
    val result = Compaction.compact(older + newest, budget, scorer, thin = false)
    assertTrue("${Compaction.cost(result.history)} > $budget", Compaction.cost(result.history) <= budget)
    assertEquals(result, Compaction.compact(older + newest, budget, scorer, thin = false))
    return result
  }

  /** The older part as the model gets it, without its introduction. */
  private fun Compacted.older() = history.first().text.removePrefix(Compaction.HEADER + "\n")

  private fun cost(heading: String) = TokenEstimate.of(heading + "\n")

  @Test
  fun oneItemKeptOfFour_theOthersKeepTheirHeadingsInOrder() {
    val kept = "2. Run KEEP: $body"
    val reply = "1. Install the tools: $body\n$kept\n3. Check the page: $body\n4. Ship it: $body"

    val result = compact(turn(reply), listOf(kept))

    assertEquals("You said: 1. Install the tools: $kept 3. Check the page: 4. Ship it:", result.older())
    // The whole of a shortened item can still be looked up.
    assertTrue(result.dropped.any { it.text == "1. Install the tools: $body" })
    assertEquals(1, result.keptIds.size)
  }

  @Test
  fun noItemKept_noHeadings() {
    val question = "KEEP this question."
    val reply = "- Install: $body\n- Run: $body"

    val result = compact(turn(reply, question), listOf(question), user = true)

    assertEquals("User said: $question", result.older())
  }

  @Test
  fun allItemsKept_nothingIsRepeated() {
    val items = (1..4).map { "$it. Step KEEP $it: $body" }
    val reply = "An opening that goes on $body\n\n" + items.joinToString("\n")

    val result = compact(turn(reply), items)

    assertEquals("You said: " + items.joinToString(" "), result.older())
  }

  @Test
  fun boldTitlesAreHeadings() {
    val kept = "- KEEP $body"
    val reply = "- **Install** $body\n- **Run it:** $body\n- __Check__: $body\n$kept"

    val result = compact(turn(reply), listOf(kept))

    assertEquals("You said: - **Install** - **Run it:** - __Check__: $kept", result.older())
  }

  @Test
  fun aNestedItemKeepsTheHeadingsOfItsListAndOfTheListAroundIt() {
    val kept = "- Browser KEEP: $body"
    val reply =
      "1. Set up: $body\n   - Editor: $body\n   $kept\n2. Publish: $body"

    val result = compact(turn(reply), listOf(kept))

    assertEquals("You said: 1. Set up: - Editor: $kept 2. Publish:", result.older())
  }

  @Test
  fun aNestedListWithNothingKeptGetsNoHeadings() {
    val kept = "2. Publish KEEP: $body"
    val reply = "1. Set up: $body\n   - Editor: $body\n   - Browser: $body\n$kept"

    val result = compact(turn(reply), listOf(kept))

    assertEquals("You said: 1. Set up: $kept", result.older())
  }

  @Test
  fun anItemWithoutAHeadingIsDropped() {
    val kept = "- KEEP $body"
    val reply = "- No title here $body\n- Titled: $body\n$kept"

    val result = compact(turn(reply), listOf(kept))

    assertEquals("You said: - Titled: $kept", result.older())
  }

  @Test
  fun withTooLittleRoom_theOldestListLosesItsHeadingsFirst() {
    val keptOld = "- Old KEEP: $body"
    val keptNew = "- New KEEP: $body"
    val older =
      turn("$keptOld\n- Older title: $body") + turn("- Newer title: $body\n$keptNew")
    val kept = listOf(keptOld, keptNew)

    assertEquals(
      "You said: $keptOld\nYou said: - Newer title: $keptNew",
      compact(older, kept, spare = cost("- Newer title:")).older(),
    )
    assertEquals(
      "You said: $keptOld - Older title:\nYou said: - Newer title: $keptNew",
      compact(older, kept, spare = cost("- Newer title:") + cost("- Older title:")).older(),
    )
    // No room for any: the chosen sentences all stay.
    assertEquals("You said: $keptOld\nYou said: $keptNew", compact(older, kept, spare = 0).older())
  }

  @Test
  fun numbersKeepTheirValues() {
    val kept = "8. KEEP $body"
    val reply = "7. Seventh: $body\n$kept\n10. Tenth: $body"

    assertEquals("You said: 7. Seventh: $kept 10. Tenth:", compact(turn(reply), listOf(kept)).older())
  }

  @Test
  fun aNumberedListGoesOnPastAParagraphAndCode() {
    val kept = "3. KEEP $body"
    val reply =
      "1. First: $body\n\nAn aside. $body\n\n2. Second: $body\n```\n- not: an item\n```\n$kept"

    val text = compact(turn(reply), listOf(kept)).older()

    assertTrue(text, text.startsWith("You said: 1. First:"))
    assertTrue(text, text.indexOf("2. Second:") in 1 until text.indexOf(kept))
    assertTrue(text, "not: an item" !in text)
  }

  @Test
  fun aNewHeadingEndsAList() {
    val kept = "- KEEP $body"
    val reply = "- Apart: $body\n\n## Other\n\n$kept"

    val text = compact(turn(reply), listOf(kept)).older()

    assertTrue(text, "Apart:" !in text)
  }

  @Test
  fun aHeadingIsAShortTitle() {
    assertEquals(
      "2. Verify that your HTML is set up correctly:",
      Compaction.heading("2. Verify that your HTML is set up correctly: Make sure it is."),
    )
    assertEquals("* **Bold title**", Compaction.heading("  * **Bold title** and more"))
    assertNull(
      Compaction.heading("- one two three four five six seven eight nine ten eleven twelve more: x")
    )
    assertNull(Compaction.heading("- Do this. Then that: x"))
    assertNull(Compaction.heading("- See https://example.com at 3:00 today"))
    assertNull(Compaction.heading("Not an item: x"))
  }
}
