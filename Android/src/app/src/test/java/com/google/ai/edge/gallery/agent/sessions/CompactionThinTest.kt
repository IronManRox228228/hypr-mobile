package com.google.ai.edge.gallery.agent.sessions

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class CompactionThinTest {
  private val newest = listOf(Entry(true, "Ok?"), Entry(false, "Yes."))

  /** Long enough that something has to go, so the chat is compacted. */
  private val tail = (1..60).joinToString(" ") { "Padding sentence $it is here to be left out." }

  /** [reply] as an older reply after compaction, with everything of it in. */
  private fun older(reply: String, question: String = "Tell me about the harbour."): String {
    // The newest turn is over half of the budget, so that the reply under test is an older one,
    // and that one is the first to be filled.
    val entries =
      listOf(
        Entry(true, "Go on."),
        Entry(false, tail),
        Entry(true, question),
        Entry(false, reply),
        Entry(true, "Ok?"),
        Entry(false, tail + " " + tail),
      )
    val result = Compaction.compact(entries, Compaction.cost(entries) - 40, thin = true)
    return result.history.first().text.substringAfter("$question\nYou said: ")
  }

  private fun unchanged(reply: String) = assertEquals(reply, older(reply))

  @Test
  fun unlessAskedForNothingIsThinnedAndTheWordsAreTheOriginalOnes() {
    val reply = "The boat was very old! She had basically repaired it with a care."
    val entries =
      listOf(
        Entry(true, "Go on."),
        Entry(false, tail),
        Entry(true, "And the boat?"),
        Entry(false, reply),
        Entry(true, "Ok?"),
        Entry(false, tail + " " + tail),
      )

    val result = Compaction.compact(entries, Compaction.cost(entries) - 40)

    assertTrue(result.history.first().text, "You said: $reply" in result.history.first().text)
    assertEquals(0, result.wordsDropped)
    assertEquals(0, result.tokensSaved)
  }

  @Test
  fun articlesAndEmptyIntensifiersAreDroppedFromAnOlderReply() {
    assertEquals(
      "Boat was old and she had repaired it with care. Lamp was bright.",
      older(
        "The boat was very old and she had basically repaired it with a care. " +
          "The lamp was actually really bright."
      ),
    )
  }

  @Test
  fun everythingThatCarriesTheMeaningStays() {
    assertEquals(
      "He did not ever go to sea, and he had no boat of his own. Was it 3 or 4 of them: none?",
      older(
        "He did not ever go to the sea, and he had no boat of his own. " +
          "Was it 3 or 4 of them: none?"
      ),
    )
  }

  @Test
  fun aWordThatChangesTheMeaningStays() {
    assertEquals(
      "It was fight for a just cause and that was not just game.",
      older("It was the fight for a just cause and that was not just a game."),
    )
    unchanged("They were not really sure and it was not very far from here.")
    unchanged("That was the very first time that they had a few of them.")
    unchanged("There were just three of them and it was quite a few years for her.")
    unchanged("He asked for a lot of help with plan a and option a for this.")
    unchanged("They were from The Hague and had seen the Atlantic with her.")
    unchanged("She would put it simply, and they would live simply in that.")
    unchanged("She sells just fish to them, and it is not in the way of that.")
    unchanged("He was the very man that they had all the time with them.")
    unchanged("Then you pick the one that is for them.")
    unchanged("It was out of the question for them, in the case of this one.")
  }

  @Test
  fun justIsDroppedOnlyBeforeWhatIsDone() {
    assertEquals("They wanted to help her with it.", older("They just wanted to help her with it."))
  }

  @Test
  fun otherLanguagesStayAsTheyAre() {
    unchanged("Woh log ghar pe the aur khana kha rahe the.")
    unchanged("Hum the to sahi, just a minute mein aa jayenge.")
    unchanged("वह बहुत पुरानी नाव थी और वह the के साथ थी।")
    unchanged("Ella fue a la casa de an amigo y no es very grande.")
    unchanged("Er ist an der Reihe und das ist just so.")
  }

  @Test
  fun userMessagesAndTheNewestTurnsAreNeverTouched() {
    val question = "Tell me about the very old harbour and the lamp that was in it."
    val reply = "The lamp was very old and it was in the harbour."
    val entries =
      listOf(Entry(true, question), Entry(false, reply), Entry(true, "Go on."), Entry(false, tail)) +
        listOf(Entry(true, "Was the lamp really on?"), Entry(false, "The lamp was really on!"))

    val result = Compaction.compact(entries, Compaction.cost(entries) - 40, thin = true)

    assertTrue(result.history.first().text, "User said: $question" in result.history.first().text)
    assertEquals(entries.takeLast(2), result.history.takeLast(2))
  }

  @Test
  fun headingsCodeQuotesLinksAndFormulasStayAsTheyAre() {
    assertTrue("## The plan for the day" in older("It is set.\n\n## The plan for the day\n\nIt is done."))
    unchanged("Run `the very command` with that and it will work for the user.")
    unchanged("She said \"the sea was very calm\" and they were with her.")
    unchanged("They read 'the very end of the book' with her that night.")
    unchanged("It is at https://example.com/the/very/page for the user of this.")
    unchanged("The area is a = the side * the side for this of that shape.")
    unchanged("| the | very | table | with | the | cells |")
  }

  @Test
  fun aQuotationThatRunsOverSentencesStaysWhole() {
    unchanged("He said, \"I saw the light. The boat was very near. It is with them.\"")
  }

  @Test
  fun theHeadingOfAListItemStays() {
    assertEquals(
      "- **The Plan:** It is for crew of that ship. - The tide: it is on turn with them.",
      older(
        "- **The Plan:** It is for the crew of that ship.\n" +
          "- The tide: it is on the turn with them."
      ),
    )
  }

  @Test
  fun anExclamationMarkAtTheEndOfAnEnglishSentenceBecomesAFullStop() {
    assertEquals(
      "They were saved by it. It is not the same as a != b at all!",
      older("They were saved by it! It is not the same as a != b at all!"),
    )
  }

  @Test
  fun spareRoomFromThinningTakesMoreSentences() {
    val story =
      (1..60).joinToString(" ") {
        "The keeper was very sure that the light of the tower $it was really on."
      }
    val entries = listOf(Entry(true, "Write it."), Entry(false, story)) + newest
    val count = { thinned: Compacted ->
      Regex("of (the )?tower \\d+ ").findAll(thinned.history.first().text).count()
    }

    val result = Compaction.compact(entries, 500, thin = true)

    val plain = count(Compaction.compact(entries, 500, thin = false))
    assertTrue("$plain then ${count(result)}", count(result) >= plain + 4)
    assertTrue(Compaction.cost(result.history) <= 500)
    // The lookup gives what was dropped in its own words.
    assertTrue(result.dropped.all { it.text.startsWith("The keeper was very sure") })
  }
}
