package com.google.ai.edge.gallery.runtime

import com.google.ai.edge.gallery.common.processLlmResponse
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ReplyBufferTest {
  private var now = 0L

  // A newline arrives as a backslash and an "n" in two tokens.
  private val tokens = listOf("One", " two", "\\", "n", "three", " four", ".")

  private fun buffer(mode: ShowMode, onFirstToken: () -> Unit = {}) =
    ReplyBuffer(mode, onFirstToken, clockMs = { now })

  /** The screen after each update, with a token every 100 ms. */
  private fun screens(mode: ShowMode): List<String> {
    val buffer = buffer(mode)
    var screen = ""
    val screens = mutableListOf<String>()
    fun show() {
      buffer.drain { screen = processLlmResponse("$screen${it.text}") }
      screens += screen
    }
    for (token in tokens) {
      now += 100
      if (buffer.add(token, null)) show()
    }
    show()
    return screens
  }

  @Test
  fun finalTextIsTheSameInEveryMode() {
    for (mode in ShowMode.entries) {
      assertEquals(mode.name, "One two\nthree four.", screens(mode).last())
    }
  }

  @Test
  fun eachModeUpdatesAsOftenAsItSays() {
    // Every token and the end.
    assertEquals(tokens.size + 1, screens(ShowMode.TOKEN).size)
    // The first token, one half a second later, and the end.
    assertEquals(3, screens(ShowMode.CHUNK).size)
    assertEquals(1, screens(ShowMode.END).size)
  }

  @Test
  fun chunk_isNotDueAgainWithinHalfASecond() {
    val buffer = buffer(ShowMode.CHUNK)

    assertTrue(buffer.add("a", null))
    now += 499
    assertFalse(buffer.add("b", null))
    now += 1
    assertTrue(buffer.add("c", null))
  }

  @Test
  fun stopInTheMiddle_handsOverAllThatWasWritten() {
    val buffer = buffer(ShowMode.END)
    buffer.add("half", null)
    buffer.add(" a reply", null)
    val pieces = mutableListOf<ReplyPiece>()

    buffer.drain { pieces += it }
    buffer.drain { pieces += it }

    assertEquals(listOf(ReplyPiece("half a reply", null)), pieces)
  }

  @Test
  fun thinkingAndTextKeepTheirOrder() {
    val buffer = buffer(ShowMode.END)
    buffer.add("", "hm")
    buffer.add("", "m")
    buffer.add("yes", null)
    val pieces = mutableListOf<ReplyPiece>()

    buffer.drain { pieces += it }

    assertEquals(listOf(ReplyPiece("", "hmm"), ReplyPiece("yes", null)), pieces)
  }

  @Test
  fun firstToken_isToldOnce_evenWhenNothingIsDue() {
    var told = 0
    val buffer = buffer(ShowMode.END) { told++ }

    buffer.add("", null)
    assertEquals(0, told)
    buffer.add("a", null)
    buffer.add("b", null)

    assertEquals(1, told)
  }

  @Test
  fun property_picksTheMode() {
    assertEquals(ShowMode.TOKEN, ShowMode.fromProperty("token"))
    assertEquals(ShowMode.END, ShowMode.fromProperty("end"))
    assertEquals(ShowMode.CHUNK, ShowMode.fromProperty("chunk"))
    assertEquals(ShowMode.CHUNK, ShowMode.fromProperty(""))
  }
}
