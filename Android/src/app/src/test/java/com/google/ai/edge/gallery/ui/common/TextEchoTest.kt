package com.google.ai.edge.gallery.ui.common

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class TextEchoTest {
  /** A box and its owner, as a text field and the screen around it are. */
  private class Field(initial: String = "") {
    var box = initial
    var owner = initial
    private val echo = TextEcho(initial)

    fun type(more: String) {
      box += more
      if (echo.typed(box)) owner = box
    }

    fun erase() {
      box = box.dropLast(1)
      if (echo.typed(box)) owner = box
    }

    /** The owner's [value] reaches the box, perhaps long after the owner held it. */
    fun receive(value: String = owner) {
      echo.arrived(value, box)?.let {
        box = it
        if (echo.typed(box)) owner = box
      }
    }
  }

  @Test
  fun lettersSurviveAnEchoThatComesLate() {
    val typed = (0 until 200).joinToString("") { ('a' + it % 26).toString() }
    for (late in 1..3) {
      val field = Field()
      val sent = mutableListOf<String>()
      for (letter in typed) {
        field.type(letter.toString())
        sent += field.box
        if (sent.size > late) field.receive(sent[sent.size - 1 - late])
      }
      for (value in sent.takeLast(late)) field.receive(value)
      assertEquals("late by $late", typed, field.box)
      assertEquals(typed, field.owner)
    }
  }

  @Test
  fun lettersSurviveWhenEchoesAreSkipped() {
    val field = Field()
    for (n in 1..50) {
      field.type("x")
      if (n % 4 == 0) field.receive("x".repeat(n - 2))
    }
    assertEquals("x".repeat(50), field.box)
  }

  @Test
  fun clearingAfterSendingEmptiesTheBoxEveryTime() {
    val field = Field()
    repeat(3) {
      field.type("hello")
      field.receive()
      field.owner = ""
      field.receive()
      assertEquals("", field.box)
    }
  }

  @Test
  fun theSameOutsideTextCanBeChosenAgain() {
    val field = Field()
    repeat(2) {
      field.owner = "from history"
      field.receive()
      assertEquals("from history", field.box)
      field.type(" and more")
      field.receive()
    }
  }

  @Test
  fun anOutsideChangeWhileTypingWins() {
    val field = Field()
    field.type("half a sen")
    field.owner = "/skill "
    field.receive()
    assertEquals("/skill ", field.box)
    assertEquals("/skill ", field.owner)
  }

  @Test
  fun erasingBeforeTheEchoStillReachesTheOwner() {
    val field = Field()
    field.type("a")
    field.receive()
    field.type("b")
    field.erase()
    assertEquals("a", field.owner)
    field.receive()
    assertEquals("a", field.box)
  }

  @Test
  fun anEchoIsNotWrittenBack() {
    val echo = TextEcho("")
    echo.typed("a")
    echo.typed("ab")
    assertNull(echo.arrived("a", "ab"))
    assertNull(echo.arrived("ab", "ab"))
  }
}
