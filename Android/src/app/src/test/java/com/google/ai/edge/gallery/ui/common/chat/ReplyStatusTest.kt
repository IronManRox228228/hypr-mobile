package com.google.ai.edge.gallery.ui.common.chat

import kotlin.random.Random
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

class ReplyStatusTest {
  @Test
  fun eachPhasePicksFromItsOwnWords() {
    val random = Random(1)
    for (phase in ReplyPhase.entries) {
      val words = (1..100).map { nextReplyStatus(null, phase, random)!!.word }.toSet()
      assertEquals(phase.words.toSet(), words)
    }
  }

  @Test
  fun wordStaysWithinAPhase() {
    val reading = nextReplyStatus(null, ReplyPhase.READING)

    assertSame(reading, nextReplyStatus(reading, ReplyPhase.READING))
  }

  @Test
  fun phaseChangeGivesANewWord_andTheEndClearsIt() {
    val reading = nextReplyStatus(null, ReplyPhase.READING)
    val writing = nextReplyStatus(reading, ReplyPhase.WRITING)!!

    assertTrue(writing.word in ReplyPhase.WRITING.words)
    assertEquals("Writing", writing.phase.description)
    assertNull(nextReplyStatus(writing, null))
  }
}
