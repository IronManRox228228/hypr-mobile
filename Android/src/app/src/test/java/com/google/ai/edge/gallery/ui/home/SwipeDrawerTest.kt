package com.google.ai.edge.gallery.ui.home

import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.input.nestedscroll.NestedScrollSource
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SwipeDrawerTest {
  private var shown = 0f

  private fun connection(forward: Float = 1f) =
    DrawerScrollConnection(
      shown = { shown },
      width = { 300f },
      drag = { delta ->
        val before = shown
        shown = (shown + delta).coerceIn(0f, 300f)
        shown - before
      },
      settle = {},
      forward = forward,
      flick = 400f,
    )

  private fun DrawerScrollConnection.leftOver(x: Float, y: Float = 0f) =
    onPostScroll(Offset.Zero, Offset(x, y), NestedScrollSource.UserInput)

  private fun DrawerScrollConnection.before(x: Float) =
    onPreScroll(Offset(x, 0f), NestedScrollSource.UserInput)

  @Test
  fun aSwipeTheContentCannotUseOpensTheDrawer() {
    val connection = connection()
    assertEquals(Offset(40f, 0f), connection.leftOver(40f))
    assertEquals(40f, shown, 0f)
  }

  @Test
  fun leavesScrollingAlone() {
    val connection = connection()
    // Before the content has had its turn, and away from the drawer, and up and down.
    assertEquals(Offset.Zero, connection.before(40f))
    assertEquals(Offset.Zero, connection.before(-40f))
    assertEquals(Offset.Zero, connection.leftOver(-40f))
    assertEquals(Offset.Zero, connection.leftOver(0f, 40f))
    assertEquals(0f, shown, 0f)
  }

  @Test
  fun aFlingAloneDoesNotOpenIt() {
    connection().onPostScroll(Offset.Zero, Offset(40f, 0f), NestedScrollSource.SideEffect)
    assertEquals(0f, shown, 0f)
  }

  @Test
  fun swipingBackClosesItBeforeTheContentMoves() {
    val connection = connection()
    shown = 100f
    assertEquals(Offset(-60f, 0f), connection.before(-60f))
    // The rest of a longer swipe goes on to the content.
    assertEquals(Offset(-40f, 0f), connection.before(-90f))
    assertEquals(0f, shown, 0f)
  }

  @Test
  fun mirrorsInRightToLeft() {
    val connection = connection(forward = -1f)
    assertEquals(Offset.Zero, connection.leftOver(40f))
    assertEquals(Offset(-40f, 0f), connection.leftOver(-40f))
    assertEquals(40f, shown, 0f)
    assertEquals(Offset(30f, 0f), connection.before(30f))
    assertEquals(10f, shown, 0f)
  }

  @Test
  fun settlesByFlickOrByHalf() {
    assertTrue(settlesOpen(20f, 300f, velocity = 900f, flick = 400f))
    assertFalse(settlesOpen(280f, 300f, velocity = -900f, flick = 400f))
    assertTrue(settlesOpen(160f, 300f, velocity = 0f, flick = 400f))
    assertFalse(settlesOpen(140f, 300f, velocity = 0f, flick = 400f))
  }
}
