package com.google.ai.edge.gallery.ui.theme

import androidx.compose.ui.geometry.Size
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.dp
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class HyprShapesTest {
  private val density = Density(2.625f)

  @Test
  fun aCutNeverExceedsAThirdOfTheShorterSide() {
    for (cut in listOf(4, 8, 11, 12, 16, 22, 100)) {
      for (side in listOf(0f, 1f, 10f, 24f, 63f, 200f, 4000f)) {
        for (size in listOf(Size(side, 4000f), Size(4000f, side))) {
          val px = HyprCorner(cut.dp).toPx(size, density)
          assertTrue("$cut dp on $size gave $px", px >= 0f && px <= size.minDimension / 3f)
        }
      }
    }
  }

  @Test
  fun aLargeElementGetsTheFullCut() {
    assertEquals(22 * 2.625f, HyprCorner(22.dp).toPx(Size(900f, 900f), density), 0.001f)
  }

  @Test
  fun oldRadiiMapToTheDesignCuts() {
    assertEquals(4.dp, cutForRadius(4.dp))
    assertEquals(11.dp, cutForRadius(12.dp))
    assertEquals(16.dp, cutForRadius(24.dp))
    assertEquals(22.dp, cutForRadius(28.dp))
    assertEquals(11.dp, cutForRadius(100.dp))
  }
}
