package com.google.ai.edge.gallery.ui.hypr

import android.graphics.Bitmap
import android.graphics.BitmapShader
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RuntimeShader
import android.graphics.Shader
import androidx.annotation.RequiresApi

/** Draws the dot sheet as one rectangle. Throws if a shader does not compile. See [DotTexture]. */
@RequiresApi(DotTexture.SHADER_SDK)
class DotShader {
  private val shaders = DotTexture.Level.entries.map { RuntimeShader(DotTexture.shader(it)) }
  private val paint = Paint()
  private var dots: Bitmap? = null
  private var colours: Bitmap? = null
  private var colourShader: BitmapShader? = null

  private fun bitmap(columns: Int, rows: Int) =
    Bitmap.createBitmap(columns, rows, Bitmap.Config.ARGB_8888)

  private fun sampled(bitmap: Bitmap) =
    BitmapShader(bitmap, Shader.TileMode.CLAMP, Shader.TileMode.CLAMP).apply {
      filterMode = BitmapShader.FILTER_MODE_NEAREST
    }

  /** Takes the dots' colours, one per place. Only needed when they change. */
  fun setColours(pixels: IntArray, columns: Int, rows: Int) {
    var bitmap = colours
    if (bitmap == null || bitmap.width != columns || bitmap.height != rows) {
      bitmap = bitmap(columns, rows)
      colours = bitmap
    }
    bitmap.setPixels(pixels, 0, columns, 0, 0, columns, rows)
    colourShader = sampled(bitmap)
  }

  /** Draws the frame in [pixels] on a canvas whose top left corner is at ([originX], [originY]). */
  fun draw(
    canvas: Canvas,
    pixels: IntArray,
    columns: Int,
    rows: Int,
    level: DotTexture.Level,
    spacing: Float,
    maxSize: Float,
    originX: Float,
    originY: Float,
    width: Float,
    height: Float,
  ) {
    var bitmap = dots
    if (bitmap == null || bitmap.width != columns || bitmap.height != rows) {
      bitmap = bitmap(columns, rows)
      dots = bitmap
    }
    bitmap.setPixels(pixels, 0, columns, 0, 0, columns, rows)
    val shader = shaders[level.ordinal]
    // A BitmapShader keeps the pixels it was made with.
    shader.setInputBuffer("dots", sampled(bitmap))
    shader.setInputBuffer("colours", colourShader ?: return)
    shader.setFloatUniform("origin", originX, originY)
    shader.setFloatUniform("spacing", spacing)
    shader.setFloatUniform("range", level.range * spacing)
    shader.setFloatUniform("maxSize", maxSize)
    paint.shader = shader
    canvas.drawRect(0f, 0f, width, height, paint)
  }
}
