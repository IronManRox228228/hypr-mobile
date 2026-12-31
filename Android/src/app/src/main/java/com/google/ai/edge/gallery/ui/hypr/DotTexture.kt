package com.google.ai.edge.gallery.ui.hypr

import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * How the dot sheet is handed to the shader that draws it on Android 13 and newer: one opaque pixel
 * per dot holding how far the dot is from its place (red across, green down) and its size (blue),
 * and another pixel per dot holding its colour. For each pixel of the screen the shader looks only
 * at the dots whose places are near, so how near it must look depends on how far dots have moved.
 */
object DotTexture {
  /** The first Android version with runtime shaders. */
  const val SHADER_SDK = 33

  fun useShader(sdk: Int, forcePoints: Boolean): Boolean = sdk >= SHADER_SDK && !forcePoints

  /** The largest size a dot can be given, in dp. */
  const val MAX_SIZE_DP = 8f

  /**
   * The places a pixel's shader looks at, from [first] to [last] in each direction from the pixel's
   * cell, which is the one before it or the one [nearest] to it. No dot that has moved, with half its
   * size, less than [range] cells is missed.
   */
  enum class Level(val first: Int, val last: Int, val nearest: Boolean, val range: Float) {
    FOUR(0, 1, false, 1f),
    NINE(-1, 1, true, 1.5f),
    TWENTY_FIVE(-2, 2, true, 2.5f),
  }

  /**
   * The cheapest level for a frame in which no dot reaches further than [reach] pixels from its
   * place, across or down, counting half its size, on a grid of [spacing] pixels.
   */
  fun levelFor(reach: Float, spacing: Float): Level =
    when {
      // A pixel is left for the pixel's own width and the rounding of the moves.
      reach + 1f < spacing -> Level.FOUR
      reach + 1f < spacing * 1.5f -> Level.NINE
      else -> Level.TWENTY_FIVE
    }

  /** A move of [value] as a byte, for moves up to [range] either way. Zero is exact. */
  private fun byteFor(value: Float, range: Float): Int =
    ((value / range).coerceIn(-1f, 1f) * 127f).roundToInt() + 127

  /** A dot moved ([dx], [dy]) pixels, [size] pixels wide. */
  fun encode(dx: Float, dy: Float, size: Float, range: Float, maxSize: Float): Int =
    (0xFF shl 24) or
      (byteFor(dx, range) shl 16) or
      (byteFor(dy, range) shl 8) or
      (abs(size / maxSize).coerceAtMost(1f) * 255f).roundToInt()

  fun moveOf(byte: Int, range: Float): Float = (byte - 127) / 127f * range

  /** A dot of no size, for the margin around the grid. */
  const val NONE = -0x808100 // 0xFF7F7F00

  /** The shader, in AGSL, for one [level]. */
  fun shader(level: Level): String =
    """
    uniform shader dots;
    uniform shader colours;
    uniform float2 origin;
    uniform float spacing;
    uniform float range;
    uniform float maxSize;

    half4 main(float2 position) {
      float2 pixel = position + origin;
      float2 base = floor(pixel / spacing + ${if (level.nearest) "1.5" else "1.0"});
      half4 result = half4(0.0);
      for (int j = ${level.first}; j <= ${level.last}; j++) {
        for (int i = ${level.first}; i <= ${level.last}; i++) {
          float2 cell = base + float2(float(i), float(j));
          float3 dot = floor(float3(dots.eval(cell + 0.5).rgb) * 255.0 + 0.5);
          float2 centre = (cell - 1.0) * spacing + (dot.xy - 127.0) / 127.0 * range;
          float extent = dot.z / 255.0 * maxSize * 0.5;
          float2 cover =
            clamp(min(pixel + 0.5, centre + extent) - max(pixel - 0.5, centre - extent), 0.0, 1.0);
          float alpha = cover.x * cover.y;
          if (alpha > 0.0) {
            half3 colour = colours.eval(cell + 0.5).rgb;
            result = half4(colour * half(alpha), half(alpha)) + result * half(1.0 - alpha);
          }
        }
      }
      return result;
    }
    """
      .trimIndent()
}
