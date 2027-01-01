package com.google.ai.edge.gallery.agent.sessions

import java.util.Locale
import kotlin.math.ln

/** Finds the dropped pieces that a new message is about, by BM25. */
object Lookup {
  const val MAX_UNITS = 3
  const val MAX_TOKENS = 200
  private const val MIN_SCORE = 1.0
  private const val K1 = 1.2
  private const val B = 0.75
  private const val HEADER = "Earlier in this chat:"

  private val WORD = Regex("[\\p{L}\\p{M}\\p{N}]+")
  private val STOP_WORDS =
    ("a an and are as at be been but by can could did do does for from had has have he her his how " +
        "i if in is it its me my no not of on or our she so than that the their them then there " +
        "these they this to was we were what when where which who why will with would you your " +
        "am about tell please again some any all just also more very " +
        "है हैं था थे थी और का की के को में से पर यह वह क्या कि भी नहीं हो मैं")
      .split(' ')
      .toSet()

  internal fun words(text: String): List<String> =
    WORD.findAll(text.lowercase(Locale.ROOT)).map { it.value }.filter { it !in STOP_WORDS }.toList()

  /** The best matches for [query] among [dropped], leaving out the numbers in [used]. */
  fun find(query: String, dropped: List<DroppedUnit>, used: Set<Int>): List<DroppedUnit> {
    val asked = words(query).toSet()
    if (asked.isEmpty() || dropped.isEmpty()) return emptyList()
    val documents = dropped.map { words(it.text) }
    val averageLength = documents.sumOf { it.size }.toDouble() / documents.size
    val frequency = asked.associateWith { word -> documents.count { word in it } }

    val scored =
      dropped.indices
        .filter { dropped[it].id !in used }
        .map { i ->
          val document = documents[i]
          var score = 0.0
          for (word in asked) {
            val times = document.count { it == word }
            if (times == 0) continue
            val inAll = frequency.getValue(word)
            val idf = ln(1 + (dropped.size - inAll + 0.5) / (inAll + 0.5))
            val length = K1 * (1 - B + B * document.size / averageLength.coerceAtLeast(1.0))
            score += idf * times * (K1 + 1) / (times + length)
          }
          dropped[i] to score
        }
        .filter { it.second >= MIN_SCORE }
        .sortedWith(compareByDescending<Pair<DroppedUnit, Double>> { it.second }.thenBy { it.first.id })

    val found = mutableListOf<DroppedUnit>()
    var tokens = TokenEstimate.of("$HEADER\n")
    for ((unit, _) in scored) {
      if (found.size == MAX_UNITS) break
      val cost = TokenEstimate.of(line(unit) + "\n")
      if (tokens + cost > MAX_TOKENS) continue
      tokens += cost
      found += unit
    }
    return found.sortedBy { it.id }
  }

  private fun line(unit: DroppedUnit) =
    (if (unit.user) "- User said: " else "- You said: ") + unit.text

  /** [query] with [found] ahead of it, or [query] itself when nothing was found. */
  fun before(query: String, found: List<DroppedUnit>): String =
    if (found.isEmpty()) query
    else found.joinToString("\n", prefix = "$HEADER\n") { line(it) } + "\n\n" + query
}
