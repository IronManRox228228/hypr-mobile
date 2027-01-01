package com.google.ai.edge.gallery.agent.sessions

/*
 * Drops words that carry no meaning from a sentence of an older reply, so that more sentences fit.
 * When in doubt a word stays. English only: in Hinglish, "the" is a Hindi verb form.
 */
internal object Thinning {
  private val ARTICLES = setOf("a", "an", "the")
  private val INTENSIFIERS =
    setOf("really", "very", "just", "quite", "simply", "basically", "actually")

  private fun words(list: String) = list.split(' ').toSet()

  private val NEGATIONS = words("not no never nor without hardly cannot")
  private val DETERMINERS =
    words("a an the this that these those his her its my your our their whose")
  /** "the very man" is that man and no other. */
  private val POINTING = DETERMINERS - setOf("a", "an")
  /** "all the time" is not "all time", and "twice a day" needs its article. */
  private val BEFORE_ARTICLE = words("all once twice times")
  /** Neighbours after which an intensifier stands on its own. */
  private val JOINING = words("and or but of to from if in on at than because")
  /** "a few" is not "few", and "in the case" is not "in case". */
  private val AFTER_ARTICLE =
    words(
      "few little lot bit couple number great good while half dozen handful hundred thousand " +
        "million single one more less better worse way case question and or of to from but if in " +
        "on is was"
    )
  /** "plan a", "vitamin a". */
  private val LABELS =
    words(
      "vitamin plan option type grade class team point section part letter figure step group " +
        "exhibit column row item appendix block"
    )
  /** What makes "very" more than an intensifier: "the very first". */
  private val AFTER_VERY =
    words("first last same next much well many few least most best moment end thing")
  private val AFTER_QUITE = words("a an the few some another right so yet")
  private val BEFORE_SIMPLY =
    words("put live lives lived speak speaks spoke dress dressed state stated say said")

  /** Enough to call a sentence English; none of these is a word of Hinglish. */
  private val SURELY_ENGLISH =
    words(
      "of and with was were are that this for his her their they she from have has had will " +
        "would you it not but which when who there into its been at by can could while until " +
        "before after over under than then them him our your"
    )
  private val MAYBE_ENGLISH = words("the is to in a an he")
  /** Common words of Hinglish, Spanish, French and German. */
  private val FOREIGN =
    words(
      "hai hain tha thi nahi nahin kya ki ke ka ko se mein aur bhi toh woh yeh vo ye kar raha " +
        "rahe rahi hum aap tum mera meri mujhe pe par lekin kyunki matlab bahut gaya gaye gayi " +
        "ghar wala wali el la los las que y una es por con para les le une et est dans der das " +
        "und ist ein eine nicht ich mit"
    )

  /** A sentence with any of these may hold code, a formula, a path, a table or a link. */
  private val NOT_PROSE = listOf("`", "|", "=", "<", ">", "^", "{", "}", "\\", "://", "www.", "@")
  private val BOLD_TITLE = Regex("^(\\*\\*|__)(?=\\S).+?(?<=\\S)\\1:?")
  private val MARKER = Regex("^(?:[-*+]|\\d+[.)])\\s+")
  private val EXCLAMATION = Regex("(?<=\\p{L}{2})!+(?=[)\\]*_]*(?:\\s|$))")
  private val LETTERS = Regex("[a-z']+")

  /** [text] after thinning, and how many [words] it lost. */
  class Thinned(val text: String, val words: Int)

  fun isEnglish(sentence: String): Boolean {
    if (sentence.any { it.isLetter() && it.code >= 128 }) return false
    val found = LETTERS.findAll(sentence.lowercase().replace('’', '\'')).map { it.value }.toList()
    if (found.any { it in FOREIGN }) return false
    return found.any { it in SURELY_ENGLISH } &&
      found.count { it in SURELY_ENGLISH || it in MAYBE_ENGLISH } >= 2
  }

  /** [sentence] thinned, or as it is if it is not plain English prose. Titles are left alone. */
  fun thin(sentence: String): Thinned {
    if (NOT_PROSE.any { it in sentence } || !isEnglish(sentence)) return Thinned(sentence, 0)
    // A list marker with its title, or a bold title, is a heading.
    val title =
      Compaction.heading(sentence)
        ?: run {
          val marker = MARKER.find(sentence)?.value.orEmpty()
          marker + BOLD_TITLE.find(sentence.substring(marker.length))?.value.orEmpty()
        }
    val body = sentence.substring(title.length)
    val tokens = body.trimStart().split(' ').toMutableList()
    val space = body.takeWhile { it == ' ' }
    val first = tokens.indexOfFirst { it.isNotEmpty() }
    var dropped = 0
    var droppedFirst = false
    // From the end, so that what follows a word is already what it will be.
    for (i in tokens.indices.reversed()) {
      val word = tokens[i].lowercase()
      if (word !in ARTICLES && word !in INTENSIFIERS) continue
      // A capital in the middle of a sentence belongs to a name.
      if (tokens[i] != word && (i != first || tokens[i].drop(1) != word.drop(1))) continue
      val next = tokens.drop(i + 1).firstOrNull { it.isNotEmpty() } ?: continue
      // Only before a word, so that a letter in a list or a sum is not taken for an article.
      if (!next[0].isLetterOrDigit()) continue
      // A word that stays in front of a name or a number may be part of it.
      if (word in ARTICLES && next[0].isUpperCase()) continue
      val previous = tokens.take(i).lastOrNull { it.isNotEmpty() }
      if (!removable(word, bare(previous), bare(next))) continue
      // "iPhone" cannot take the capital of the word in front of it.
      if (i == first && next.drop(1).any { it.isUpperCase() }) continue
      tokens.removeAt(i)
      dropped++
      if (i == first) droppedFirst = true
    }
    if (droppedFirst && first < tokens.size) {
      tokens[first] = tokens[first].replaceFirstChar { it.uppercaseChar() }
    }
    val text = title + space + tokens.joinToString(" ")
    return Thinned(EXCLAMATION.replace(text, "."), dropped)
  }

  private fun bare(token: String?): String =
    token?.lowercase()?.replace('’', '\'')?.trim { !it.isLetterOrDigit() }.orEmpty()

  private fun negates(word: String) = word in NEGATIONS || word.endsWith("n't")

  private fun removable(word: String, previous: String, next: String): Boolean {
    if (negates(previous)) return false
    if (word in ARTICLES) {
      // In front of an intensifier that stays, as in "a just cause", the article stays too.
      return next !in AFTER_ARTICLE &&
        next !in INTENSIFIERS &&
        previous !in BEFORE_ARTICLE &&
        !(word == "a" && previous in LABELS)
    }
    if (negates(next) || next in JOINING) return false
    return when (word) {
      "very" -> next !in AFTER_VERY && previous !in POINTING
      // "just fish" may mean "only fish", so it goes only in front of what was or is being done.
      "just" -> previous !in DETERMINERS && (next.endsWith("ed") || next.endsWith("ing"))
      "quite" -> next !in AFTER_QUITE && previous !in DETERMINERS
      "simply" -> next !in ARTICLES && previous !in BEFORE_SIMPLY
      else -> previous !in DETERMINERS
    }
  }
}

/**
 * Which of the sentences of one paragraph or list item hold no quotation, in whole or in part. A
 * quotation may run over several of them.
 */
internal fun outsideQuotes(sentences: List<String>): List<Boolean> {
  var double = 0
  var curly = 0
  var single = 0
  return sentences.map { sentence ->
    val before = double % 2 != 0 || curly > 0 || single > 0
    val straight = sentence.count { it == '"' }
    val opened = sentence.count { it == '“' || it == '«' }
    val closed = sentence.count { it == '”' || it == '»' }
    val singleOpened = SINGLE_OPEN.findAll(sentence).count()
    val singleClosed = SINGLE_CLOSE.findAll(sentence).count()
    double += straight
    curly = (curly + opened - closed).coerceAtLeast(0)
    single = (single + singleOpened - singleClosed).coerceAtLeast(0)
    !before && straight + opened + closed + singleOpened == 0
  }
}

// A quote mark, not an apostrophe: one side of it is not a letter.
private val SINGLE_OPEN = Regex("(?<![\\p{L}\\p{N}])['‘](?=\\p{L})")
private val SINGLE_CLOSE = Regex("(?<=[\\p{L}\\p{N}.,!?])['’](?![\\p{L}\\p{N}])")
