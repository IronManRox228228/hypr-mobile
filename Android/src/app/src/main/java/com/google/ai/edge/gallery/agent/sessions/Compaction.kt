package com.google.ai.edge.gallery.agent.sessions

/*
 * Shortens a conversation without asking the model. Pure Kotlin, and the same output for the same
 * input.
 */

/** One stored message: who wrote it and its text. */
data class Entry(val user: Boolean, val text: String)

/** A piece of an older message that the model is no longer given. */
data class DroppedUnit(val id: Int, val user: Boolean, val text: String)

/**
 * @property history What the model is given: alternating turns, a user's first.
 * @property dropped What was left out, for [Lookup].
 * @property keptIds The pieces of older messages that stayed, by number.
 * @property cut Whether a newest turn was shortened.
 * @property filled How many more sentences of older replies went into the room left over.
 * @property wordsDropped How many words thinning took out of what is shown.
 * @property tokensSaved About how many tokens that saved.
 */
data class Compacted(
  val history: List<Entry>,
  val dropped: List<DroppedUnit>,
  val keptIds: List<Int>,
  val cut: Boolean,
  val filled: Int = 0,
  val wordsDropped: Int = 0,
  val tokensSaved: Int = 0,
) {
  val changed: Boolean
    get() = cut || dropped.isNotEmpty() || wordsDropped > 0
}

/** A piece of an older message that may stay. */
data class ScoredUnit(val id: Int, val user: Boolean, val text: String)

/** What a [UnitScorer] may know besides the piece itself. */
data class ScoreContext(val unitCount: Int)

/** How much a piece is worth keeping. The lowest are dropped first. A trained ranker may fit here. */
fun interface UnitScorer {
  fun score(unit: ScoredUnit, context: ScoreContext): Float
}

/**
 * Replies go first, then the user's sentences, and last what the user said about themselves or asked
 * for. Within each, the oldest goes first.
 */
object RuleScorer : UnitScorer {
  private val ABOUT_THE_USER =
    Regex(
      "\\b(i am|i'm|i have|i've|i was|i like|i love|i hate|i prefer|i need|i want|i live|i work|" +
        "my|mine|our|always|never|remember|don't|do not|from now on|call me)\\b",
      RegexOption.IGNORE_CASE,
    )
  private val ABOUT_THE_USER_HINDI = listOf("मैं", "मेरा", "मेरी", "मेरे", "हमेशा", "कभी", "याद")

  fun isAboutTheUser(text: String): Boolean =
    ABOUT_THE_USER.containsMatchIn(text.replace('’', '\'')) ||
      ABOUT_THE_USER_HINDI.any { it in text }

  override fun score(unit: ScoredUnit, context: ScoreContext): Float {
    val rank =
      when {
        !unit.user -> 0
        isAboutTheUser(unit.text) -> 2
        else -> 1
      }
    return rank * 10 + unit.id.toFloat() / (context.unitCount + 1)
  }
}

/**
 * A cautious count of tokens, for when the engine's tokenizer is out of reach. It is meant to be
 * above the real number rather than below it.
 */
object TokenEstimate {
  /** What the chat template adds around one message. */
  const val PER_MESSAGE = 8

  fun of(text: String): Int {
    var sum = 0.0
    var i = 0
    while (i < text.length) {
      val c = text.codePointAt(i)
      sum += weight(c)
      i += Character.charCount(c)
    }
    return kotlin.math.ceil(sum).toInt()
  }

  fun message(text: String): Int = of(text) + PER_MESSAGE

  internal fun weight(c: Int): Double =
    when {
      c == '\n'.code -> 0.5
      c == ' '.code -> 0.05
      c < 128 && Character.isLetter(c) -> 0.3
      c < 128 && Character.isDigit(c) -> 1.0
      c < 128 -> 0.7
      c >= 0x1F000 -> 2.0
      Character.isIdeographic(c) || c in 0x3040..0x30FF || c in 0xAC00..0xD7AF -> 1.2
      else -> 0.8
    }
}

object Compaction {
  internal const val HEADER =
    "Earlier in our conversation, shortened. It is background only: do not reply to it, continue " +
      "it or copy its labels."
  internal const val ACKNOWLEDGEMENT = "Understood."
  internal const val CUT = " [cut]"
  private const val LONG = 400
  private const val LONG_KEPT = 100
  private const val CHUNK_LINES = 5
  private const val HEADING_WORDS = 12

  fun cost(history: List<Entry>): Int = history.sumOf { TokenEstimate.message(it.text) }

  /**
   * [entries] shortened to at most [budget] estimated tokens. The newest turns stay word for word,
   * within about half of it and at least the last message and its reply. Of an older list that keeps
   * anything, the other items keep their headings as far as there is room. What is still free goes
   * to further sentences of older replies. With [thin], what is shown of an older reply loses the
   * words that [Thinning] can do without.
   */
  fun compact(
    entries: List<Entry>,
    budget: Int,
    scorer: UnitScorer = RuleScorer,
    thin: Boolean = false,
  ): Compacted {
    val turns = turns(entries)
    val all = turns.flatMap { listOf(it.first, it.second) }
    if (cost(all) <= budget) return Compacted(all, emptyList(), emptyList(), cut = false)
    if (turns.isEmpty()) return Compacted(emptyList(), emptyList(), emptyList(), cut = false)

    var start = turns.size
    var tailCost = 0
    while (start > 0) {
      val turnCost = cost(listOf(turns[start - 1].first, turns[start - 1].second))
      if (tailCost + turnCost > budget / 2) break
      tailCost += turnCost
      start--
    }

    var cut = false
    val tail = mutableListOf<Entry>()
    val dropped = mutableListOf<Pair<Boolean, String>>()
    if (start == turns.size) {
      // Not even the last turn fits in half, so it takes what it needs of the whole.
      start--
      val (question, reply) = turns.last()
      var keptQuestion = question
      var keptReply = reply
      if (cost(listOf(question, reply)) > budget) {
        cut = true
        val smallest = TokenEstimate.message(CUT)
        keptReply = reply.copy(text = shorten(reply.text, budget - cost(listOf(question))))
        if (cost(listOf(question, keptReply)) > budget) {
          keptReply = reply.copy(text = CUT.trim())
          keptQuestion = question.copy(text = shorten(question.text, budget - smallest))
        }
        if (cost(listOf(keptQuestion, keptReply)) > budget) {
          dropped += pieces(question.text).map { true to it }
          dropped += pieces(reply.text).map { false to it }
        } else {
          if (keptQuestion != question) dropped += pieces(question.text).map { true to it }
          if (keptReply != reply) dropped += pieces(reply.text).map { false to it }
        }
      }
      if (cost(listOf(keptQuestion, keptReply)) <= budget) {
        tail += keptQuestion
        tail += keptReply
      }
    } else {
      for (i in start until turns.size) {
        tail += turns[i].first
        tail += turns[i].second
      }
    }

    // The older turns, as pieces that may stay.
    val units = mutableListOf<ScoredUnit>()
    val sources = mutableListOf<Int>()
    val originals = mutableListOf<List<String>>()
    val items = mutableListOf<Item?>()
    val slots = mutableListOf<Slot>()
    var message = 0
    for (i in 0 until start) {
      for (entry in listOf(turns[i].first, turns[i].second)) {
        for (part in parts(entry)) {
          var unit: ScoredUnit? = null
          if (part.shown != null) {
            unit = ScoredUnit(units.size, entry.user, part.shown)
            units += unit
            sources += message
            items += part.item
            originals += if (part.full == listOf(part.shown)) emptyList() else part.full
          }
          slots +=
            Slot(
              message,
              entry.user,
              unit,
              part,
              // A note or a cut sentence stays as it is.
              if (thin && part.thinnable) Thinning.thin(part.sentence!!) else null,
            )
        }
        message++
      }
    }

    val room = budget - cost(tail)
    val fixed = TokenEstimate.message(HEADER + "\n") + TokenEstimate.message(ACKNOWLEDGEMENT)
    // What is shown of each unit, which the scorer does not see.
    val shown = slots.filter { it.unit != null }.map { it.text }
    val costs = units.map { TokenEstimate.of(line(it.user, shown[it.id]) + "\n") }
    var used = fixed + costs.sum()
    val context = ScoreContext(units.size)
    val kept = BooleanArray(units.size) { true }
    for (unit in units.sortedWith(compareBy({ scorer.score(it, context) }, { it.id }))) {
      if (used <= room) break
      kept[unit.id] = false
      used -= costs[unit.id]
    }

    // Headings take only what the chosen sentences left over, and further sentences what the
    // headings left. The user's own sentences come before any of that.
    val headed = headed(units, items, kept, room - used)
    for (unit in units) {
      if (headed[unit.id]) used += TokenEstimate.of(items[unit.id]!!.heading + "\n")
    }
    val filled =
      if (units.any { it.user && !kept[it.id] }) emptySet()
      else fill(slots, kept, headed, items, room - used)

    val lines = StringBuilder(HEADER)
    var last = -1
    val keptIds = mutableListOf<Int>()
    val droppedUnits = mutableListOf<Pair<Boolean, String>>()
    var wordsDropped = 0
    var tokensSaved = 0
    fun write(slot: Slot, text: String) {
      slot.thinned?.let {
        if (text == it.text) {
          wordsDropped += it.words
          tokensSaved += TokenEstimate.of(slot.sentence!!) - TokenEstimate.of(text)
        }
      }
      if (slot.source == last) lines.append(' ').append(text)
      else lines.append('\n').append(line(slot.user, text))
      last = slot.source
    }
    for (slot in slots) {
      val unit = slot.unit
      when {
        unit != null && kept[unit.id] -> {
          write(slot, slot.text)
          keptIds += unit.id
          // Shown in a shorter form, so the whole can still be looked up.
          droppedUnits += originals[unit.id].map { unit.user to it }
        }
        slot in filled -> {
          write(slot, slot.text)
          if (unit != null) droppedUnits += originals[unit.id].map { unit.user to it }
        }
        unit != null -> {
          droppedUnits += originals[unit.id].ifEmpty { listOf(unit.text) }.map { unit.user to it }
          if (headed[unit.id]) write(slot, items[unit.id]!!.heading!!)
        }
        else -> dropped += slot.part.full.map { slot.user to it }
      }
    }
    dropped += droppedUnits

    val history =
      if (last == -1) tail
      else listOf(Entry(true, lines.toString()), Entry(false, ACKNOWLEDGEMENT)) + tail
    return Compacted(
      history,
      dropped.mapIndexed { i, (user, text) -> DroppedUnit(i, user, text) },
      keptIds,
      cut,
      filled.size,
      wordsDropped,
      tokensSaved,
    )
  }

  /**
   * One piece of an older message, in the order written. [unit] is null for a sentence that the
   * selection never takes.
   */
  private class Slot(
    val source: Int,
    val user: Boolean,
    val unit: ScoredUnit?,
    val part: Part,
    val thinned: Thinning.Thinned?,
  ) {
    /** What is written if the piece is kept or filled in. */
    val text: String
      get() = thinned?.text ?: unit?.text ?: part.sentence!!

    /** The whole sentence, if this is one of a reply that may be filled in. */
    val sentence: String?
      get() = if (user) null else part.sentence
  }

  /**
   * The further sentences of older replies that fit in [room]: the newest reply first, and of each
   * reply from its start until one does not fit.
   */
  private fun fill(
    slots: List<Slot>,
    kept: BooleanArray,
    headed: BooleanArray,
    items: List<Item?>,
    room: Int,
  ): Set<Slot> {
    val filled = mutableSetOf<Slot>()
    var left = room
    val replies = slots.filter { !it.user }.groupBy { it.source }
    for (source in replies.keys.sortedDescending()) {
      val reply = replies.getValue(source)
      // Whether the reply already has a line to go on.
      var started = reply.any { it.unit != null && (kept[it.unit.id] || headed[it.unit.id]) }
      for (slot in reply) {
        val unit = slot.unit
        if (unit != null && kept[unit.id]) continue
        if (slot.sentence == null) continue
        val text = slot.text
        var cost = TokenEstimate.of((if (started) text else line(false, text)) + "\n")
        // The heading of the item is already paid for.
        if (unit != null && headed[unit.id]) {
          cost -= TokenEstimate.of(items[unit.id]!!.heading + "\n")
        }
        if (cost > left) break
        left -= cost
        started = true
        filled += slot
      }
    }
    return filled
  }

  /**
   * Which of the dropped [units] are still written as their heading: the openings of items in a list
   * that keeps something, as far as [room] goes, the newest list first.
   */
  private fun headed(
    units: List<ScoredUnit>,
    items: List<Item?>,
    kept: BooleanArray,
    room: Int,
  ): BooleanArray {
    val headed = BooleanArray(units.size)
    val alive = mutableSetOf<Item>()
    for (unit in units) {
      if (!kept[unit.id]) continue
      // An item with something kept under it is kept too.
      var item = items[unit.id]
      while (item != null && alive.add(item)) item = item.parent
    }
    val lists = alive.mapTo(mutableSetOf()) { it.list }
    // A list is as old as its first item.
    val order = mutableMapOf<ListKey, Int>()
    for (unit in units) items[unit.id]?.let { order.putIfAbsent(it.list, unit.id) }
    val missing =
      units
        .filter { unit ->
          val item = items[unit.id]
          // The first unit of an item is the one that holds its heading.
          item != null &&
            item.heading != null &&
            item.list in lists &&
            !kept[unit.id] &&
            (unit.id == 0 || items[unit.id - 1] !== item)
        }
        .sortedWith(
          compareByDescending<ScoredUnit> { order.getValue(items[it.id]!!.list) }
            .thenByDescending { it.id }
        )
    var left = room
    for (unit in missing) {
      val cost = TokenEstimate.of(items[unit.id]!!.heading + "\n")
      if (cost > left) break
      left -= cost
      headed[unit.id] = true
    }
    return headed
  }

  private val MARKER = Regex("^(?:[-*+]|\\d+[.)])\\s+")
  private val BOLD = Regex("^(\\*\\*|__)(?=\\S)(.+?)(?<=\\S)\\1:?")
  private val COLON = Regex(":(?=\\s|$)")
  private val WORD_BREAK = Regex("\\s+")

  /**
   * The marker and title of a list item: the bold text it starts with, or what comes up to its first
   * colon, if that is a short title. Null for an item without one.
   */
  internal fun heading(line: String): String? {
    val item = line.trim()
    val marker = MARKER.find(item)?.value ?: return null
    val body = item.substring(marker.length)
    val title =
      BOLD.find(body)?.value
        ?: COLON.find(body)
          ?.let { body.substring(0, it.range.last + 1) }
          ?.takeUnless { SENTENCE_END.containsMatchIn(it) }
        ?: return null
    val words = title.split(WORD_BREAK).count { word -> word.any(Char::isLetterOrDigit) }
    return if (words in 1..HEADING_WORDS) marker + title else null
  }

  private class ListKey

  private class Item(val list: ListKey, val heading: String?, val parent: Item?)

  /**
   * Follows which list each item of one message belongs to. Each depth is a list of its own. A list
   * goes on over blank lines, indented text and code, and ends at a heading or a new paragraph,
   * except that a numbered list whose numbers go on afterwards is still the same one.
   */
  private class Lists {
    private class Level(
      val indent: Int,
      val number: Int?,
      val key: ListKey,
      val item: Item,
    )

    private val open = mutableListOf<Level>()
    private var interrupted: Level? = null

    fun item(line: String): Item {
      val depth = line.takeWhile { it == ' ' || it == '\t' }.replace("\t", "    ").length
      val number = line.trim().takeWhile { it.isDigit() }.toIntOrNull()
      while (open.isNotEmpty() && open.last().indent > depth + 1) open.removeAt(open.lastIndex)
      val top = open.lastOrNull()
      val sibling = top != null && depth <= top.indent + 1
      val before = if (sibling) top else interrupted.takeIf { open.isEmpty() }
      val sameList =
        before != null &&
          if (sibling) (before.number == null) == (number == null)
          else number != null && before.number != null && number == before.number + 1
      val key = if (sameList) before!!.key else ListKey()
      if (sibling) open.removeAt(open.lastIndex)
      val item = Item(key, heading(line), open.lastOrNull()?.item)
      open += Level(depth, number, key, item)
      interrupted = null
      return item
    }

    /** A new paragraph that is not part of an item. */
    fun paragraph() {
      open.firstOrNull()?.let { if (it.number != null) interrupted = it }
      open.clear()
    }

    /** A heading, after which no list goes on. */
    fun end() {
      open.clear()
      interrupted = null
    }
  }

  private fun line(user: Boolean, text: String) = (if (user) "User said: " else "You said: ") + text

  /** Alternating pairs: blank messages are left out, and neighbours by one writer are joined. */
  private fun turns(entries: List<Entry>): List<Pair<Entry, Entry>> {
    val merged = mutableListOf<Entry>()
    for (entry in entries) {
      if (entry.text.isBlank()) continue
      val last = merged.lastOrNull()
      if (last != null && last.user == entry.user) {
        merged[merged.lastIndex] = last.copy(text = last.text + "\n\n" + entry.text)
      } else if (entry.user || merged.isNotEmpty()) {
        merged += entry
      }
    }
    // A last message with no reply is still to be sent, so it is not history yet.
    return merged.chunked(2).filter { it.size == 2 }.map { it[0] to it[1] }
  }

  /** The start of [text], marked as cut, in at most [budget] tokens as a message. */
  internal fun shorten(text: String, budget: Int): String {
    val room = budget - TokenEstimate.message(CUT) - 1
    var sum = 0.0
    var i = 0
    while (i < text.length) {
      val c = text.codePointAt(i)
      sum += TokenEstimate.weight(c)
      if (sum > room) break
      i += Character.charCount(c)
    }
    return if (i >= text.length) text else text.substring(0, i).trimEnd() + CUT
  }

  /**
   * @property shown The form that may stay, or null for what only a lookup can bring back.
   * @property full The text in pieces small enough to look up.
   * @property item The list item it belongs to, if any.
   * @property sentence The whole text, if it is a sentence; null for a heading or a note.
   * @property thinnable Whether it is a sentence of a reply that words may be dropped from.
   */
  private data class Part(
    val shown: String?,
    val full: List<String>,
    val item: Item? = null,
    val sentence: String? = null,
    val thinnable: Boolean = false,
  )

  private val FENCE = Regex("^\\s*```\\s*([\\w+#.-]*)\\s*$")
  private val HEADING = Regex("^\\s*#{1,6}\\s+.*")
  private val LIST_ITEM = Regex("^\\s*([-*+]|\\d+[.)])\\s+.*")
  private val SENTENCE_END = Regex("(?<=[.!?…])\\s+|(?<=[।॥。！？])\\s*")
  private val ENDS_A_SENTENCE = Regex(".*[.!?…।。！？:]\\s*$")

  internal fun sentences(text: String): List<String> =
    text.split(SENTENCE_END).map { it.trim() }.filter { it.isNotEmpty() }

  /** All of [text] in pieces for looking up. */
  private fun pieces(text: String): List<String> =
    parts(Entry(true, text)).flatMap { it.full }

  /**
   * The user's sentences are all kept candidates. Of a reply, the first sentence, the headings and
   * the first sentence of each list item are. Code and pasted blocks become one line.
   */
  private fun parts(entry: Entry): List<Part> {
    val parts = mutableListOf<Part>()
    val prose = mutableListOf<String>()
    var replyHasOpening = false
    val lists = Lists()

    fun sentence(
      text: String,
      item: Item? = null,
      whole: String? = text,
      prose: Boolean = false,
    ) {
      if (text.length > LONG) {
        parts +=
          Part(
            text.take(LONG_KEPT).trimEnd() + " [cut, ${text.length} characters]",
            text.chunked(LONG),
            item,
            whole,
          )
      } else {
        parts += Part(text, listOf(text), item, whole, prose && !entry.user && whole != null)
      }
    }

    fun flush() {
      if (prose.isEmpty()) return
      val block = prose.joinToString("\n")
      val pasted =
        block.length > LONG &&
          prose.size > CHUNK_LINES &&
          prose.count { ENDS_A_SENTENCE.matches(it) } * 2 < prose.size &&
          prose.none { LIST_ITEM.matches(it) }
      if (pasted) {
        parts +=
          Part(
            "[pasted text, ${prose.size} lines]",
            prose.chunked(CHUNK_LINES) { it.joinToString("\n") },
          )
      } else {
        // Lines of one paragraph belong together, but headings and list items stand alone.
        val paragraph = StringBuilder()
        // Four spaces in front of text that is no list item may be code.
        val indented =
          prose.any { (it.startsWith("    ") || it.startsWith("\t")) && !LIST_ITEM.matches(it) }
        fun endParagraph() {
          val all = sentences(paragraph.toString())
          val plain = outsideQuotes(all)
          for ((n, s) in all.withIndex()) {
            val thinnable = plain[n] && !indented
            if (entry.user || !replyHasOpening) sentence(s, prose = thinnable)
            else parts += Part(null, listOf(s), sentence = s, thinnable = thinnable)
            replyHasOpening = true
          }
          paragraph.clear()
        }
        for ((i, line) in prose.withIndex()) {
          // A block starts after a blank line or code, so an unindented one leaves the list.
          if (i == 0 && !LIST_ITEM.matches(line) && !line[0].isWhitespace()) lists.paragraph()
          when {
            HEADING.matches(line) -> {
              lists.end()
              endParagraph()
              sentence(line.trim(), whole = null)
            }
            LIST_ITEM.matches(line) -> {
              endParagraph()
              val entryItem = lists.item(line)
              val all = sentences(line.trim())
              // "1." ends like a sentence does, so the number goes back on its item.
              val item =
                if (all.size > 1 && all[0].length <= 3) listOf("${all[0]} ${all[1]}") + all.drop(2)
                else all
              if (entry.user) item.forEach { sentence(it, entryItem) }
              else {
                val plain = outsideQuotes(item)
                sentence(item.first(), entryItem, prose = plain.first())
                for ((n, s) in item.withIndex().drop(1)) {
                  parts += Part(null, listOf(s), sentence = s, thinnable = plain[n])
                }
              }
            }
            else -> paragraph.append(line.trim()).append(' ')
          }
        }
        endParagraph()
      }
      prose.clear()
    }

    val lines = entry.text.split('\n')
    var i = 0
    while (i < lines.size) {
      val fence = FENCE.matchEntire(lines[i])
      if (fence != null) {
        flush()
        var end = i + 1
        while (end < lines.size && !FENCE.matches(lines[end])) end++
        val code = lines.subList(i + 1, end)
        val language = fence.groupValues[1]
        val note =
          "[code, ${code.size} lines" + (if (language.isEmpty()) "]" else ", $language]")
        parts += Part(note, code.chunked(CHUNK_LINES) { it.joinToString("\n") })
        i = end + 1
        continue
      }
      if (lines[i].isBlank()) flush() else prose += lines[i]
      i++
    }
    flush()
    return parts
  }
}
