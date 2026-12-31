package com.google.ai.edge.gallery.data

import com.google.ai.edge.gallery.common.parseJson
import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.nio.file.StandardCopyOption

/** The model list in [text], or null if this version of the app cannot use it. */
// Gson leaves a field that is absent null, whatever its Kotlin type says.
@Suppress("SENSELESS_COMPARISON", "USELESS_ELVIS")
fun parseModelList(text: String): ModelAllowlist? {
  val list = parseJson<ModelAllowlist>(text) ?: return null
  val usable =
    list.models != null &&
      list.models.isNotEmpty() &&
      list.models.all {
        it != null &&
          it.name != null &&
          it.modelId != null &&
          it.modelFile != null &&
          it.commitHash != null &&
          it.description != null
      }
  return list.takeIf { usable }
}

/**
 * Where the list of models comes from, such that a start never waits for the network once a list has
 * been saved. A saved list is used as it is, and the list fetched meanwhile is kept for the next
 * start. Without one, the list is fetched, and failing that the one [bundled] with the app is used.
 *
 * [saved] only ever holds a list that [parse] accepted: a new one is written beside it and renamed.
 */
class ModelListSource(
  private val saved: File,
  private val fetch: () -> String?,
  private val bundled: () -> String?,
  private val inBackground: (() -> Unit) -> Unit,
  private val parse: (String) -> ModelAllowlist? = ::parseModelList,
) {
  /** Null only if there is no list to be had anywhere. */
  fun load(): ModelAllowlist? {
    val kept = readSaved()
    if (kept != null) {
      inBackground { fetchAndSave() }
      return kept
    }
    return fetchAndSave() ?: bundled()?.let(parse)
  }

  private fun readSaved(): ModelAllowlist? =
    try {
      if (saved.isFile) parse(saved.readText()) else null
    } catch (e: IOException) {
      null
    }

  private fun fetchAndSave(): ModelAllowlist? {
    val text = fetch() ?: return null
    val list = parse(text) ?: return null
    try {
      save(text)
    } catch (e: IOException) {
      // The list is still good for this start.
    }
    return list
  }

  private fun save(text: String) {
    val dir = saved.absoluteFile.parentFile ?: return
    dir.mkdirs()
    val part = File.createTempFile(saved.name, ".tmp", dir)
    try {
      part.writeText(text)
      Files.move(part.toPath(), saved.toPath(), StandardCopyOption.REPLACE_EXISTING)
    } finally {
      part.delete()
    }
  }
}
