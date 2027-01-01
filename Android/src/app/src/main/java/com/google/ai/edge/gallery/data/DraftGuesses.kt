package com.google.ai.edge.gallery.data

import android.util.Log
import com.google.ai.edge.litertlm.Engine
import java.util.concurrent.ConcurrentHashMap

/*
 * How many tokens a speculative decoding round guesses. The engine keeps one value for the whole
 * app, so it is sent again whenever a model is about to be used.
 */
object DraftGuesses {
  /** The engine chooses while it runs. */
  const val AUTO = "Auto"

  val OPTIONS = listOf(AUTO, "1", "3")

  /** What the user chose, by model name, for as long as the app runs. */
  private val choices = ConcurrentHashMap<String, String>()

  /** Hands a value to the engine. Replaced in tests, which have no native library. */
  var send: (Int) -> Unit = { Engine.setDraftGuesses(it) }

  fun choice(modelName: String): String = choices[modelName] ?: AUTO

  /** The settings dialog was confirmed with [values]. */
  fun save(modelName: String, values: Map<String, Any>) {
    val chosen = values[ConfigKeys.DRAFT_GUESSES.label] ?: return
    choices[modelName] = chosen.toString()
  }

  fun clear() = choices.clear()

  /** Whether the setting does anything with the dialog's [values]. The GPU has no such choice. */
  fun applies(values: Map<String, Any>): Boolean {
    val accelerator =
      Accelerator.fromLabel(values[ConfigKeys.ACCELERATOR.label]?.toString().orEmpty())
    return values[ConfigKeys.ENABLE_SPECULATIVE_DECODING.label] == true && onCpu(accelerator)
  }

  /** The engine's value for [model]: 0 is "Auto". */
  fun valueFor(model: Model): Int =
    if (onCpu(model.currentAccelerator)) {
      model.configValues[ConfigKeys.DRAFT_GUESSES.label]?.toString()?.toIntOrNull() ?: 0
    } else {
      0
    }

  fun sendFor(model: Model) {
    try {
      send(valueFor(model))
    } catch (e: LinkageError) {
      // A native library without the setting keeps choosing for itself.
      Log.w("HYPR", "The native library cannot set the guesses per round", e)
    }
  }

  private fun onCpu(accelerator: Accelerator?) =
    accelerator == Accelerator.CPU || accelerator == Accelerator.CPU_NPU
}
