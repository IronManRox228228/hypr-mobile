package com.google.ai.edge.gallery.data

import java.util.concurrent.ConcurrentHashMap

/*
 * Speculative decoding is on by default where it was measured to help, and a choice made by hand
 * wins over that for as long as the app runs. Settings are not saved, so neither is the choice.
 */

/** Whether speculative decoding is on when the user has not chosen. The GPU is not measured. */
fun speculativeDecodingDefault(accelerator: Accelerator?): Boolean =
  accelerator == Accelerator.CPU || accelerator == Accelerator.CPU_NPU

/** What the user set by hand, by model name. */
object SpeculativeDecodingChoices {
  private val choices = ConcurrentHashMap<String, Boolean>()

  fun of(modelName: String): Boolean? = choices[modelName]

  fun set(modelName: String, enabled: Boolean) {
    choices[modelName] = enabled
  }

  fun forget(modelName: String) {
    choices.remove(modelName)
  }

  fun clear() = choices.clear()
}

/**
 * The speculative decoding switch of one open settings dialog. Values are by [ConfigKey.label], and
 * a model without the switch has no value for it, which is then left so.
 */
class SpeculativeDecodingSwitch(private val modelName: String) {
  private var byHand = false
  private var restored = false

  /** The user changed the setting [key]. */
  fun onChanged(key: ConfigKey, values: MutableMap<String, Any>) {
    if (key == ConfigKeys.ENABLE_SPECULATIVE_DECODING) {
      byHand = true
    } else if (key == ConfigKeys.ACCELERATOR && !byHand) {
      if (restored || SpeculativeDecodingChoices.of(modelName) == null) follow(values)
    }
  }

  /** Every setting was just put back to its default. */
  fun onRestoreDefault(values: MutableMap<String, Any>) {
    byHand = false
    restored = true
    follow(values)
  }

  /** The dialog was confirmed with [values]. */
  fun save(values: Map<String, Any>) {
    val enabled = values[ConfigKeys.ENABLE_SPECULATIVE_DECODING.label] as? Boolean
    if (byHand && enabled != null) SpeculativeDecodingChoices.set(modelName, enabled)
    else if (restored) SpeculativeDecodingChoices.forget(modelName)
  }

  private fun follow(values: MutableMap<String, Any>) {
    val key = ConfigKeys.ENABLE_SPECULATIVE_DECODING.label
    if (key !in values) return
    val accelerator = values[ConfigKeys.ACCELERATOR.label]?.toString().orEmpty()
    values[key] = speculativeDecodingDefault(Accelerator.fromLabel(accelerator))
  }
}
