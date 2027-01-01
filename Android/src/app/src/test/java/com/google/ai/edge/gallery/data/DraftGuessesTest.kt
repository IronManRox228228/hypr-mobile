package com.google.ai.edge.gallery.data

import com.google.ai.edge.gallery.ui.common.compareConfigValues
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

class DraftGuessesTest {
  private val guesses = ConfigKeys.DRAFT_GUESSES.label
  private val spec = ConfigKeys.ENABLE_SPECULATIVE_DECODING.label
  private val accelerator = ConfigKeys.ACCELERATOR.label

  @Before fun setUp() = forget()

  @After fun tearDown() = forget()

  private fun forget() {
    DraftGuesses.clear()
    SpeculativeDecodingChoices.clear()
  }

  private fun model(first: Accelerator = Accelerator.CPU, supported: Boolean = true) =
    Model(
        name = "test",
        downloadInfo = ModelDownloadInfo(downloadFileName = "test", url = "", sizeInBytes = 1),
        configs =
          createLlmChatConfigs(
            accelerators = listOf(first),
            supportSpeculativeDecoding = supported,
          ),
        backendSpec =
          BackendSpec(runtimeType = RuntimeType.LITERT_LM, accelerators = listOf(first)),
      )
      .apply { preProcess() }

  private fun Model.row() =
    configs.first { it.key == ConfigKeys.DRAFT_GUESSES } as SegmentedButtonConfig

  @Test
  fun theRowIsRightBelowTheSpeculativeDecodingSwitch() {
    val keys = model().configs.map { it.key }

    assertEquals(
      keys.indexOf(ConfigKeys.ENABLE_SPECULATIVE_DECODING) + 1,
      keys.indexOf(ConfigKeys.DRAFT_GUESSES),
    )
    assertEquals(listOf("Auto", "1", "3"), model().row().options)
    assertFalse(ConfigKeys.DRAFT_GUESSES in model(supported = false).configs.map { it.key })
  }

  @Test
  fun theDefaultIsAuto() {
    val model = model()

    assertEquals("Auto", model.configValues[guesses])
    assertEquals(0, DraftGuesses.valueFor(model))
  }

  @Test
  fun theRowIsEnabledOnlyWithSpeculativeDecodingOnACpu() {
    val row = model().row()
    for ((chosen, onCpu) in
      listOf(
        Accelerator.CPU to true,
        Accelerator.CPU_NPU to true,
        Accelerator.GPU to false,
        Accelerator.NPU to false,
      )) {
      for (enabled in listOf(true, false)) {
        val values = mapOf<String, Any>(accelerator to chosen.label, spec to enabled)
        assertEquals("$chosen $enabled", onCpu && enabled, row.enabledWhen(values))
      }
    }
  }

  @Test
  fun aChoiceIsKeptForTheModel_andRestoreDefaultReturnsItToAuto() {
    val model = model()
    DraftGuesses.save(model.name, model.configValues + (guesses to "3"))

    model.preProcess()
    assertEquals("3", model.configValues[guesses])
    assertEquals(3, DraftGuesses.valueFor(model))

    // Restore default puts each row's default into the dialog, and OK saves that.
    val restored = model.configs.associate { it.key.label to it.defaultValue }
    DraftGuesses.save(model.name, restored)
    model.preProcess()
    assertEquals("Auto", model.configValues[guesses])
  }

  @Test
  fun nothingIsKeptWithoutOk() {
    val model = model()
    val dialog = model.configValues.toMutableMap()
    dialog[guesses] = "1"

    // Cancel never reaches save.
    model.preProcess()
    assertEquals("Auto", model.configValues[guesses])
    assertEquals("Auto", DraftGuesses.choice(model.name))
  }

  @Test
  fun changingOnlyTheGuessesDoesNotReload() {
    val model = model()
    val old = model.configValues
    val change = compareConfigValues(model.configs, old, old + (guesses to "1"))

    assertFalse(change.same)
    assertFalse(change.needReinitialization)
    assertTrue(compareConfigValues(model.configs, old, old).same)
    assertTrue(
      compareConfigValues(model.configs, old, old + (guesses to "1") + (spec to false))
        .needReinitialization
    )
  }

  @Test
  fun aGpuIsGivenAuto() {
    val model = model(Accelerator.GPU)
    model.configValues = model.configValues + (guesses to "3")

    assertEquals(0, DraftGuesses.valueFor(model))
  }
}
