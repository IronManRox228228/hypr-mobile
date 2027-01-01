package com.google.ai.edge.gallery.data

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Before
import org.junit.Test

class SpeculativeDecodingTest {
  private val spec = ConfigKeys.ENABLE_SPECULATIVE_DECODING.label
  private val accelerator = ConfigKeys.ACCELERATOR.label

  @Before
  fun forgetChoices() = SpeculativeDecodingChoices.clear()

  private fun model(vararg accelerators: Accelerator, supported: Boolean = true) =
    Model(
        name = "test",
        downloadInfo = ModelDownloadInfo(downloadFileName = "test", url = "", sizeInBytes = 1),
        configs =
          createLlmChatConfigs(
            accelerators = accelerators.toList(),
            supportSpeculativeDecoding = supported,
          ),
        backendSpec =
          BackendSpec(runtimeType = RuntimeType.LITERT_LM, accelerators = accelerators.toList()),
      )
      .apply { preProcess() }

  private fun Model.switch() = SpeculativeDecodingSwitch(name)

  private fun choose(
    switch: SpeculativeDecodingSwitch,
    values: MutableMap<String, Any>,
    chosen: Accelerator,
  ) {
    values[accelerator] = chosen.label
    switch.onChanged(ConfigKeys.ACCELERATOR, values)
  }

  @Test
  fun eachAcceleratorHasItsDefault() {
    for ((first, on) in
      listOf(
        Accelerator.CPU to true,
        Accelerator.CPU_NPU to true,
        Accelerator.GPU to false,
        Accelerator.NPU to false,
      )) {
      assertEquals(first.label, on, model(first).configValues[spec])
    }
  }

  @Test
  fun theSwitchFollowsTheAcceleratorUntilItIsTouched() {
    val model = model(Accelerator.GPU, Accelerator.CPU, Accelerator.CPU_NPU)
    val values = model.configValues.toMutableMap()
    val switch = model.switch()

    for ((chosen, on) in
      listOf(Accelerator.CPU to true, Accelerator.GPU to false, Accelerator.CPU_NPU to true)) {
      choose(switch, values, chosen)
      assertEquals(chosen.label, on, values[spec])
    }
  }

  @Test
  fun aModelWithoutSupportGetsNoValue() {
    val model = model(Accelerator.CPU, Accelerator.GPU, supported = false)
    val values = model.configValues.toMutableMap()
    val switch = model.switch()

    choose(switch, values, Accelerator.CPU)
    switch.onRestoreDefault(values)
    switch.save(values)

    assertNull(values[spec])
    assertNull(SpeculativeDecodingChoices.of(model.name))
  }

  @Test
  fun aValueSetByHandIsKeptAfterAnAcceleratorSwitch() {
    val model = model(Accelerator.CPU, Accelerator.GPU)
    val values = model.configValues.toMutableMap()
    val first = model.switch()
    values[spec] = false
    first.onChanged(ConfigKeys.ENABLE_SPECULATIVE_DECODING, values)
    choose(first, values, Accelerator.GPU)
    choose(first, values, Accelerator.CPU)
    assertEquals(false, values[spec])
    first.save(values)

    // In a later dialog, and after the model list is built again.
    val later = model.switch()
    choose(later, values, Accelerator.GPU)
    choose(later, values, Accelerator.CPU)
    assertEquals(false, values[spec])
    model.preProcess()
    assertEquals(false, model.configValues[spec])
  }

  @Test
  fun aDialogThatIsCancelledChoosesNothing() {
    val model = model(Accelerator.CPU)
    val values = model.configValues.toMutableMap()
    values[spec] = false
    model.switch().onChanged(ConfigKeys.ENABLE_SPECULATIVE_DECODING, values)

    assertNull(SpeculativeDecodingChoices.of(model.name))
  }

  @Test
  fun restoreDefaultGivesTheDefaultOfTheRestoredAccelerator() {
    for ((first, on) in listOf(Accelerator.CPU to true, Accelerator.GPU to false)) {
      SpeculativeDecodingChoices.set("test", !on)
      val model = model(first)
      val values = model.configValues.toMutableMap()
      val switch = model.switch()
      // What the dialog does before it tells the switch.
      for (config in model.configs) values[config.key.label] = config.defaultValue

      switch.onRestoreDefault(values)

      assertEquals(first.label, on, values[spec])
      switch.save(values)
      assertNull(SpeculativeDecodingChoices.of(model.name))
    }
  }

  @Test
  fun afterRestoreDefaultTheSwitchFollowsAgain() {
    SpeculativeDecodingChoices.set("test", false)
    val model = model(Accelerator.CPU, Accelerator.GPU)
    val values = model.configValues.toMutableMap()
    val switch = model.switch()

    switch.onRestoreDefault(values)
    choose(switch, values, Accelerator.GPU)
    assertEquals(false, values[spec])
    choose(switch, values, Accelerator.CPU)
    assertEquals(true, values[spec])
  }
}
