package com.google.ai.edge.gallery.data

import org.junit.Assert.assertEquals
import org.junit.Test

class NpuPrefillAcceleratorTest {
  private fun model(modelId: String, accelerators: String, soc: String = "mt6878") =
    checkNotNull(
      AllowedModel(
          name = "test",
          modelId = modelId,
          modelFile = "test.litertlm",
          commitHash = "0",
          description = "",
          sizeInBytes = 1,
          defaultConfig =
            DefaultConfig(
              topK = null,
              topP = null,
              temperature = null,
              accelerators = accelerators,
              visionAccelerator = "gpu",
              maxContextLength = null,
              maxTokens = null,
            ),
          taskTypes = listOf(BuiltInTaskId.LLM_CHAT),
        )
        .toModel(soc = soc)
    )

  private fun Model.selectorDefault() =
    configs.first { it.key == ConfigKeys.ACCELERATOR }.defaultValue

  @Test
  fun gemma4E2b_offersCpuNpuFirstThenCpuThenGpu() {
    val model = model("litert-community/gemma-4-E2B-it-litert-lm", "gpu,cpu")

    assertEquals(
      listOf(Accelerator.CPU_NPU, Accelerator.CPU, Accelerator.GPU),
      model.backendSpec.accelerators,
    )
    assertEquals("CPU + NPU", model.selectorDefault())
    assertEquals(Accelerator.GPU, model.backendSpec.visionAccelerator)
  }

  @Test
  fun gemma4E2b_onAnotherChip_doesNotOfferCpuNpu() {
    for (soc in listOf("sm6125", "mt6989", "tensor g5", "")) {
      val model = model("litert-community/gemma-4-E2B-it-litert-lm", "gpu,cpu", soc)

      assertEquals(listOf(Accelerator.GPU, Accelerator.CPU), model.backendSpec.accelerators)
      assertEquals("GPU", model.selectorDefault())
    }
  }

  @Test
  fun aSavedCpuNpuSettingFallsBackWhereItIsNotOffered() {
    val saved = mapOf(ConfigKeys.ACCELERATOR.label to "CPU + NPU")
    val other = model("litert-community/gemma-4-E2B-it-litert-lm", "gpu,cpu", "sm6125")
    val supported = model("litert-community/gemma-4-E2B-it-litert-lm", "gpu,cpu")
    other.configValues = saved
    supported.configValues = saved

    assertEquals(Accelerator.GPU, other.currentAccelerator)
    assertEquals(Accelerator.CPU_NPU, supported.currentAccelerator)
  }

  @Test
  fun otherModel_keepsItsAccelerators() {
    val model = model("litert-community/gemma-4-E4B-it-litert-lm", "gpu,cpu")

    assertEquals(listOf(Accelerator.GPU, Accelerator.CPU), model.backendSpec.accelerators)
    assertEquals("GPU", model.selectorDefault())
  }
}
