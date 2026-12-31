package com.google.ai.edge.gallery.data

import org.junit.Assert.assertEquals
import org.junit.Test

class NpuPrefillAcceleratorTest {
  private fun model(modelId: String, accelerators: String) =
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
        .toModel(soc = "")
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
  fun otherModel_keepsItsAccelerators() {
    val model = model("litert-community/gemma-4-E4B-it-litert-lm", "gpu,cpu")

    assertEquals(listOf(Accelerator.GPU, Accelerator.CPU), model.backendSpec.accelerators)
    assertEquals("GPU", model.selectorDefault())
  }
}
