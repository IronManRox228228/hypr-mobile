/*
 * Copyright 2025 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.google.ai.edge.gallery.ui.llmsingleturn

import android.util.Log
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.google.ai.edge.gallery.runtime.ReplyBuffer
import com.google.ai.edge.gallery.runtime.readMarkdownLive
import com.google.ai.edge.gallery.runtime.readShowMode
import com.google.ai.edge.gallery.common.processLlmResponse
import com.google.ai.edge.gallery.data.Model
import com.google.ai.edge.gallery.data.Task
import com.google.ai.edge.gallery.data.awaitInitialization
import com.google.ai.edge.gallery.runtime.runtimeHelper
import com.google.ai.edge.gallery.ui.common.MarkdownWhileWriting
import com.google.ai.edge.gallery.ui.llmchat.LlmChatModelHelper
import dagger.hilt.android.lifecycle.HiltViewModel
import javax.inject.Inject
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

private const val TAG = "AGLlmSingleTurnVM"

data class LlmSingleTurnUiState(
  /** Indicates whether the runtime is currently processing a message. */
  val inProgress: Boolean = false,

  /**
   * Indicates whether the model is preparing (before outputting any result and after initializing).
   */
  val preparing: Boolean = false,

  // model -> <template label -> response>
  val responsesByModel: Map<String, Map<String, String>>,

  // model -> <template label -> which processor read the prompt>
  val prefillLinesByModel: Map<String, Map<String, String>> = mapOf(),

  // model -> <template label -> how fast the response was written>
  val decodeLinesByModel: Map<String, Map<String, String>> = mapOf(),

  /** Selected prompt template type. */
  val selectedPromptTemplateType: PromptTemplateType = PromptTemplateType.entries[0],
)

@HiltViewModel
class LlmSingleTurnViewModel @Inject constructor() : ViewModel() {
  private val _uiState = MutableStateFlow(createUiState())
  val uiState = _uiState.asStateFlow()

  fun generateResponse(task: Task, model: Model, input: String) {
    viewModelScope.launch(Dispatchers.Default) {
      setInProgress(true)
      setPreparing(true)

      // Wait for instance to be initialized.
      if (model.instance == null) {
        try {
          model.awaitInitialization()
        } catch (e: Exception) {
          setPreparing(false)
          setInProgress(false)
          return@launch
        }
      }
      if (model.instance == null) {
        setPreparing(false)
        setInProgress(false)
        return@launch
      }

      model.runtimeHelper.resetConversation(
        model = model,
        supportImage = task.isVisionEnabled(model),
        supportAudio = task.isAudioEnabled(model),
      )
      delay(500)

      // Run inference.
      var firstRun = true
      var response = ""
      val showMode = readShowMode()
      MarkdownWhileWriting.live = readMarkdownLive()
      val markdownMode = if (MarkdownWhileWriting.live) "live" else "end"
      Log.i("HYPR", "Reply shown by ${showMode.name.lowercase()}, markdown $markdownMode")
      // Lets the reply be stopped from the first token on, shown or not.
      val buffer = ReplyBuffer(showMode, onFirstToken = { setPreparing(false) })
      fun show(done: Boolean) {
        var held = ""
        buffer.drain { held += it.text }
        if (firstRun) {
          setPreparing(false)
          firstRun = false
        }

        // Incrementally update the streamed partial results.
        response = processLlmResponse(response = "$response$held")

        // Update response.
        updateResponse(
          model = model,
          promptTemplateType = uiState.value.selectedPromptTemplateType,
          response = response,
          prefillLine = if (done) LlmChatModelHelper.lastPrefillLine(model).orEmpty() else "",
          decodeLine = if (done) LlmChatModelHelper.lastDecodeLine(model).orEmpty() else "",
        )

        if (done) {
          setInProgress(false)
        }
      }
      model.runtimeHelper.runInference(
        model = model,
        input = input,
        resultListener = { partialResult: String, done: Boolean, _: String? ->
          if (buffer.add(partialResult, null) || done) show(done)
        },
        cleanUpListener = {
          setPreparing(false)
          setInProgress(false)
        },
        onError = { _: String ->
          show(done = false)
          setPreparing(false)
          setInProgress(false)
        },
        coroutineScope = viewModelScope,
      )
    }
  }

  fun selectPromptTemplate(model: Model, promptTemplateType: PromptTemplateType) {
    Log.d(TAG, "selecting prompt template: ${promptTemplateType.name}")

    // Clear response.
    updateResponse(model = model, promptTemplateType = promptTemplateType, response = "")

    this._uiState.update {
      this.uiState.value.copy(selectedPromptTemplateType = promptTemplateType)
    }
  }

  fun setInProgress(inProgress: Boolean) {
    _uiState.update { _uiState.value.copy(inProgress = inProgress) }
  }

  fun setPreparing(preparing: Boolean) {
    _uiState.update { _uiState.value.copy(preparing = preparing) }
  }

  fun updateResponse(
    model: Model,
    promptTemplateType: PromptTemplateType,
    response: String,
    prefillLine: String = "",
    decodeLine: String = "",
  ) {
    _uiState.update { currentState ->
      val currentResponses = currentState.responsesByModel
      val modelResponses = currentResponses[model.name]?.toMutableMap() ?: mutableMapOf()
      modelResponses[promptTemplateType.name] = response
      val newResponses = currentResponses.toMutableMap()
      newResponses[model.name] = modelResponses
      val lines = currentState.prefillLinesByModel[model.name].orEmpty()
      val decodeLines = currentState.decodeLinesByModel[model.name].orEmpty()
      currentState.copy(
        responsesByModel = newResponses,
        prefillLinesByModel =
          currentState.prefillLinesByModel +
            (model.name to lines + (promptTemplateType.name to prefillLine)),
        decodeLinesByModel =
          currentState.decodeLinesByModel +
            (model.name to decodeLines + (promptTemplateType.name to decodeLine)),
      )
    }
  }

  fun stopResponse(model: Model) {
    Log.d(TAG, "Stopping response for model ${model.name}...")
    viewModelScope.launch(Dispatchers.Default) {
      setInProgress(false)
      model.runtimeHelper.stopResponse(model)
    }
  }

  private fun createUiState(): LlmSingleTurnUiState {
    val responsesByModel: MutableMap<String, Map<String, String>> = mutableMapOf()
    return LlmSingleTurnUiState(responsesByModel = responsesByModel)
  }
}
