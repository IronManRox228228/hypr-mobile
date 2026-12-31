package com.google.ai.edge.gallery.ui.common

import android.os.Build
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.platform.LocalContext
import com.google.ai.edge.gallery.data.Model
import com.google.ai.edge.gallery.data.Task
import com.google.ai.edge.gallery.runtime.npufiles.NpuDownload
import com.google.ai.edge.gallery.runtime.npufiles.NpuFiles
import com.google.ai.edge.gallery.runtime.npufiles.shouldReloadForNpu
import com.google.ai.edge.gallery.ui.llmchat.LlmChatModelHelper
import com.google.ai.edge.gallery.ui.modelmanager.ModelManagerViewModel

/** Loads [model] again once the NPU files it was loaded without have arrived, between replies. */
@Composable
fun ReloadWhenNpuFilesArrive(
  task: Task,
  model: Model,
  replying: Boolean,
  modelManagerViewModel: ModelManagerViewModel,
) {
  val context = LocalContext.current
  val changes by NpuFiles.changes.collectAsState()
  val status by model.initStatusFlow.collectAsState()
  LaunchedEffect(changes, replying, status, model.name) {
    if (
      shouldReloadForNpu(
        loadedWithoutFiles = LlmChatModelHelper.lacksNpuFiles(model),
        filesReady =
          NpuDownload.supports(Build.SOC_MODEL) &&
            NpuFiles.store(context)?.missing()?.isEmpty() == true,
        replying = replying,
      )
    ) {
      modelManagerViewModel.initializeModel(context, task = task, model = model, force = true)
    }
  }
}
