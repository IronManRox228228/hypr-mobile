package com.google.ai.edge.gallery.ui.common

import android.content.Context
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import com.google.ai.edge.gallery.data.Accelerator
import com.google.ai.edge.gallery.data.Model
import com.google.ai.edge.gallery.ui.hypr.Text
import java.io.File

/** What is said while a model loads on [accelerator]. */
fun loadingText(accelerator: Accelerator, firstGpuLoad: Boolean): String {
  val line = "Loading on ${accelerator.label}\u2026"
  return if (firstGpuLoad && accelerator == Accelerator.GPU) "$line The first load takes longer."
  else line
}

private val PROGRAM_CACHE = Regex("""_\d+_\d+_mldrift_program_cache\.bin""")

/**
 * True if an earlier GPU load of the model file [modelName] left its compiled programs in [dir].
 * LiteRT-LM names them after the model file, its time and its size.
 */
fun hasGpuFiles(dir: File?, modelName: String): Boolean =
  dir?.list().orEmpty().any {
    it.startsWith(modelName) && PROGRAM_CACHE.matches(it.substring(modelName.length))
  }

/** Where the model's GPU files are written: beside it, unless the engine is told otherwise. */
private fun gpuFilesDir(context: Context, path: String): File? =
  if (path.startsWith("/data/local/tmp")) context.getExternalFilesDir(null)
  else File(path).parentFile

/** One still line saying what [model] is loading on. Nothing when it is not loading. */
@Composable
fun ModelLoadingLine(
  model: Model,
  status: Model.InitializationStatus,
  modifier: Modifier = Modifier,
) {
  if (status !is Model.InitializationStatus.Initializing) return
  val accelerator = model.currentAccelerator ?: return
  val context = LocalContext.current
  // Looked up once, before this load writes the files.
  val firstGpuLoad =
    remember(model.name, accelerator) {
      if (accelerator != Accelerator.GPU || !model.isLiteRtLm) {
        false
      } else {
        val path = model.getPath(context)
        !hasGpuFiles(gpuFilesDir(context, path), File(path).name)
      }
    }
  Text(
    loadingText(accelerator, firstGpuLoad),
    style = MaterialTheme.typography.bodyMedium,
    color = MaterialTheme.colorScheme.onSurface,
    textAlign = TextAlign.Center,
    modifier =
      modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp).semantics {
        liveRegion = LiveRegionMode.Polite
      },
  )
}
