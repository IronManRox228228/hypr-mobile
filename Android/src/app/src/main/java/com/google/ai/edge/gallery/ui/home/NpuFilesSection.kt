package com.google.ai.edge.gallery.ui.home

import android.os.Build
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.work.WorkInfo
import com.google.ai.edge.gallery.runtime.npufiles.NpuDownload
import com.google.ai.edge.gallery.runtime.npufiles.NpuDownloadWorker
import com.google.ai.edge.gallery.runtime.npufiles.NpuFiles
import com.google.ai.edge.gallery.runtime.npufiles.NpuImport
import com.google.ai.edge.gallery.runtime.npufiles.NpuTransfer
import com.google.ai.edge.gallery.runtime.npufiles.megabytes
import com.google.ai.edge.gallery.runtime.npufiles.npuStatus
import com.google.ai.edge.gallery.ui.hypr.OutlinedButton
import com.google.ai.edge.gallery.ui.hypr.Text

private fun transferOf(work: WorkInfo?): NpuTransfer {
  if (work == null) return NpuTransfer.None
  val percent = work.progress.getInt(NpuDownloadWorker.KEY_PERCENT, 0).coerceAtLeast(0)
  return when (work.state) {
    WorkInfo.State.RUNNING ->
      NpuTransfer.Downloading(
        percent,
        work.progress.getBoolean(NpuDownloadWorker.KEY_CHECKING, false),
      )
    WorkInfo.State.ENQUEUED,
    WorkInfo.State.BLOCKED -> NpuTransfer.Waiting(percent)
    WorkInfo.State.FAILED ->
      NpuTransfer.Failed(
        work.outputData.getString(NpuDownloadWorker.KEY_ERROR) ?: "The download failed"
      )
    WorkInfo.State.SUCCEEDED,
    WorkInfo.State.CANCELLED -> NpuTransfer.None
  }
}

/** The settings section from which the NPU files are downloaded or imported. */
@Composable
fun NpuFilesSection() {
  val context = LocalContext.current
  Column(
    modifier = Modifier.fillMaxWidth(),
    verticalArrangement = Arrangement.spacedBy(4.dp),
  ) {
    Text(
      "NPU files",
      style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.Medium),
    )
    if (!NpuDownload.supports(Build.SOC_MODEL)) {
      Text("There is no NPU file for this chip.", style = MaterialTheme.typography.bodySmall)
      return@Column
    }
    val work by
      remember(context) { NpuFiles.work(context) }.collectAsState(initial = null)
    val import by NpuFiles.import.collectAsState()
    val changes by NpuFiles.changes.collectAsState()
    val store = remember(context) { NpuFiles.store(context) }
    if (store == null) {
      Text("App storage is not available.", style = MaterialTheme.typography.bodySmall)
      return@Column
    }
    val transfer = transferOf(work)
    val missing = remember(changes, work?.state, import) { store.missing() }
    val picker =
      rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) {
        NpuFiles.importFiles(context, it)
      }

    Text(
      npuStatus(missing, store.files, transfer, import),
      style = MaterialTheme.typography.bodySmall,
    )
    if (missing.isNotEmpty()) {
      if (transfer is NpuTransfer.Downloading || transfer is NpuTransfer.Waiting) {
        OutlinedButton(onClick = { NpuFiles.cancel(context) }) { Text("Cancel") }
      } else {
        OutlinedButton(onClick = { NpuFiles.download(context) }) {
          Text("Download (${megabytes(missing.sumOf { it.bytes })} MB)")
        }
      }
      OutlinedButton(
        onClick = { picker.launch(arrayOf("*/*")) },
        enabled = import != NpuImport.Checking,
      ) {
        Text("Import from phone")
      }
    }
  }
}
