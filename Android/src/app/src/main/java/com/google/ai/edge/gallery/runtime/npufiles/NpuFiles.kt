package com.google.ai.edge.gallery.runtime.npufiles

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import android.util.Log
import androidx.work.BackoffPolicy
import androidx.work.Constraints
import androidx.work.ExistingWorkPolicy
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkInfo
import androidx.work.WorkManager
import java.io.IOException
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

private const val TAG = "NpuFiles"
private const val WORK = "hypr-npu-files"

/** The app's handle on the NPU files: downloading and importing them, outside any screen. */
object NpuFiles {
  private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

  private val _import = MutableStateFlow<NpuImport>(NpuImport.Idle)
  val import: StateFlow<NpuImport> = _import

  private val _changes = MutableStateFlow(0)
  /** Counts up whenever a file has arrived. */
  val changes: StateFlow<Int> = _changes

  fun changed() = _changes.update { it + 1 }

  /** Null when app storage is not available. */
  fun store(context: Context): NpuFileStore? =
    context.getExternalFilesDir("npu")?.let { NpuFileStore(it) }

  fun download(context: Context) {
    _import.value = NpuImport.Idle
    val request =
      OneTimeWorkRequestBuilder<NpuDownloadWorker>()
        .setConstraints(Constraints.Builder().setRequiredNetworkType(NetworkType.CONNECTED).build())
        .setBackoffCriteria(BackoffPolicy.LINEAR, 10, TimeUnit.SECONDS)
        .build()
    WorkManager.getInstance(context).enqueueUniqueWork(WORK, ExistingWorkPolicy.KEEP, request)
  }

  fun cancel(context: Context) {
    WorkManager.getInstance(context).cancelUniqueWork(WORK)
  }

  /** The latest download, or null if there has been none. */
  fun work(context: Context): Flow<WorkInfo?> =
    WorkManager.getInstance(context).getWorkInfosForUniqueWorkFlow(WORK).map { it.firstOrNull() }

  fun importFiles(context: Context, uris: List<Uri>) {
    if (uris.isEmpty() || _import.value == NpuImport.Checking) return
    _import.value = NpuImport.Checking
    val app = context.applicationContext
    scope.launch {
      var failure: String? = null
      for (uri in uris) {
        try {
          val store = store(app) ?: throw NpuFileException("App storage is not available")
          val size = sizeOf(app, uri)
          val input =
            app.contentResolver.openInputStream(uri)
              ?: throw NpuFileException("The file could not be opened")
          input.use { store.import(it, size) }
          changed()
        } catch (e: NpuFileException) {
          failure = e.message
        } catch (e: IOException) {
          Log.w(TAG, "Import failed", e)
          failure = "The file could not be read"
        } catch (e: SecurityException) {
          Log.w(TAG, "Import failed", e)
          failure = "The file could not be opened"
        }
      }
      _import.value = failure?.let(NpuImport::Failed) ?: NpuImport.Idle
    }
  }

  private fun sizeOf(context: Context, uri: Uri): Long? =
    context.contentResolver.query(uri, arrayOf(OpenableColumns.SIZE), null, null, null)?.use {
      if (it.moveToFirst() && !it.isNull(0)) it.getLong(0) else null
    }
}
