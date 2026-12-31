package com.google.ai.edge.gallery.runtime.npufiles

import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.Context
import android.content.pm.ServiceInfo
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.work.CoroutineWorker
import androidx.work.ForegroundInfo
import androidx.work.WorkerParameters
import androidx.work.workDataOf
import java.io.IOException

private const val TAG = "NpuDownloadWorker"
private const val CHANNEL = "npu_files"
private const val NOTIFICATION_ID = 0x4859
/** A lost connection waits for the network; this bounds a server that keeps failing. */
private const val MAX_ATTEMPTS = 30

/** Downloads the NPU files that are missing. It goes on while the app is closed. */
class NpuDownloadWorker(context: Context, parameters: WorkerParameters) :
  CoroutineWorker(context, parameters) {
  override suspend fun doWork(): Result {
    val store = NpuFiles.store(applicationContext) ?: return failed("App storage is not available")
    val total = store.files.sumOf { it.bytes }
    var done = store.bytesOnDisk()
    var reported = -1
    suspend fun report(checking: Boolean) {
      val percent = (done * 100 / total).toInt()
      setProgress(workDataOf(KEY_PERCENT to percent, KEY_CHECKING to checking))
      showInForeground(percent)
    }
    return try {
      report(checking = false)
      for (file in store.missing()) {
        var lastReport = 0L
        var checking = false
        val ticker: (Long) -> Unit = { bytes ->
          done += bytes
          val percent = (done * 100 / total).toInt()
          val now = System.currentTimeMillis()
          if (percent != reported && now - lastReport > 500) {
            reported = percent
            lastReport = now
            setProgressAsync(workDataOf(KEY_PERCENT to percent, KEY_CHECKING to checking))
          }
        }
        store.download(
          file,
          onBytes = ticker,
          onChecking = {
            checking = true
            setProgressAsync(workDataOf(KEY_PERCENT to reported, KEY_CHECKING to true))
          },
        )
        NpuFiles.changed()
        done = store.bytesOnDisk()
        report(checking = false)
      }
      Result.success()
    } catch (e: NpuFileException) {
      failed(e.message ?: "The download failed")
    } catch (e: IOException) {
      Log.w(TAG, "Download interrupted", e)
      if (runAttemptCount < MAX_ATTEMPTS) Result.retry()
      else failed("The download keeps failing. Check the connection and try again.")
    }
  }

  private fun failed(message: String) = Result.failure(workDataOf(KEY_ERROR to message))

  /** Keeps the download going with the app closed. Without it the system may stop it sooner. */
  private suspend fun showInForeground(percent: Int) {
    applicationContext
      .getSystemService(NotificationManager::class.java)
      .createNotificationChannel(
        NotificationChannel(CHANNEL, "NPU files", NotificationManager.IMPORTANCE_LOW)
      )
    val notification =
      NotificationCompat.Builder(applicationContext, CHANNEL)
        .setContentTitle("Downloading NPU files")
        .setContentText("$percent%")
        .setSmallIcon(android.R.drawable.stat_sys_download)
        .setOngoing(true)
        .setProgress(100, percent, false)
        .build()
    try {
      setForeground(
        ForegroundInfo(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
      )
    } catch (e: IllegalStateException) {
      // The system refuses to start a foreground service from the background.
      Log.w(TAG, "Running without a notification", e)
    }
  }

  companion object {
    const val KEY_PERCENT = "percent"
    const val KEY_CHECKING = "checking"
    const val KEY_ERROR = "error"
  }
}
