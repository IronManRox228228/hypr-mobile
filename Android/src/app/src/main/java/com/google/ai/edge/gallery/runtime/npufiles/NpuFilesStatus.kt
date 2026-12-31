package com.google.ai.edge.gallery.runtime.npufiles

/** What importing files is doing. */
sealed interface NpuImport {
  data object Idle : NpuImport

  data object Checking : NpuImport

  data class Failed(val message: String) : NpuImport
}

/** What the download is doing, as far as the settings need to know. */
sealed interface NpuTransfer {
  data object None : NpuTransfer

  data class Downloading(val percent: Int, val checking: Boolean) : NpuTransfer

  /** Queued or interrupted: waiting for a connection. */
  data class Waiting(val percent: Int) : NpuTransfer

  data class Failed(val message: String) : NpuTransfer
}

/** The line that says how things stand, in plain words. */
fun npuStatus(
  missing: List<NpuFile>,
  files: List<NpuFile>,
  transfer: NpuTransfer,
  import: NpuImport,
): String {
  if (import == NpuImport.Checking) return "Checking the file..."
  if (missing.isEmpty()) return "Ready"
  when (transfer) {
    is NpuTransfer.Downloading ->
      return if (transfer.checking) "Checking the download..."
      else "Downloading, ${transfer.percent}%"
    is NpuTransfer.Waiting -> return "Waiting for a connection, ${transfer.percent}%"
    else -> {}
  }
  val state =
    if (missing.size == files.size) "Missing" else "Still missing: ${missing.single().label}"
  val error =
    (import as? NpuImport.Failed)?.message ?: (transfer as? NpuTransfer.Failed)?.message
  return if (error == null) state else "$error. $state.".replace("..", ".")
}
