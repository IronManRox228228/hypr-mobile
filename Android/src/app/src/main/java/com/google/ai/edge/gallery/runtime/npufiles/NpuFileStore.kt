package com.google.ai.edge.gallery.runtime.npufiles

import com.google.ai.edge.gallery.worker.ResumeAction
import com.google.ai.edge.gallery.worker.determineResumeAction
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URL
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import kotlin.coroutines.coroutineContext
import kotlinx.coroutines.ensureActive

/** A failure that trying again will not mend. [message] is shown to the user. */
class NpuFileException(message: String) : Exception(message)

/** Free space left over after a file is written. */
private const val SPARE_BYTES = 50L * 1024 * 1024
private const val TIMEOUT_MS = 30_000

/**
 * The NPU files in [dir]. A file gets its final name only once its size and hash are right, so
 * whatever is there under that name is whole, and a failed attempt leaves it alone.
 */
class NpuFileStore(
  private val dir: File,
  val files: List<NpuFile> = NpuDownload.FILES,
  private val freeBytes: (File) -> Long = { it.usableSpace },
) {
  fun has(file: NpuFile): Boolean = File(dir, file.name).let { it.isFile && it.length() == file.bytes }

  fun missing(): List<NpuFile> = files.filterNot(::has)

  private fun partOf(file: NpuFile) = File(dir, "${file.name}.part")

  /** How much of the files is on disk, finished or not. */
  fun bytesOnDisk(): Long =
    files.sumOf { if (has(it)) it.bytes else partOf(it).length().coerceAtMost(it.bytes) }

  private fun checkSpace(needed: Long) {
    dir.mkdirs()
    val free = freeBytes(dir)
    if (free < needed + SPARE_BYTES) {
      throw NpuFileException(
        "Not enough free space: ${megabytes(needed + SPARE_BYTES)} MB needed, " +
          "${megabytes(free)} MB free"
      )
    }
  }

  /**
   * Downloads [file], going on from where an earlier attempt stopped. Throws [IOException] for
   * failures worth trying again, and [NpuFileException] for the others. No credentials are sent.
   */
  suspend fun download(file: NpuFile, onBytes: (Long) -> Unit = {}, onChecking: () -> Unit = {}) {
    if (has(file)) return
    dir.mkdirs()
    val part = partOf(file)
    if (part.length() > file.bytes) part.delete()
    if (part.length() < file.bytes) {
      checkSpace(file.bytes - part.length())
      fetch(file, part, onBytes)
    }
    onChecking()
    if (part.length() != file.bytes || sha256(part) != file.sha256) {
      part.delete()
      throw NpuFileException("The download of ${file.label} is damaged. Try again.")
    }
    keep(part, file)
  }

  private fun open(url: String, from: Long): HttpURLConnection {
    val connection = URL(url).openConnection() as HttpURLConnection
    connection.connectTimeout = TIMEOUT_MS
    connection.readTimeout = TIMEOUT_MS
    // The bytes of the file itself, so that resuming at the part's size asks for the right range.
    connection.setRequestProperty("Accept-Encoding", "identity")
    if (from > 0) connection.setRequestProperty("Range", "bytes=$from-")
    return connection
  }

  private suspend fun fetch(file: NpuFile, part: File, onBytes: (Long) -> Unit) {
    var from = part.length()
    var connection = open(file.url, from)
    try {
      var action =
        determineResumeAction(
          connection.responseCode,
          connection.getHeaderField("Content-Range"),
          from,
        )
      if (action == ResumeAction.RESTART) {
        connection.disconnect()
        part.delete()
        from = 0L
        connection = open(file.url, from)
        action = ResumeAction.OVERWRITE
      }
      if (action == ResumeAction.COMPLETE) return
      val code = connection.responseCode
      if (code != HttpURLConnection.HTTP_OK && code != HttpURLConnection.HTTP_PARTIAL) {
        val message = "The server answered HTTP $code"
        if (code >= 500 || code == 408 || code == 429) throw IOException(message)
        throw NpuFileException(message)
      }
      var total = if (action == ResumeAction.APPEND) from else 0L
      connection.inputStream.use { input ->
        FileOutputStream(part, action == ResumeAction.APPEND).use { output ->
          val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
          while (true) {
            val read = input.read(buffer)
            // After the read, which can block for long: a cancelled download must not write into a
            // part file that the next one may already be writing.
            coroutineContext.ensureActive()
            if (read < 0) break
            total += read
            if (total > file.bytes) break
            output.write(buffer, 0, read)
            onBytes(read.toLong())
          }
        }
      }
      if (total > file.bytes) {
        part.delete()
        throw NpuFileException("The server sent the wrong file for ${file.label}")
      }
      if (total < file.bytes) throw IOException("The connection closed early")
    } finally {
      connection.disconnect()
    }
  }

  /**
   * Takes a file the user picked and keeps it if it is one of the NPU files, told by its size and
   * hash and not by its name. [size] is its size if the picker knows it. Returns which it is.
   */
  suspend fun import(input: InputStream, size: Long?): NpuFile {
    val largest = files.maxOf { it.bytes }
    if (size != null && files.none { it.bytes == size }) {
      throw NpuFileException("That is not one of the NPU files")
    }
    checkSpace(size ?: largest)
    val part = File.createTempFile("import", ".part", dir)
    try {
      val digest = MessageDigest.getInstance("SHA-256")
      var total = 0L
      part.outputStream().use { output ->
        val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
        while (total <= largest) {
          coroutineContext.ensureActive()
          val read = input.read(buffer)
          if (read < 0) break
          total += read
          digest.update(buffer, 0, read)
          output.write(buffer, 0, read)
        }
      }
      val hash = digest.hex()
      val file =
        files.firstOrNull { it.bytes == total && it.sha256 == hash }
          ?: throw NpuFileException(
            if (files.any { it.bytes == total }) {
              "That file is damaged or from another version"
            } else {
              "That is not one of the NPU files"
            }
          )
      keep(part, file)
      return file
    } finally {
      part.delete()
    }
  }

  private fun keep(part: File, file: NpuFile) {
    Files.move(
      part.toPath(),
      File(dir, file.name).toPath(),
      StandardCopyOption.REPLACE_EXISTING,
    )
  }

  private suspend fun sha256(file: File): String {
    val digest = MessageDigest.getInstance("SHA-256")
    file.inputStream().use { input ->
      val buffer = ByteArray(1 shl 16)
      while (true) {
        coroutineContext.ensureActive()
        val read = input.read(buffer)
        if (read < 0) break
        digest.update(buffer, 0, read)
      }
    }
    return digest.hex()
  }

  private fun MessageDigest.hex() = digest().joinToString("") { "%02x".format(it) }
}

fun megabytes(bytes: Long): Long = (bytes + 500_000) / 1_000_000
