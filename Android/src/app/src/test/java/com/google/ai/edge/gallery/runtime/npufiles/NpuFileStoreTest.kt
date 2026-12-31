package com.google.ai.edge.gallery.runtime.npufiles

import java.io.ByteArrayInputStream
import java.io.File
import java.io.IOException
import java.net.ServerSocket
import java.net.Socket
import java.security.MessageDigest
import java.util.Collections
import kotlin.concurrent.thread
import kotlin.coroutines.cancellation.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

private val MODEL_DATA = ByteArray(200_000) { (it * 31 % 251).toByte() }
private val TABLE_DATA = ByteArray(3_000) { (it % 97).toByte() }

/** Answers GET requests for one body, on this machine. */
private class FakeServer(var body: ByteArray) : AutoCloseable {
  private val socket = ServerSocket(0)
  val requests: MutableList<Map<String, String>> = Collections.synchronizedList(mutableListOf())
  /** Closes the next response after this many bytes of the body. */
  @Volatile var dropAfter: Int? = null
  @Volatile var status: Int? = null

  fun url(path: String = "/file") = "http://127.0.0.1:${socket.localPort}$path"

  init {
    thread(isDaemon = true) {
      while (!socket.isClosed) {
        val client = runCatching { socket.accept() }.getOrNull() ?: break
        runCatching { client.use(::answer) }
      }
    }
  }

  private fun answer(client: Socket) {
    val reader = client.getInputStream().bufferedReader()
    val path = reader.readLine().split(" ")[1]
    val headers =
      generateSequence { reader.readLine()?.takeIf { it.isNotEmpty() } }
        .associate { it.substringBefore(':').lowercase() to it.substringAfter(':').trim() }
    requests.add(headers + ("path" to path))
    val output = client.getOutputStream()
    fun head(line: String, vararg more: String) {
      val lines = listOf("HTTP/1.1 $line", "Connection: close") + more
      output.write((lines.joinToString("\r\n") + "\r\n\r\n").toByteArray())
    }
    status?.let {
      head("$it Nope", "Content-Length: 0")
      return
    }
    if (path == "/moved") {
      head("302 Found", "Location: ${url()}", "Content-Length: 0")
      return
    }
    val from = headers["range"]?.removePrefix("bytes=")?.removeSuffix("-")?.toInt()
    val rest = body.copyOfRange(from ?: 0, body.size)
    if (from == null) {
      head("200 OK", "Content-Length: ${rest.size}")
    } else {
      head(
        "206 Partial Content",
        "Content-Length: ${rest.size}",
        "Content-Range: bytes $from-${body.size - 1}/${body.size}",
      )
    }
    val drop = dropAfter
    dropAfter = null
    output.write(rest, 0, drop ?: rest.size)
    output.flush()
  }

  override fun close() = socket.close()
}

private fun sha256(data: ByteArray) =
  MessageDigest.getInstance("SHA-256").digest(data).joinToString("") { "%02x".format(it) }

class NpuFileStoreTest {
  @get:Rule val folder = TemporaryFolder()

  private val server = FakeServer(MODEL_DATA)

  @After fun stop() = server.close()

  private val model
    get() =
      NpuFile("model.tflite", "the NPU model", 200_000, sha256(MODEL_DATA), server.url())

  private val table =
    NpuFile("table.bin", "the position table", 3_000, sha256(TABLE_DATA), "unused")

  private fun store(vararg files: NpuFile, free: Long = 1L shl 40) =
    NpuFileStore(folder.root, files.toList().ifEmpty { listOf(model, table) }, { free })

  private fun stored(file: NpuFile) = File(folder.root, file.name)

  private fun names() = folder.root.list().orEmpty().toList().sorted()

  private fun import(store: NpuFileStore, data: ByteArray, size: Long? = data.size.toLong()) =
    runBlocking {
      store.import(ByteArrayInputStream(data), size)
    }

  private fun download(store: NpuFileStore) = runBlocking { store.download(model) }

  private fun refused(block: () -> Unit) =
    assertThrows(NpuFileException::class.java) { block() }.message

  @Test
  fun import_tellsTheFilesByContent() {
    val store = store()

    assertEquals(table, import(store, TABLE_DATA))
    assertEquals(listOf(model), store.missing())
    assertEquals(model, import(store, MODEL_DATA, size = null))

    assertEquals(emptyList<NpuFile>(), store.missing())
    assertArrayEquals(MODEL_DATA, stored(model).readBytes())
    assertArrayEquals(TABLE_DATA, stored(table).readBytes())
    assertEquals(listOf("model.tflite", "table.bin"), names())
  }

  @Test
  fun import_wrongHash_keepsTheGoodFile() {
    val store = store()
    import(store, MODEL_DATA)
    val wrong = MODEL_DATA.copyOf().also { it[5]++ }

    assertEquals("That file is damaged or from another version", refused { import(store, wrong) })

    assertArrayEquals(MODEL_DATA, stored(model).readBytes())
    assertEquals(listOf("model.tflite"), names())
  }

  @Test
  fun import_wrongSize_isRejected() {
    val store = store()
    import(store, TABLE_DATA)

    val short = TABLE_DATA.copyOf(2_999)
    assertEquals("That is not one of the NPU files", refused { import(store, short) })
    assertEquals("That is not one of the NPU files", refused { import(store, short, size = null) })
    val long = ByteArray(300_000)
    assertEquals("That is not one of the NPU files", refused { import(store, long, size = null) })

    assertArrayEquals(TABLE_DATA, stored(table).readBytes())
    assertEquals(listOf("table.bin"), names())
  }

  @Test
  fun download_followsRedirects_withoutCredentials() {
    val store = store(model.copy(url = server.url("/moved")))

    runBlocking { store.download(store.files.single()) }

    assertArrayEquals(MODEL_DATA, stored(model).readBytes())
    assertEquals(listOf("/moved", "/file"), server.requests.map { it["path"] })
    assertTrue(server.requests.none { "authorization" in it || "cookie" in it })
    assertEquals(listOf("model.tflite"), names())
  }

  @Test
  fun download_resumesAfterALostConnection() {
    val store = store()
    server.dropAfter = 70_000

    assertThrows(IOException::class.java) { download(store) }
    assertFalse(stored(model).exists())
    assertEquals(70_000L, store.bytesOnDisk())

    download(store)

    assertEquals("bytes=70000-", server.requests.last()["range"])
    assertArrayEquals(MODEL_DATA, stored(model).readBytes())
    assertEquals(listOf("model.tflite"), names())
  }

  @Test
  fun download_wrongHash_leavesNothingAndKeepsWhatWasThere() {
    server.body = MODEL_DATA.copyOf().also { it[0]++ }
    // A file of the wrong size under the final name, which a failed attempt must not touch.
    stored(model).writeBytes(byteArrayOf(1, 2, 3))

    refused { download(store()) }

    assertArrayEquals(byteArrayOf(1, 2, 3), stored(model).readBytes())
    assertEquals(listOf("model.tflite"), names())
  }

  @Test
  fun download_wrongSize_isRejected() {
    server.body = MODEL_DATA + 7

    refused { download(store()) }

    assertEquals(emptyList<String>(), names())
  }

  @Test
  fun download_serverRefusal_isFinalButServerTroubleIsNot() {
    server.status = 404
    assertEquals("The server answered HTTP 404", refused { download(store()) })
    server.status = 503
    assertThrows(IOException::class.java) { download(store()) }
  }

  @Test
  fun download_withoutRoom_doesNotStart() {
    val message = refused { download(store(free = 1_000_000)) }

    assertTrue(message!!, message.startsWith("Not enough free space"))
    assertTrue(server.requests.isEmpty())
  }

  @Test
  fun import_withoutRoom_writesNothing() {
    refused { import(store(free = 1_000_000), MODEL_DATA) }

    assertEquals(emptyList<String>(), names())
  }

  @Test
  fun download_cancelled_keepsOnlyThePart() = runBlocking {
    val store = store()
    var cancelled = false
    lateinit var job: Job
    job =
      launch(Dispatchers.IO, start = CoroutineStart.LAZY) {
        try {
          store.download(model, onBytes = { job.cancel() })
        } catch (e: CancellationException) {
          cancelled = true
          throw e
        }
      }
    job.start()
    job.join()

    assertTrue(cancelled)
    assertEquals(listOf("model.tflite.part"), names())
    assertTrue(store.bytesOnDisk() in 1L until 200_000L)
  }
}
