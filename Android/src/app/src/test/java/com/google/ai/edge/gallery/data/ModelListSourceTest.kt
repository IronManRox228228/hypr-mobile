package com.google.ai.edge.gallery.data

import com.google.ai.edge.gallery.common.getJsonResponse
import java.io.File
import java.net.ServerSocket
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

private fun list(name: String) =
  """{"models":[{"name":"$name","modelId":"a/b","modelFile":"m","commitHash":"c",""" +
    """"description":"d","sizeInBytes":1}]}"""

private val ModelAllowlist?.firstName
  get() = this?.models?.first()?.name

class ModelListSourceTest {
  @get:Rule val folder = TemporaryFolder()

  private val saved
    get() = File(folder.root, "model_allowlist.json")

  /** Work put off to the background, run when the test says so. */
  private val later = mutableListOf<() -> Unit>()

  private fun source(fetch: () -> String?, bundled: String? = list("bundled")) =
    ModelListSource(saved, fetch, { bundled }, { later.add(it) })

  private fun runLater() = later.toList().also { later.clear() }.forEach { it() }

  private fun names() = folder.root.list().orEmpty().toList()

  @Test
  fun aSavedListIsUsedWithoutWaitingForAFetchThatNeverAnswers() {
    saved.writeText(list("saved"))
    val never = CountDownLatch(1)
    var background: Thread? = null
    val source =
      ModelListSource(
        saved,
        fetch = {
          never.await()
          null
        },
        bundled = { null },
        inBackground = { background = thread(isDaemon = true) { it() } },
      )

    val started = System.nanoTime()
    assertEquals("saved", source.load().firstName)

    assertTrue(System.nanoTime() - started < TimeUnit.SECONDS.toNanos(2))
    assertTrue(background!!.isAlive)
    never.countDown()
  }

  @Test
  fun aNewListIsSavedForTheNextStart() {
    saved.writeText(list("saved"))
    val source = source({ list("new") })

    assertEquals("saved", source.load().firstName)
    runLater()

    assertEquals("new", source({ null }).load().firstName)
    assertEquals(listOf("model_allowlist.json"), names())
  }

  @Test
  fun aBadOrFailedDownloadKeepsTheSavedList() {
    saved.writeText(list("saved"))
    val bad =
      listOf(null, "", "<html>", "{}", """{"models":[]}""", """{"models":[{"name":"x"}]}""")
    for (answer in bad) {
      assertEquals("saved", source({ answer }).load().firstName)
      runLater()
      assertEquals(list("saved"), saved.readText())
    }
    assertEquals(listOf("model_allowlist.json"), names())
  }

  @Test
  fun aFirstStartFetchesAndSaves() {
    assertEquals("new", source({ list("new") }).load().firstName)
    assertEquals(list("new"), saved.readText())
    assertTrue(later.isEmpty())
  }

  @Test
  fun aSavedListThatDoesNotParseCountsAsNone() {
    saved.writeText("""{"models":[{"name":"old"}]}""")

    assertEquals("new", source({ list("new") }).load().firstName)
    assertEquals(list("new"), saved.readText())
  }

  @Test
  fun aFirstStartAgainstASilentServerEndsInTheBundledList() {
    ServerSocket(0).use { silent ->
      val url = "http://127.0.0.1:${silent.localPort}/list.json"
      val fetch = {
        getJsonResponse<ModelAllowlist>(url, connectTimeoutMs = 300, readTimeoutMs = 300)
          ?.textContent
      }

      assertEquals("bundled", source(fetch).load().firstName)
      assertNull(source(fetch, bundled = null).load())
      assertEquals(emptyList<String>(), names())
    }
  }

  @Test
  fun theListShippedWithTheAppParses() {
    // Unit tests run in the module's directory.
    val shipped = File("src/main/assets/model_allowlist.json")

    assertNotNull(parseModelList(shipped.readText()))
  }
}
