package com.google.ai.edge.gallery.render

import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.performClick
import androidx.compose.ui.unit.LayoutDirection
import androidx.test.core.app.ApplicationProvider
import com.github.takahirom.roborazzi.captureScreenRoboImage
import com.google.ai.edge.gallery.R
import com.google.ai.edge.gallery.data.Accelerator
import com.google.ai.edge.gallery.data.BuiltInTaskId
import com.google.ai.edge.gallery.data.Category
import com.google.ai.edge.gallery.data.Model
import com.google.ai.edge.gallery.data.ModelDownloadStatus
import com.google.ai.edge.gallery.data.ModelDownloadStatusType
import com.google.ai.edge.gallery.data.Task
import com.google.ai.edge.gallery.data.createLlmChatConfigs
import com.google.ai.edge.gallery.proto.Theme
import com.google.ai.edge.gallery.ui.common.ConfigDialog
import com.google.ai.edge.gallery.ui.common.chat.ChatMessageText
import com.google.ai.edge.gallery.ui.common.chat.ChatPanel
import com.google.ai.edge.gallery.ui.common.chat.ChatSide
import com.google.ai.edge.gallery.ui.common.chat.ChatViewModel
import com.google.ai.edge.gallery.ui.common.tos.TosViewModel
import com.google.ai.edge.gallery.ui.home.HomeScreen
import com.google.ai.edge.gallery.ui.home.SettingsDialog
import com.google.ai.edge.gallery.ui.hypr.Scaffold
import com.google.ai.edge.gallery.ui.llmsingleturn.LlmSingleTurnScreen
import com.google.ai.edge.gallery.ui.llmsingleturn.LlmSingleTurnViewModel
import com.google.ai.edge.gallery.ui.modelmanager.ModelList
import com.google.ai.edge.gallery.ui.modelmanager.ModelManagerUiState
import com.google.ai.edge.gallery.ui.modelmanager.ModelManagerViewModel
import com.google.ai.edge.gallery.ui.theme.GalleryTheme
import com.google.ai.edge.gallery.ui.theme.ThemeSettings
import io.mockk.every
import io.mockk.mockk
import kotlinx.coroutines.flow.MutableStateFlow
import org.junit.After
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

/**
 * Renders the main screens to images under build/renders, with stand-in view models. It checks
 * nothing by itself: the images are for looking at.
 */
@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [35], application = android.app.Application::class, qualifiers = "w412dp-h915dp-420dpi")
class RenderScreensTest {
  @get:Rule val rule = createComposeRule()

  private val model =
    Model(
      name = "Gemma 4 E2B",
      info = "A small model that reads prompts on the NPU and writes on the CPU.",
      configs =
        createLlmChatConfigs(
          accelerators = listOf(Accelerator.CPU_NPU, Accelerator.CPU, Accelerator.GPU),
          defaultMaxContextLength = 4096,
          supportThinking = true,
        ),
    )

  private fun task(id: String, label: String, about: String) =
    Task(
      id = id,
      label = label,
      category = Category.LLM,
      iconVectorResourceId = R.drawable.logo,
      description = about,
      shortDescription = about,
      models = mutableListOf(model),
    )

  private val tasks =
    listOf(
      task(BuiltInTaskId.LLM_CHAT, "AI Chat", "Chat with an on-device model"),
      task(BuiltInTaskId.LLM_ASK_IMAGE, "Ask Image", "Ask about a picture"),
      task(BuiltInTaskId.LLM_ASK_AUDIO, "Audio Scribe", "Transcribe a recording"),
      task(BuiltInTaskId.LLM_PROMPT_LAB, "Prompt Lab", "Single turn prompts"),
    )

  private val uiState =
    ModelManagerUiState(
      tasks = tasks,
      tasksByCategory = mapOf(Category.LLM.id to tasks),
      modelDownloadStatus =
        mapOf(model.name to ModelDownloadStatus(status = ModelDownloadStatusType.SUCCEEDED)),
      loadingModelAllowlist = false,
      selectedModel = model,
    )

  private fun manager(): ModelManagerViewModel =
    mockk<ModelManagerViewModel>(relaxed = true).also {
      every { it.uiState } returns MutableStateFlow(uiState)
      every { it.getTaskById(any()) } answers { tasks.first { t -> t.id == firstArg<String>() } }
      every { it.readThemeOverride() } returns Theme.THEME_DARK
    }

  private fun tos(): TosViewModel =
    mockk<TosViewModel>(relaxed = true).also { every { it.getIsTosAccepted() } returns true }

  @After
  fun reset() {
    ThemeSettings.themeOverride.value = Theme.THEME_AUTO
    RuntimeEnvironment.setFontScale(1f)
  }

  private fun render(
    name: String,
    light: Boolean = false,
    rtl: Boolean = false,
    fontScale: Float = 1f,
    act: () -> Unit = {},
    content: @Composable () -> Unit,
  ) {
    ThemeSettings.themeOverride.value = if (light) Theme.THEME_LIGHT else Theme.THEME_DARK
    RuntimeEnvironment.setFontScale(fontScale)
    // The loaders never stop, so the clock is moved by hand.
    rule.mainClock.autoAdvance = false
    rule.setContent {
      GalleryTheme {
        if (rtl) {
          CompositionLocalProvider(LocalLayoutDirection provides LayoutDirection.Rtl) { content() }
        } else {
          content()
        }
      }
    }
    rule.mainClock.advanceTimeBy(4000)
    act()
    rule.mainClock.advanceTimeBy(2000)
    captureScreenRoboImage("build/renders/$name.png")
  }

  @Composable
  private fun Home() =
    HomeScreen(
      modelManagerViewModel = manager(),
      tosViewModel = tos(),
      navigateToTaskScreen = {},
      onModelsClicked = {},
      onNotificationsClicked = {},
      enableAnimation = false,
    )

  private fun openDrawer() {
    val menu =
      ApplicationProvider.getApplicationContext<android.content.Context>()
        .getString(R.string.cd_menu)
    rule.onNodeWithContentDescription(menu).performClick()
  }

  @Composable
  private fun Chat() {
    val chat = object : ChatViewModel(llmSessionManager = mockk(relaxed = true)) {}
    chat.addMessage(
      model,
      ChatMessageText(content = "Why is the sky blue?", side = ChatSide.USER),
    )
    chat.addMessage(
      model,
      ChatMessageText(
        content =
          "Sunlight scatters off the air. **Blue** light scatters the most, so it reaches you " +
            "from every direction.\n\n- short waves scatter more\n- `rayleigh ~ 1/λ^4`",
        side = ChatSide.AGENT,
        latencyMs = 2400f,
        accelerator = "CPU + NPU",
      ),
    )
    val vm = manager()
    Scaffold { padding ->
      ChatPanel(
        modelManagerViewModel = vm,
        task = tasks[0],
        selectedModel = model,
        viewModel = chat,
        innerPadding = padding,
        onSendMessage = { _, _ -> },
        onRunAgainClicked = { _, _ -> },
        onBenchmarkClicked = { _, _, _, _ -> },
        navigateUp = {},
        showImagePicker = true,
        showAudioPicker = true,
      )
    }
  }

  @Composable
  private fun Models() {
    val vm = manager()
    Scaffold { padding ->
      ModelList(
        task = tasks[0],
        modelManagerViewModel = vm,
        contentPadding = PaddingValues(top = padding.calculateTopPadding()),
        enableAnimation = false,
        onModelClicked = {},
        onBenchmarkClicked = {},
      )
    }
  }

  @Composable
  private fun Settings() =
    SettingsDialog(
      curThemeOverride = Theme.THEME_DARK,
      curFirebaseAnalytics = false,
      modelManagerViewModel = manager(),
      onDismissed = {},
    )

  @Composable
  private fun Configurations() =
    ConfigDialog(
      title = "Configurations",
      configs = model.configs,
      initialValues = model.configs.associate { it.key.label to it.defaultValue },
      onDismissed = {},
      onOk = { _, _, _ -> },
    )

  @Composable
  private fun PromptLab() =
    LlmSingleTurnScreen(
      modelManagerViewModel = manager(),
      navigateUp = {},
      viewModel = LlmSingleTurnViewModel(),
    )

  @Test fun home() = render("home") { Home() }

  @Test fun drawer() = render("drawer", act = ::openDrawer) { Home() }

  @Test fun chat() = render("chat") { Chat() }

  @Test fun modelList() = render("model-list") { Models() }

  @Test fun settings() = render("settings") { Settings() }

  @Test fun configurations() = render("configurations") { Configurations() }

  @Test fun promptLab() = render("prompt-lab") { PromptLab() }

  @Test fun homeLight() = render("home-light", light = true) { Home() }

  @Test fun chatLight() = render("chat-light", light = true) { Chat() }

  @Test
  fun configurationsLight() = render("configurations-light", light = true) { Configurations() }

  @Test fun homeRtlLargeFont() = render("home-rtl-large", rtl = true, fontScale = 1.6f) { Home() }

  @Test fun chatRtlLargeFont() = render("chat-rtl-large", rtl = true, fontScale = 1.6f) { Chat() }

  @Test
  fun configurationsRtlLargeFont() =
    render("configurations-rtl-large", rtl = true, fontScale = 1.6f) { Configurations() }
}
