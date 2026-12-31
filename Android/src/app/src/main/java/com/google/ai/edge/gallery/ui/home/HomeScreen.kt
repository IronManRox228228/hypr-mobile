/*
 * Copyright 2025 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.google.ai.edge.gallery.ui.home

// import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.tooling.preview.Preview
// import com.google.ai.edge.gallery.ui.theme.GalleryTheme
// import com.google.ai.edge.gallery.ui.preview.PreviewModelManagerViewModel
import com.google.ai.edge.gallery.ui.hypr.Vinyl
import androidx.compose.ui.unit.toSize
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.layout.onPlaced
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.LayoutCoordinates
import androidx.compose.ui.graphics.TransformOrigin
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.AbsoluteAlignment
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.ScrollState
import com.google.ai.edge.gallery.ui.hypr.hyprPanel
import androidx.compose.foundation.border
import androidx.compose.ui.graphics.SolidColor
import com.google.ai.edge.gallery.ui.theme.HyprShapes
import com.google.ai.edge.gallery.ui.theme.HyprShape
import com.google.ai.edge.gallery.ui.common.HyprWordmark
import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.DrawableRes
import androidx.annotation.StringRes
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.PagerState
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.text.TextAutoSize
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ListAlt
import androidx.compose.material.icons.rounded.Error
import androidx.compose.material.icons.rounded.Flag
import androidx.compose.material.icons.rounded.Notifications
import androidx.compose.material.icons.rounded.Settings
import com.google.ai.edge.gallery.ui.hypr.AlertDialog
import com.google.ai.edge.gallery.ui.hypr.Card
import androidx.compose.material3.CardDefaults
import com.google.ai.edge.gallery.ui.hypr.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import com.google.ai.edge.gallery.ui.hypr.ModalDrawerSheet
import com.google.ai.edge.gallery.ui.hypr.Scaffold
import com.google.ai.edge.gallery.ui.hypr.Text
import com.google.ai.edge.gallery.ui.hypr.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.res.vectorResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import com.google.ai.edge.gallery.GalleryTopAppBar
import com.google.ai.edge.gallery.R
import com.google.ai.edge.gallery.data.AppBarAction
import com.google.ai.edge.gallery.data.AppBarActionType
import com.google.ai.edge.gallery.data.BuiltInTaskId
import com.google.ai.edge.gallery.data.Category
import com.google.ai.edge.gallery.data.CategoryInfo
import com.google.ai.edge.gallery.data.Task
import com.google.ai.edge.gallery.ui.common.TaskIcon
import com.google.ai.edge.gallery.ui.common.buildTrackableUrlAnnotatedString
import com.google.ai.edge.gallery.ui.common.rememberDelayedAnimationProgress
import com.google.ai.edge.gallery.ui.common.tos.AppTosDialog
import com.google.ai.edge.gallery.ui.common.tos.TosViewModel
import com.google.ai.edge.gallery.ui.modelmanager.ModelManagerViewModel
import com.google.ai.edge.gallery.ui.theme.customColors
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

private const val TAG = "AGHomeScreen"
private const val TASK_COUNT_ANIMATION_DURATION = 250
private const val ANIMATION_INIT_DELAY = 0L
private const val TOP_APP_BAR_ANIMATION_DURATION = 600
private const val TITLE_FIRST_LINE_ANIMATION_DURATION = 600
private const val TITLE_SECOND_LINE_ANIMATION_DURATION = 600
private const val TITLE_SECOND_LINE_ANIMATION_START =
  ANIMATION_INIT_DELAY + (TITLE_FIRST_LINE_ANIMATION_DURATION * 0.5).toInt()
private const val TASK_LIST_ANIMATION_START = TITLE_SECOND_LINE_ANIMATION_START + 110
private const val TASK_CARD_ANIMATION_DELAY_OFFSET = 100
private const val TASK_CARD_ANIMATION_DURATION = 600
private const val CONTENT_COMPOSABLES_ANIMATION_DURATION = 1200
private const val CONTENT_COMPOSABLES_OFFSET_Y = 16

/** Navigation destination data */
private object HomeScreenDestination {
  @StringRes val titleRes = R.string.app_name
}

private val PREDEFINED_CATEGORY_ORDER = listOf(Category.LLM.id, Category.EXPERIMENTAL.id)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun HomeScreen(
  modelManagerViewModel: ModelManagerViewModel,
  tosViewModel: TosViewModel,
  navigateToTaskScreen: (Task) -> Unit,
  onModelsClicked: () -> Unit,
  onNotificationsClicked: () -> Unit,
  enableAnimation: Boolean,
  modifier: Modifier = Modifier,
) {
  val uiState by modelManagerViewModel.uiState.collectAsState()
  var showSettingsDialog by remember { mutableStateOf(false) }
  var showTosDialog by remember { mutableStateOf(!tosViewModel.getIsTosAccepted()) }
  val scope = rememberCoroutineScope()
  val context = LocalContext.current
  val isDevBuild = context.packageName.endsWith(".dev")

  val tasks = uiState.tasks

  val categoryMap: Map<String, CategoryInfo> =
    remember(tasks) { tasks.associateBy { it.category.id }.mapValues { it.value.category } }
  val sortedCategories =
    remember(categoryMap) {
      categoryMap.keys
        .toList()
        .sortedWith { a, b ->
          val indexA = PREDEFINED_CATEGORY_ORDER.indexOf(a)
          val indexB = PREDEFINED_CATEGORY_ORDER.indexOf(b)
          // Check if both categories are in the predefined order
          if (indexA != -1 && indexB != -1) {
            indexA.compareTo(indexB)
          }
          // Check if only category 'a' is in the predefined order
          else if (indexA != -1) {
            -1
          }
          // Check if only category 'b' is in the predefined order
          else if (indexB != -1) {
            1
          }
          // If neither is in the predefined order, sort by label
          else {
            val ca = categoryMap[a]!!
            val cb = categoryMap[b]!!
            val caLabel = getCategoryLabel(context = context, category = ca)
            val cbLabel = getCategoryLabel(context = context, category = cb)
            caLabel.compareTo(cbLabel)
          }
        }
        .map { categoryMap[it]!! }
    }

  // Show home screen content when TOS has been accepted.
  if (!showTosDialog) {
    // The code below manages the display of the model allowlist loading indicator with a debounced
    // delay. It ensures that a progress indicator is only shown if the loading operation
    // (represented by `uiState.loadingModelAllowlist`) takes longer than 200 milliseconds.
    // If the loading completes within 200ms, the indicator is never shown,
    // preventing a "flicker" and improving the perceived responsiveness of the UI.
    // The `loadingModelAllowlistDelayed` state is used to control the actual
    // visibility of the indicator based on this debounced logic.
    var loadingModelAllowlistDelayed by remember { mutableStateOf(false) }
    // This effect runs whenever uiState.loadingModelAllowlist changes
    LaunchedEffect(uiState.loadingModelAllowlist) {
      if (uiState.loadingModelAllowlist) {
        // If loading starts, wait for 200ms
        delay(200)
        // After 200ms, check if loadingModelAllowlist is still true
        if (uiState.loadingModelAllowlist) {
          loadingModelAllowlistDelayed = true
        }
      } else {
        // If loading finishes, immediately hide the indicator
        loadingModelAllowlistDelayed = false
      }
    }

    // Label and spinner to show when in the process of loading model allowlist.
    if (loadingModelAllowlistDelayed) {
      Row(
        modifier = Modifier.fillMaxSize(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.Center,
      ) {
        CircularProgressIndicator(
          trackColor = MaterialTheme.colorScheme.surfaceVariant,
          strokeWidth = 3.dp,
          modifier = Modifier.padding(end = 8.dp).size(20.dp),
        )
        Text(
          stringResource(R.string.loading_model_list),
          style = MaterialTheme.typography.bodyMedium,
        )
      }
    }
    // Main UI when allowlist is done loading.
    if (!loadingModelAllowlistDelayed && !uiState.loadingModelAllowlist) {
      val drawerState = remember { SwipeDrawerState() }
      val scrollState = rememberScrollState()

      val requestPermissionLauncher =
        rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {
          isGranted: Boolean ->
          if (isGranted) {
            // FCM SDK (and your app) can post notifications.
          }
        }

      LaunchedEffect(Unit) {
        delay(2000)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
          if (
            ContextCompat.checkSelfPermission(context, Manifest.permission.POST_NOTIFICATIONS) !=
              PackageManager.PERMISSION_GRANTED
          ) {
            requestPermissionLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
          }
        }
      }

      // Close the menu when back button is pressed.
      BackHandler(drawerState.isOpen) { scope.launch { drawerState.close() } }

      SwipeDrawer(
        state = drawerState,
        drawerTitle = stringResource(R.string.cd_menu),
        onClose = { scope.launch { drawerState.close() } },
        drawer = {
          ModalDrawerSheet {
            Column(modifier = Modifier.padding(16.dp)) {
              Row(modifier = Modifier.fillMaxWidth()) {
                SquareDrawerItem(
                  label = stringResource(R.string.drawer_settings_label),
                  description = stringResource(R.string.drawer_settings_description),
                  icon = Icons.Rounded.Settings,
                  onClick = {
                    showSettingsDialog = true
                    scope.launch { drawerState.close() }
                  },
                  modifier = Modifier.weight(1f),
                  iconBrush = SolidColor(MaterialTheme.colorScheme.primary),
                )
                Spacer(modifier = Modifier.width(16.dp))
                SquareDrawerItem(
                  label = stringResource(R.string.drawer_models_label),
                  description = stringResource(R.string.drawer_models_description),
                  icon = Icons.AutoMirrored.Rounded.ListAlt,
                  onClick = {
                    scope.launch { drawerState.close() }
                    scope.launch {
                      delay(50)
                      onModelsClicked()
                    }
                  },
                  modifier = Modifier.weight(1f),
                  iconBrush = SolidColor(MaterialTheme.colorScheme.primary),
                )
              }
              Spacer(modifier = Modifier.height(16.dp))
              Row(modifier = Modifier.fillMaxWidth()) {
              }
            }
          }
        },
      ) {
        val dock = remember { LogoDockState() }
        Box(Modifier.onPlaced { dock.screen = it }) {
          Scaffold(
            topBar = {
              // Top bar animation:
              //
              // Fade in and move down at the same time.
              val progress =
                if (!enableAnimation) 1f
                else
                  rememberDelayedAnimationProgress(
                    initialDelay = ANIMATION_INIT_DELAY - 50,
                    animationDurationMs = TOP_APP_BAR_ANIMATION_DURATION,
                    animationLabel = "top bar",
                  )
              Box(
                modifier =
                  Modifier.onPlaced(dock::placeBar)
                    .graphicsLayer {
                      alpha = progress
                      translationY = ((-16).dp * (1 - progress)).toPx()
                    }
                    .onPlaced { dock.bar = it }
              ) {
                GalleryTopAppBar(
                  title = stringResource(HomeScreenDestination.titleRes),
                  showTitle = false,
                  leftActionModifier = Modifier.onGloballyPositioned(dock::placeButton),
                  leftAction =
                    AppBarAction(
                      actionType = AppBarActionType.MENU,
                      actionFn = {
                        scope.launch { drawerState.apply { if (isOpen) close() else open() } }
                      },
                    ),
                )
              }
            },
          ) { innerPadding ->
            // Outer box for coloring the background edge to edge.
            Box(
              contentAlignment = Alignment.TopCenter,
              modifier = Modifier.fillMaxSize(),
            ) {
              // Inner box to hold content.
              Box(
                contentAlignment = Alignment.TopCenter,
                modifier =
                  Modifier.fillMaxSize()
                    .padding(top = innerPadding.calculateTopPadding())
                    .verticalScroll(scrollState),
              ) {
                Column(modifier = Modifier.fillMaxWidth()) {
                  var selectedCategoryIndex by remember { mutableIntStateOf(0) }
                  val featuredDecisionLabTask = tasks.find { it.id == BuiltInTaskId.DECISION_LAB }

                  // App title and intro text.
                  Column(
                    modifier =
                      Modifier.padding(horizontal = 24.dp)
                        .padding(top = 24.dp, bottom = 16.dp)
                        .semantics(mergeDescendants = true) {},
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                  ) {
                    // The wordmark's place on the page. DockingWordmark draws it.
                    WordmarkSlot(dock, scrollState)
                    IntroText(enableAnimation = enableAnimation)
                    when {
                      featuredDecisionLabTask != null -> {
                        val titleRes = R.string.explore_latest_demo_title
                        val descriptionRes = R.string.explore_latest_demo_description
                        FeaturedIntroText(
                          titleRes = titleRes,
                          descriptionRes = descriptionRes,
                          iconRes = null,
                          enableAnimation = enableAnimation,
                        )
                      }
                    }
                  }

                  // Tab header for categories.
                  //
                  // synchronizes the `pagerState` and the `selectedCategoryIndex` to ensure that
                  //  both the tab header and the task list always show the correct category and page.
                  val pagerState = rememberPagerState(pageCount = { sortedCategories.size })
                  LaunchedEffect(pagerState.settledPage) {
                    selectedCategoryIndex = pagerState.settledPage
                  }
                  if (sortedCategories.size > 1) {
                    CategoryTabHeader(
                      sortedCategories = sortedCategories,
                      selectedIndex = selectedCategoryIndex,
                      enableAnimation = enableAnimation,
                      onCategorySelected = { index ->
                        selectedCategoryIndex = index
                        scope.launch { pagerState.animateScrollToPage(page = index) }
                      },
                    )
                  }

                  // Task list in a horizontal pager. Each page shows the list of tasks for the
                  // category.
                  TaskList(
                    pagerState = pagerState,
                    sortedCategories = sortedCategories,
                    tasksByCategories = uiState.tasksByCategory,
                    featuredDecisionLabTask = featuredDecisionLabTask,
                    enableAnimation = enableAnimation,
                    navigateToTaskScreen = navigateToTaskScreen,
                  )

                  Spacer(modifier = Modifier.height(innerPadding.calculateBottomPadding() + 10.dp))
                }
              }

            }
          }
          DockingWordmark(
            dock,
            scrollState,
            enableAnimation,
            // Placed from the left in either layout direction, as the translation is from there.
            Modifier.align(AbsoluteAlignment.TopLeft),
          )
        }
      }
    }
  }

  // Show TOS dialog for users to accept.
  if (showTosDialog) {
    AppTosDialog(
      onTosAccepted = {
        showTosDialog = false
        tosViewModel.acceptTos()
      }
    )
  }

  // Settings dialog.
  if (showSettingsDialog) {
    SettingsDialog(
      curThemeOverride = modelManagerViewModel.readThemeOverride(),
      curFirebaseAnalytics = modelManagerViewModel.readFirebaseAnalytics(),
      modelManagerViewModel = modelManagerViewModel,
      onDismissed = { showSettingsDialog = false },
    )
  }

  if (uiState.loadingModelAllowlistError.isNotEmpty()) {
    AlertDialog(
      icon = {
        Icon(
          Icons.Rounded.Error,
          contentDescription = stringResource(R.string.cd_error),
          tint = MaterialTheme.colorScheme.error,
        )
      },
      title = { Text(uiState.loadingModelAllowlistError) },
      text = { Text(stringResource(R.string.error_internet_connection)) },
      onDismissRequest = { modelManagerViewModel.loadModelAllowlist() },
      confirmButton = {
        TextButton(onClick = { modelManagerViewModel.loadModelAllowlist() }) {
          Text(stringResource(R.string.retry))
        }
      },
      dismissButton = {
        TextButton(onClick = { modelManagerViewModel.clearLoadModelAllowlistError() }) {
          Text(stringResource(R.string.cancel))
        }
      },
    )
  }
}

private val WORDMARK_HEIGHT = 40.dp

/** What the wordmark's way to the top bar is worked out from, all in the screen's coordinates. */
private class LogoDockState {
  var screen: LayoutCoordinates? = null
  var bar: LayoutCoordinates? = null

  var rest by mutableStateOf(Rect.Zero)
  var barBounds by mutableStateOf(Rect.Zero)
  var button by mutableStateOf(Rect.Zero)

  // Measured outside the bar's entrance animation, so that the animation does not move the dock.
  fun placeBar(coordinates: LayoutCoordinates) {
    val screen = screen ?: return
    barBounds = Rect(screen.localPositionOf(coordinates, Offset.Zero), coordinates.size.toSize())
  }

  fun placeButton(coordinates: LayoutCoordinates) {
    val bar = bar?.takeIf { it.isAttached } ?: return
    button = bar.localBoundingBoxOf(coordinates, clipBounds = false).translate(barBounds.topLeft)
  }
}

@Composable
private fun WordmarkSlot(dock: LogoDockState, scrollState: ScrollState) {
  val painter = painterResource(R.drawable.logo)
  Spacer(
    Modifier.height(WORDMARK_HEIGHT)
      .aspectRatio(painter.intrinsicSize.width / painter.intrinsicSize.height)
      .onGloballyPositioned {
        val screen = dock.screen ?: return@onGloballyPositioned
        val at = screen.localPositionOf(it, Offset.Zero)
        // Where it would be with the page at the top.
        dock.rest = Rect(at + Offset(0f, scrollState.value.toFloat()), it.size.toSize())
      }
  )
}

/**
 * The one wordmark of the home screen. The scroll position is read while placing the layer only, so
 * scrolling moves it without recomposing anything.
 */
@Composable
private fun DockingWordmark(
  dock: LogoDockState,
  scrollState: ScrollState,
  enableAnimation: Boolean,
  modifier: Modifier = Modifier,
) {
  // fade in.
  val progress =
    if (!enableAnimation) {
      1f
    } else {
      rememberDelayedAnimationProgress(
        initialDelay = 0,
        animationDurationMs =
          TITLE_FIRST_LINE_ANIMATION_DURATION + TITLE_SECOND_LINE_ANIMATION_DURATION,
        animationLabel = "title animation",
      )
    }
  val backing = MaterialTheme.colorScheme.background

  HyprWordmark(
    height = WORDMARK_HEIGHT,
    modifier =
      modifier
        .graphicsLayer {
          val rest = dock.rest
          val bar = dock.barBounds
          val button = dock.button
          if (rest.isEmpty || bar.isEmpty || button.isEmpty) {
            alpha = 0f
            return@graphicsLayer
          }
          // The room taken at the button's end of the bar is kept free at both ends.
          val taken =
            if (button.center.x < bar.center.x) button.right - bar.left else bar.right - button.left
          val place =
            logoPlacement(
              scroll = scrollState.value.toFloat(),
              rest = rest,
              dockCenter = Offset(bar.center.x, button.center.y),
              maxWidth = bar.width - 2 * (taken + 8.dp.toPx()),
              maxHeight = 2 * (bar.bottom - button.center.y) - 2 * 16.dp.toPx(),
            )
          transformOrigin = TransformOrigin(0f, 0f)
          translationX = place.left
          translationY = place.top
          scaleX = place.scale
          scaleY = place.scale
          alpha = progress
        }
        .drawBehind {
          val pad = 3.dp.toPx()
          drawRect(backing, Offset(-pad, -pad), Size(size.width + 2 * pad, size.height + 2 * pad))
        }
        .semantics { heading() },
  )
}

@Composable
private fun IntroText(enableAnimation: Boolean) {
  val litertUrl = "https://huggingface.co/litert-community"

  // Intro text animation:
  //
  // fade in + slide up.
  val progress =
    if (!enableAnimation) {
      1f
    } else {
      rememberDelayedAnimationProgress(
        initialDelay = TITLE_SECOND_LINE_ANIMATION_START,
        animationDurationMs = CONTENT_COMPOSABLES_ANIMATION_DURATION,
        animationLabel = "intro text animation",
      )
    }

  val introText = buildAnnotatedString {
    val gemma4Url = "https://ai.google.dev/gemma"
    append("${stringResource(R.string.gemma4_intro_part_1)} ")
    append(
      buildTrackableUrlAnnotatedString(
        url = litertUrl,
        linkText = stringResource(R.string.litert_community_label),
      )
    )
    append("${stringResource(R.string.gemma4_intro_part_2)} ")
    append(
      buildTrackableUrlAnnotatedString(
        url = gemma4Url,
        linkText = stringResource(R.string.gemma4_label),
      )
    )
    append(".")
  }
  Text(
    introText,
    style = MaterialTheme.typography.bodyMedium,
    modifier =
      Modifier.graphicsLayer {
        alpha = progress
        translationY = (CONTENT_COMPOSABLES_OFFSET_Y.dp * (1 - progress)).toPx()
        }
        .background(MaterialTheme.colorScheme.surface).hyprPanel(),
  )
}

@Composable
private fun FeaturedIntroText(
  @StringRes titleRes: Int,
  @StringRes descriptionRes: Int,
  @DrawableRes iconRes: Int? = R.drawable.gemma_logo,
  enableAnimation: Boolean,
) {
  // fade in + slide up.
  val progress =
    if (!enableAnimation) {
      1f
    } else {
      rememberDelayedAnimationProgress(
        initialDelay = TITLE_SECOND_LINE_ANIMATION_START,
        animationDurationMs = CONTENT_COMPOSABLES_ANIMATION_DURATION,
        animationLabel = "intro text animation",
      )
    }
  Row(
    modifier =
      Modifier.padding(top = 24.dp).graphicsLayer {
        alpha = progress
        translationY = (CONTENT_COMPOSABLES_OFFSET_Y.dp * (1 - progress)).toPx()
      },
    verticalAlignment = Alignment.CenterVertically,
    horizontalArrangement = Arrangement.spacedBy(8.dp),
  ) {
    if (iconRes != null) {
      Icon(
        ImageVector.vectorResource(iconRes),
        contentDescription = null,
        modifier = Modifier.size(24.dp),
        tint = MaterialTheme.colorScheme.primary,
      )
    }
    Text(
      text = stringResource(titleRes),
      style =
        MaterialTheme.typography.headlineSmall.copy(
          fontWeight = FontWeight.Medium,
          fontSize = 20.sp,
          lineHeight = 24.sp,
        ),
      color = MaterialTheme.colorScheme.onSurface,
      maxLines = 1,
      autoSize = TextAutoSize.StepBased(minFontSize = 14.sp, maxFontSize = 20.sp, stepSize = 1.sp),
    )
  }

  Text(
    stringResource(descriptionRes),
    style = MaterialTheme.typography.bodyMedium,
    modifier =
      Modifier.graphicsLayer {
        alpha = progress
        translationY = (CONTENT_COMPOSABLES_OFFSET_Y.dp * (1 - progress)).toPx()
      },
  )
}

@Composable
private fun CategoryTabHeader(
  sortedCategories: List<CategoryInfo>,
  selectedIndex: Int,
  enableAnimation: Boolean,
  onCategorySelected: (Int) -> Unit,
) {
  val context = LocalContext.current
  val scope = rememberCoroutineScope()
  val listState = rememberLazyListState()

  val progress =
    if (!enableAnimation) 1f
    else
      rememberDelayedAnimationProgress(
        initialDelay = TASK_LIST_ANIMATION_START,
        animationDurationMs = CONTENT_COMPOSABLES_ANIMATION_DURATION,
        animationLabel = "task card animation",
      )

  LazyRow(
    state = listState,
    modifier =
      Modifier.fillMaxWidth().padding(bottom = 32.dp).graphicsLayer {
        alpha = progress
        translationY = (CONTENT_COMPOSABLES_OFFSET_Y.dp * (1 - progress)).toPx()
      },
    horizontalArrangement = Arrangement.spacedBy(16.dp),
  ) {
    item(key = "spacer_start") { Spacer(modifier = Modifier.width(8.dp)) }
    itemsIndexed(items = sortedCategories) { index, category ->
      Row(
        modifier =
          Modifier.height(40.dp)
            .selectable(
              selected = (selectedIndex == index),
              role = Role.Tab,
              onClick = {
                onCategorySelected(index)

                // Scroll to clicked item when the item is not fully inside view.
                scope.launch {
                  val visibleItems = listState.layoutInfo.visibleItemsInfo
                  val targetItem = visibleItems.find {
                    // +1 because the first item is the item keyed at spacer_start.
                    it.index == index + 1
                  }
                  if (
                    targetItem == null ||
                      targetItem.offset < 0 ||
                      targetItem.offset + targetItem.size > listState.layoutInfo.viewportSize.width
                  ) {
                    listState.animateScrollToItem(index = index)
                  }
                }
              },
            )
            .clip(HyprShapes.control)
            .background(
              color =
                if (selectedIndex == index) MaterialTheme.customColors.tabHeaderBgColor
                else Color.Transparent
            )
            .border(1.dp, MaterialTheme.colorScheme.outline, HyprShapes.control).hyprPanel(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.Center,
      ) {
        Text(
          getCategoryLabel(context = context, category = category),
          modifier = Modifier.padding(horizontal = 16.dp),
          style = MaterialTheme.typography.labelLarge,
          color =
            if (selectedIndex == index) MaterialTheme.colorScheme.onPrimary
            else MaterialTheme.colorScheme.onSurface,
        )
      }
    }
    item(key = "spacer_end") { Spacer(modifier = Modifier.width(8.dp)) }
  }
}

@Composable
private fun TaskList(
  pagerState: PagerState,
  sortedCategories: List<CategoryInfo>,
  tasksByCategories: Map<String, List<Task>>,
  featuredDecisionLabTask: Task?,
  enableAnimation: Boolean,
  navigateToTaskScreen: (Task) -> Unit,
) {
  // Model list animation:
  //
  // 1.  Slide Up: The entire column of task cards translates upwards,
  // 2.  Fade in one by one: The task card fade in one by one. See TaskCard for details.
  val progress =
    if (!enableAnimation) {
      1f
    } else {
      rememberDelayedAnimationProgress(
        initialDelay = TASK_LIST_ANIMATION_START,
        animationDurationMs = CONTENT_COMPOSABLES_ANIMATION_DURATION,
        animationLabel = "task card animation",
      )
    }

  // Tracks when the initial animation is done.
  //
  var initialAnimationDone by remember { mutableStateOf(false) }
  LaunchedEffect(Unit) {
    // Use 5 iterations to make sure all visible task cards are animated.
    delay(((TASK_CARD_ANIMATION_DURATION + TASK_CARD_ANIMATION_DELAY_OFFSET) * 5).toLong())
    initialAnimationDone = true
  }

  val featuredTasks = buildList {
    if (featuredDecisionLabTask != null) {
      add(featuredDecisionLabTask)
    }
  }
  if (featuredTasks.isNotEmpty()) {
    Column(
      verticalArrangement = Arrangement.spacedBy(10.dp),
      modifier =
        Modifier.padding(horizontal = 24.dp).graphicsLayer {
          alpha = progress
          translationY = (CONTENT_COMPOSABLES_OFFSET_Y.dp * (1 - progress)).toPx()
        },
    ) {
      for ((index, task) in featuredTasks.withIndex()) {
        TaskCard(
          task = task,
          index = index,
          animate = !initialAnimationDone && enableAnimation,
          onClick = { navigateToTaskScreen(task) },
          modifier = Modifier.fillMaxWidth(),
          description = task.shortDescription,
        )
      }

      Text(
        text = stringResource(R.string.explore_other_use_cases),
        style =
          MaterialTheme.typography.headlineSmall.copy(
            fontWeight = FontWeight.Medium,
            fontSize = 20.sp,
            lineHeight = 24.sp,
          ),
        color = MaterialTheme.colorScheme.onSurface,
        modifier = Modifier.padding(top = 22.dp, bottom = 16.dp),
      )
    }
  }

  HorizontalPager(
    state = pagerState,
    verticalAlignment = Alignment.Top,
    contentPadding = PaddingValues(horizontal = 20.dp),
  ) { pageIndex ->
    val tasks = tasksByCategories[sortedCategories[pageIndex].id].orEmpty()
    Column(
      verticalArrangement = Arrangement.spacedBy(16.dp),
      modifier =
        Modifier.fillMaxWidth().padding(4.dp).graphicsLayer {
          translationY = (CONTENT_COMPOSABLES_OFFSET_Y.dp * (1 - progress)).toPx()
        },
    ) {
      for (i in tasks.indices step 2) {
        TaskCardRow(
          first = tasks[i],
          second = tasks.getOrNull(i + 1),
          firstIndex = i,
          animate = (pageIndex == 0 || pageIndex == 1) && !initialAnimationDone && enableAnimation,
          navigateToTaskScreen = navigateToTaskScreen,
        )
      }
    }
  }
}

/** Two square cards side by side, or one and the room for another. */
@Composable
internal fun TaskCardRow(
  first: Task,
  second: Task?,
  firstIndex: Int,
  animate: Boolean,
  navigateToTaskScreen: (Task) -> Unit,
  cardModifier: Modifier = Modifier,
) {
  Row(
    modifier = Modifier.fillMaxWidth(),
    horizontalArrangement = Arrangement.spacedBy(16.dp),
  ) {
    // First item in the row
    TaskCard(
      task = first,
      index = firstIndex,
      animate = animate,
      onClick = { navigateToTaskScreen(first) },
      modifier = cardModifier.weight(1f),
      square = true,
    )

    // Second item in the row, if it exists
    if (second != null) {
      TaskCard(
        task = second,
        index = firstIndex + 1,
        animate = animate,
        onClick = { navigateToTaskScreen(second) },
        modifier = cardModifier.weight(1f),
        square = true,
      )
    } else {
      // Add a spacer to fill the remaining space if there's only one item in the last row
      Spacer(modifier = Modifier.weight(1f))
    }
  }
}

@Composable
internal fun TaskCard(
  task: Task,
  index: Int,
  animate: Boolean,
  onClick: () -> Unit,
  modifier: Modifier = Modifier,
  description: String = "",
  square: Boolean = false,
) {
  // Observes the model count and updates the model count label with a fade-in/fade-out animation
  // whenever the count changes.
  val modelCount by remember {
    derivedStateOf {
      val trigger = task.updateTrigger.value
      if (trigger >= 0) {
        task.models.size
      } else {
        0
      }
    }
  }
  val modelCountLabel =
    pluralStringResource(R.plurals.task_card_models_count, modelCount, modelCount)
  var curModelCountLabel by remember { mutableStateOf("") }
  var modelCountLabelVisible by remember { mutableStateOf(true) }

  LaunchedEffect(modelCountLabel) {
    if (curModelCountLabel.isEmpty()) {
      curModelCountLabel = modelCountLabel
    } else {
      modelCountLabelVisible = false
      delay(TASK_COUNT_ANIMATION_DURATION.toLong())
      curModelCountLabel = modelCountLabel
      modelCountLabelVisible = true
    }
  }

  // Task card animation:
  //
  // This animation makes the task cards appear with a delayed fade-in effect. Each card will become
  // visible sequentially, starting after an initial delay and then with an additional offset for
  // subsequent cards.
  val progress =
    if (animate)
      rememberDelayedAnimationProgress(
        initialDelay = TASK_LIST_ANIMATION_START + index * TASK_CARD_ANIMATION_DELAY_OFFSET,
        animationDurationMs = TASK_CARD_ANIMATION_DURATION,
        animationLabel = "task card animation",
      )
    else 1f

  val descText = if (description.isNotEmpty()) description else task.shortDescription
  val baseCbTask = stringResource(R.string.cd_task_card, task.label, task.models.size)
  val cbTask = if (descText.isNotEmpty()) "$baseCbTask, $descText" else baseCbTask
  Card(
    modifier =
      modifier
        .clickable(onClick = onClick)
        .clip(HyprShape(24.dp))
        .graphicsLayer { alpha = progress }
        .semantics(mergeDescendants = true) {
          contentDescription = cbTask
          role = Role.Button
        }
        .tornWrap(task.id, Vinyl.colourIndex(task.id, task.index)),
    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer),
  ) {
    if (square) {
      Column(
        modifier = Modifier.fillMaxSize().padding(20.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
      ) {
        TaskIcon(task = task, width = 40.dp)
        Column() {
          Text(
            curModelCountLabel,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            style = MaterialTheme.typography.bodyMedium.copy(fontSize = 12.sp),
          )
          // Reserve two lines for the label so all grid tiles share the same height, even when a
          // long label (e.g. "Instant Media Search") wraps.
          Text(
            task.label,
            color = MaterialTheme.colorScheme.onSurface,
            style = MaterialTheme.typography.titleMedium,
            minLines = 2,
            maxLines = 2,
          )
          Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.Bottom,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
          ) {
            Text(
              task.shortDescription,
              color = MaterialTheme.colorScheme.onSurfaceVariant,
              style =
                MaterialTheme.typography.bodyMedium.copy(fontSize = 12.sp, lineHeight = 14.sp),
              minLines = 2,
              // With larger text two lines beside the arrow can be too few even at the smallest
              // size, and the card grows instead of dropping words.
              maxLines = if (LocalDensity.current.fontScale > 1f) 3 else 2,
              autoSize =
                TextAutoSize.StepBased(minFontSize = 8.sp, maxFontSize = 12.sp, stepSize = 1.sp),
              modifier = Modifier.weight(1f),
            )
            CardArrow()
          }
        }
      }
    } else {
      Row(
        modifier = Modifier.fillMaxSize().padding(horizontal = 24.dp, vertical = 20.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
      ) {
        // Icon.
        TaskIcon(task = task, width = 40.dp)

        // Title and description.
        Column(modifier = Modifier.weight(1f).padding(start = 16.dp)) {
          Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
          ) {
            Text(
              task.label,
              color = MaterialTheme.colorScheme.onSurface,
              style = MaterialTheme.typography.titleMedium,
            )
            if (task.newFeature) {
              Box(
                modifier =
                  Modifier.offset(y = (-6).dp, x = 6.dp)
                    .clip(HyprShape(8.dp))
                    .background(MaterialTheme.customColors.newFeatureContainerColor).hyprPanel()
                    .padding(horizontal = 12.dp)
                    .height(26.dp),
                contentAlignment = Alignment.Center,
              ) {
                Text(
                  stringResource(R.string.new_badge),
                  color = MaterialTheme.customColors.newFeatureTextColor,
                  style = MaterialTheme.typography.labelLarge,
                )
              }
            }
          }
          Text(
            description,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            style = MaterialTheme.typography.bodyMedium.copy(fontSize = 12.sp, lineHeight = 15.sp),
          )
        }
      }
    }
  }
}

private fun getCategoryLabel(context: Context, category: CategoryInfo): String {
  val stringRes = category.labelStringRes
  val label = category.label
  if (stringRes != null) {
    return context.getString(stringRes)
  } else if (label != null) {
    return label
  }
  return context.getString(R.string.category_unlabeled)
}
