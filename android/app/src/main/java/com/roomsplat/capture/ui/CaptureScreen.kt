package com.roomsplat.capture.ui

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.ActivityInfo
import android.content.pm.PackageManager
import android.net.Uri
import android.opengl.GLSurfaceView
import android.os.Build
import android.provider.Settings
import android.view.HapticFeedbackConstants
import android.view.WindowManager
import androidx.activity.compose.BackHandler
import androidx.activity.compose.LocalActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.compose.ui.window.DialogProperties
import androidx.core.content.ContextCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LifecycleResumeEffect
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.roomsplat.capture.ArCapture
import com.roomsplat.capture.CaptureUi
import com.roomsplat.capture.Grade
import com.roomsplat.capture.MAX_FRAMES
import com.roomsplat.capture.ROUND_1_SECTORS
import com.roomsplat.capture.ROUND_2_SECTORS
import com.roomsplat.capture.Recording
import com.roomsplat.capture.ScanStats
import com.roomsplat.capture.ScanStore
import com.roomsplat.capture.Stage
import com.roomsplat.capture.assess
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

private fun cameraAllowed(context: Context) =
    ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

@Composable
fun CaptureScreen(store: ScanStore, onClose: () -> Unit, onSaved: (String) -> Unit) {
    val activity = LocalActivity.current!!
    CaptureWindow()
    var allowed by remember { mutableStateOf(cameraAllowed(activity)) }
    var viaSettings by remember { mutableStateOf(false) }
    val ask = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {
        allowed = it
        // after "don't ask again" Android no longer shows its dialog; only the system settings can allow the camera
        viaSettings = !it && !activity.shouldShowRequestPermissionRationale(Manifest.permission.CAMERA)
    }
    LaunchedEffect(Unit) { if (!allowed) ask.launch(Manifest.permission.CAMERA) }
    LifecycleResumeEffect(Unit) {       // the permission may have been given in the system settings meanwhile
        allowed = cameraAllowed(activity)
        onPauseOrDispose { }
    }
    if (allowed) {
        Scanner(store, onClose, onSaved)
    } else {
        BackHandler(onBack = onClose)
        Message(
            "Room Scan needs the camera to photograph the room.",
            action = if (viaSettings) {
                "Open settings" to {
                    activity.startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.fromParts("package", activity.packageName, null)))
                }
            } else {
                "Allow camera" to { ask.launch(Manifest.permission.CAMERA) }
            },
            onClose = onClose,
        )
    }
}

@Composable
private fun Scanner(store: ScanStore, onClose: () -> Unit, onSaved: (String) -> Unit) {
    val activity = LocalActivity.current!!
    val capture = remember { ArCapture(activity) }
    val glView = remember {
        GLSurfaceView(activity).apply {
            preserveEGLContextOnPause = true
            setEGLContextClientVersion(2)
            setEGLConfigChooser(8, 8, 8, 8, 16, 0)
            setRenderer(capture)
            renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
        }
    }
    val ui by capture.ui.collectAsStateWithLifecycle()
    var saving by remember { mutableStateOf(false) }
    var asking by remember { mutableStateOf(false) }
    var guide by remember { mutableStateOf(false) }
    val saved by rememberUpdatedState(onSaved)

    fun save(r: Recording) {
        saving = true
        store.scope.launch {
            val ok = withContext(Dispatchers.IO) { r.save(store.nextName()) }
            store.refresh()
            saving = false
            if (ok) saved(r.dir.name)
        }
    }

    fun discard(r: Recording) {
        store.scope.launch(Dispatchers.IO) { r.discard() }
    }

    val lifecycle = LocalLifecycleOwner.current.lifecycle
    DisposableEffect(lifecycle) {
        val observer = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_RESUME -> {
                    capture.resume()
                    glView.onResume()
                }
                Lifecycle.Event.ON_PAUSE -> {
                    glView.onPause()
                    capture.pause()
                    capture.stop()?.let(::save)      // leaving the app mid-scan keeps what was taken
                }
                else -> Unit
            }
        }
        lifecycle.addObserver(observer)
        onDispose {
            lifecycle.removeObserver(observer)
            glView.onPause()
            capture.pause()
            capture.stop()?.let(::save)
            capture.close()
        }
    }

    fun onShutter() {
        when {
            !ui.recording -> capture.start(store.newScanDir())
            assess(ui.stats).grade == Grade.GOOD -> capture.stop()?.let(::save)
            else -> asking = true
        }
    }

    fun onCloseTapped() = if (ui.recording && ui.stats.frames > 0) asking = true else {
        capture.stop()?.let(::discard)
        onClose()
    }

    BackHandler { onCloseTapped() }
    Haptics(ui)

    Box(Modifier.fillMaxSize().background(Color.Black)) {
        AndroidView({ glView }, Modifier.fillMaxSize())
        ShutterFlash(ui.stats.frames)

        Box(Modifier.fillMaxSize().safeDrawingPadding().padding(16.dp)) {
            RoundButton(Modifier.align(Alignment.TopStart), ::onCloseTapped) { Icon(Icons.Filled.Close, "Close", tint = Color.White) }
            if (ui.recording) {
                Steps(ui, Modifier.align(Alignment.TopCenter))
                Column(Modifier.align(Alignment.BottomStart), horizontalAlignment = Alignment.CenterHorizontally) {
                    MiniMap(ui.level, ui.low, ui.spots, ui.x, ui.z, ui.heading, Modifier.size(148.dp))
                    Spacer(Modifier.height(6.dp))
                    Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        Legend(Mint, "Round 1")
                        Legend(Lilac, "Round 2")
                    }
                }
                Row(Modifier.align(Alignment.BottomCenter), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Chip {
                        Box(Modifier.size(8.dp).clip(CircleShape).background(RecordRed))
                        Spacer(Modifier.width(6.dp))
                        Text("%d:%02d".format(ui.seconds / 60, ui.seconds % 60), color = Color.White, fontSize = 13.sp)
                    }
                    Chip { Text("${ui.stats.frames} photos", color = Color.White, fontSize = 13.sp, fontWeight = FontWeight.SemiBold) }
                }
            } else {
                RoundButton(Modifier.align(Alignment.TopEnd), { guide = true }) {
                    Text("?", color = Color.White, fontSize = 20.sp, fontWeight = FontWeight.Bold)
                }
                GetReady(ui, Modifier.align(Alignment.Center))
            }
            val done = ui.recording && ui.stats.stage == Stage.DONE
            Column(Modifier.align(Alignment.CenterEnd).width(84.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                ShutterButton(ui.recording, done, enabled = ui.recording || ui.running && ui.tracking && ui.sideways, onClick = ::onShutter)
                Spacer(Modifier.height(8.dp))
                Text(
                    if (ui.recording) "Finish" else "Start",
                    color = if (done) Mint else Color.White, fontSize = 14.sp, fontWeight = FontWeight.SemiBold,
                )
            }
        }

        if (guide) GuideScreen("Back to the camera", onDone = { guide = false }, onClose = { guide = false })
        ui.error?.let { Message(it, action = null, onClose = onClose) }
        if (saving) Saving()
    }

    if (asking) {
        StopDialog(
            ui.stats,
            onKeep = { asking = false },
            onFinish = { asking = false; capture.stop()?.let(::save) },
            onDiscard = { asking = false; capture.stop()?.let(::discard); onClose() },
        )
    }
}

/** Landscape, full screen and screen kept on while scanning; put back on the way out. */
@Composable
private fun CaptureWindow() {
    val activity = LocalActivity.current ?: return
    DisposableEffect(activity) {
        val window = activity.window
        val bars = WindowCompat.getInsetsController(window, window.decorView)
        activity.requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_LANDSCAPE
        bars.systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        bars.hide(WindowInsetsCompat.Type.systemBars())
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        onDispose {
            activity.requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED
            bars.show(WindowInsetsCompat.Type.systemBars())
            window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }
    }
}

/** A light tick for every photo, a firm buzz when something needs attention, a double tap when a round is done. */
@Composable
private fun Haptics(ui: CaptureUi) {
    val view = LocalView.current
    LaunchedEffect(ui.stats.frames) {
        if (ui.recording && ui.stats.frames > 0) view.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
    }
    LaunchedEffect(ui.prompt) {
        if (ui.prompt != null) {
            view.performHapticFeedback(if (Build.VERSION.SDK_INT >= 30) HapticFeedbackConstants.REJECT else HapticFeedbackConstants.LONG_PRESS)
        }
    }
    LaunchedEffect(ui.stats.stage) {
        if (ui.recording && ui.stats.stage != Stage.ROUND_1) {
            view.performHapticFeedback(if (Build.VERSION.SDK_INT >= 30) HapticFeedbackConstants.CONFIRM else HapticFeedbackConstants.LONG_PRESS)
        }
    }
}

/** Before recording: what has to be right first, and how to begin. */
@Composable
private fun GetReady(ui: CaptureUi, modifier: Modifier) {
    Column(
        modifier.widthIn(max = 400.dp).clip(RoundedCornerShape(24.dp)).background(Color.Black.copy(alpha = 0.62f)).padding(20.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Text("Get ready", color = Color.White, fontSize = 22.sp, fontWeight = FontWeight.SemiBold)
        Ready(ui.tracking, "The camera has found the room", "Move the phone slowly from side to side", busy = true)
        Ready(ui.bright, "Enough light", "Too dark: turn on the lights")
        Ready(ui.sideways, "Phone held sideways", "Turn the phone sideways")
        Text(
            "Stand near a wall, facing into the room. Tap Start, then step sideways along the walls.",
            color = Color.White.copy(alpha = 0.8f), fontSize = 14.sp,
        )
    }
}

@Composable
private fun Ready(ok: Boolean, good: String, bad: String, busy: Boolean = false) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.size(24.dp), contentAlignment = Alignment.Center) {
            when {
                ok -> Icon(Icons.Filled.CheckCircle, null, tint = Mint)
                busy -> CircularProgressIndicator(Modifier.size(18.dp), color = Color.White, strokeWidth = 2.dp)
                else -> Icon(Icons.Filled.Warning, null, tint = Amber)
            }
        }
        Spacer(Modifier.width(10.dp))
        Text(if (ok) good else bad, color = if (ok || busy) Color.White else Amber, fontSize = 16.sp)
    }
}

/** While recording: which round this is, what to do, and how far along it is. A problem takes over the same spot. */
@Composable
private fun Steps(ui: CaptureUi, modifier: Modifier) {
    Column(modifier.widthIn(max = 430.dp), horizontalAlignment = Alignment.CenterHorizontally) {
        AnimatedContent(ui.prompt to ui.stats.stage, transitionSpec = { fadeIn(tween(150)) togetherWith fadeOut(tween(150)) }, label = "step") { (problem, round) ->
            val (label, title, detail) = when {
                problem != null -> Triple("", problem.title, problem.detail)
                ui.stats.frames >= MAX_FRAMES -> Triple("", "Photo limit reached", "Tap Finish")
                round == Stage.ROUND_1 -> Triple("ROUND 1 OF 2 · EYE LEVEL", "Step sideways along the walls", "Face into the room and go all the way round")
                round == Stage.ROUND_2 -> Triple("ROUND 2 OF 2 · LOWER", "Go round again, tilted down", "Hold the phone at chest height so the floor is in view")
                else -> Triple("BOTH ROUNDS DONE", "The scan looks good", "Tap Finish, or keep going for more detail")
            }
            val warn = problem != null
            Column(
                Modifier.clip(RoundedCornerShape(20.dp))
                    .background(if (warn) Amber.copy(alpha = 0.95f) else Color.Black.copy(alpha = 0.6f))
                    .padding(horizontal = 20.dp, vertical = 10.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                if (label.isNotEmpty()) {
                    Text(label, color = if (round == Stage.DONE) Mint else Color.White.copy(alpha = 0.7f), fontSize = 11.sp, fontWeight = FontWeight.Bold, letterSpacing = 1.sp)
                }
                Text(title, color = if (warn) Color.Black else Color.White, fontSize = 22.sp, fontWeight = FontWeight.SemiBold, textAlign = TextAlign.Center)
                Text(detail, color = if (warn) Color.Black.copy(alpha = 0.8f) else Color.White.copy(alpha = 0.8f), fontSize = 14.sp, textAlign = TextAlign.Center)
            }
        }
        Spacer(Modifier.height(8.dp))
        Row(Modifier.width(240.dp), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            RoundBar(ui.stats.level / ROUND_1_SECTORS.toFloat(), Mint, Modifier.weight(1f))
            RoundBar(ui.stats.low / ROUND_2_SECTORS.toFloat(), Lilac, Modifier.weight(1f))
        }
    }
}

@Composable
private fun RoundBar(share: Float, colour: Color, modifier: Modifier) {
    val shown by animateFloatAsState(share.coerceIn(0f, 1f), label = "round")
    Box(modifier.height(6.dp).clip(CircleShape).background(Color.Black.copy(alpha = 0.5f))) {
        Box(Modifier.fillMaxHeight().fillMaxWidth(shown).clip(CircleShape).background(colour))
    }
}

@Composable
private fun Legend(colour: Color, text: String) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.size(8.dp).clip(CircleShape).background(colour))
        Spacer(Modifier.width(4.dp))
        Text(text, color = Color.White, fontSize = 11.sp)
    }
}

@Composable
private fun Chip(content: @Composable () -> Unit) {
    Row(
        Modifier.clip(RoundedCornerShape(50)).background(Color.Black.copy(alpha = 0.45f)).padding(horizontal = 12.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) { content() }
}

@Composable
private fun ShutterButton(recording: Boolean, done: Boolean, enabled: Boolean, onClick: () -> Unit) {
    val inner by animateDpAsState(if (recording) 28.dp else 58.dp, label = "shutter")
    val corner by animateDpAsState(if (recording) 8.dp else 29.dp, label = "corner")
    val ring by animateColorAsState(if (done) Mint else Color.White.copy(alpha = if (enabled) 1f else 0.4f), label = "ring")
    Box(
        Modifier.size(76.dp).clip(CircleShape).border(4.dp, ring, CircleShape).clickable(enabled = enabled, onClick = onClick),
        contentAlignment = Alignment.Center,
    ) {
        Box(Modifier.size(inner).clip(RoundedCornerShape(corner)).background(RecordRed.copy(alpha = if (enabled) 1f else 0.4f)))
    }
}

/** Stopping a scan that is not good yet: says what is wrong and how to put it right before letting go. */
@Composable
private fun StopDialog(stats: ScanStats, onKeep: () -> Unit, onFinish: () -> Unit, onDiscard: () -> Unit) {
    val verdict = assess(stats)
    AlertDialog(
        onDismissRequest = onKeep,
        // the screen is sideways here: a wide dialog keeps the reasons readable without scrolling
        modifier = Modifier.width(560.dp),
        properties = DialogProperties(usePlatformDefaultWidth = false),
        title = {
            Text(
                when (verdict.grade) {
                    Grade.REDO -> "This scan will not work yet"
                    Grade.USABLE -> "This scan could be better"
                    Grade.GOOD -> "Finish this scan?"
                },
            )
        },
        text = {
            Column(Modifier.heightIn(max = 190.dp).verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                if (verdict.issues.isEmpty()) Text("Save the ${stats.frames} photos taken so far, or throw them away.")
                verdict.issues.forEach { IssueText(it.title, it.fix) }
            }
        },
        confirmButton = { Button(onKeep) { Text("Keep scanning") } },
        dismissButton = {
            Row {
                TextButton(onDiscard) { Text("Discard", color = MaterialTheme.colorScheme.error) }
                if (stats.frames > 0) TextButton(onFinish) { Text(if (verdict.grade == Grade.GOOD) "Finish" else "Finish anyway") }
            }
        },
    )
}

@Composable
fun IssueText(title: String, fix: String) {
    Column {
        Text(title, style = MaterialTheme.typography.bodyLarge, fontWeight = FontWeight.SemiBold, color = MaterialTheme.colorScheme.onSurface)
        Text(fix, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

@Composable
private fun ShutterFlash(shots: Int) {
    val alpha = remember { Animatable(0f) }
    LaunchedEffect(shots) {
        if (shots == 0) return@LaunchedEffect
        alpha.snapTo(0.18f)
        alpha.animateTo(0f, tween(180))
    }
    Box(Modifier.fillMaxSize().background(Color.White.copy(alpha = alpha.value)))
}

@Composable
private fun RoundButton(modifier: Modifier, onClick: () -> Unit, content: @Composable () -> Unit) {
    Box(
        modifier.size(48.dp).clip(CircleShape).background(Color.Black.copy(alpha = 0.45f)).clickable(onClick = onClick),
        contentAlignment = Alignment.Center,
    ) { content() }
}

@Composable
private fun Saving() {
    Box(Modifier.fillMaxSize().background(Color.Black.copy(alpha = 0.7f)), contentAlignment = Alignment.Center) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            CircularProgressIndicator(color = Violet)
            Spacer(Modifier.height(16.dp))
            Text("Saving photos…", color = Color.White)
        }
    }
}

@Composable
private fun Message(text: String, action: Pair<String, () -> Unit>?, onClose: () -> Unit) {
    Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
        Column(Modifier.safeDrawingPadding().padding(32.dp), Arrangement.Center, Alignment.CenterHorizontally) {
            Text(text, style = MaterialTheme.typography.titleMedium, textAlign = TextAlign.Center)
            Spacer(Modifier.height(24.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                TextButton(onClose) { Text("Back") }
                action?.let { (label, run) -> Button(run) { Text(label) } }
            }
        }
    }
}
