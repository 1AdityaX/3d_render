package com.roomsplat.capture.ui

import android.Manifest
import android.content.pm.ActivityInfo
import android.content.pm.PackageManager
import android.opengl.GLSurfaceView
import android.view.WindowManager
import androidx.activity.compose.BackHandler
import androidx.activity.compose.LocalActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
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
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.rotate
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.roomsplat.capture.ArCapture
import com.roomsplat.capture.CaptureUi
import com.roomsplat.capture.MIN_FRAMES
import com.roomsplat.capture.Recording
import com.roomsplat.capture.SECTORS
import com.roomsplat.capture.ScanStore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@Composable
fun CaptureScreen(store: ScanStore, onClose: () -> Unit, onSaved: (String) -> Unit) {
    val context = LocalContext.current
    CaptureWindow()
    var permitted by remember {
        mutableStateOf(ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED)
    }
    val ask = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { permitted = it }
    LaunchedEffect(Unit) { if (!permitted) ask.launch(Manifest.permission.CAMERA) }
    if (permitted) {
        Scanner(store, onClose, onSaved)
    } else {
        BackHandler(onBack = onClose)
        Message(
            "Room Scan needs the camera to photograph the room.",
            action = "Allow camera" to { ask.launch(Manifest.permission.CAMERA) },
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
            ui.frames < MIN_FRAMES -> asking = true
            else -> capture.stop()?.let(::save)
        }
    }

    fun onCloseTapped() = if (ui.recording && ui.frames > 0) asking = true else {
        capture.stop()?.let(::discard)
        onClose()
    }

    BackHandler { onCloseTapped() }

    Box(Modifier.fillMaxSize().background(Color.Black)) {
        AndroidView({ glView }, Modifier.fillMaxSize())
        ShutterFlash(ui.shots)

        Box(Modifier.fillMaxSize().safeDrawingPadding().padding(16.dp)) {
            RoundIcon(Modifier.align(Alignment.TopStart), ::onCloseTapped) {
                Icon(Icons.Filled.Close, "Close", tint = Color.White)
            }
            Column(Modifier.align(Alignment.TopCenter), horizontalAlignment = Alignment.CenterHorizontally) {
                StatusChips(ui)
                Spacer(Modifier.height(10.dp))
                HintPill(ui.hint, ui.warn)
            }
            Column(
                Modifier.align(Alignment.CenterEnd),
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                ShutterButton(ui.recording, enabled = ui.running && ui.tracking || ui.recording, onClick = ::onShutter)
                Spacer(Modifier.height(8.dp))
                Text(if (ui.recording) "Stop" else "Record", color = Color.White, fontSize = 13.sp, fontWeight = FontWeight.Medium)
            }
            Column(Modifier.align(Alignment.BottomStart), horizontalAlignment = Alignment.CenterHorizontally) {
                CoverageRing(ui)
                Spacer(Modifier.height(6.dp))
                Text("Coverage", color = Color.White.copy(alpha = 0.8f), fontSize = 12.sp)
            }
        }

        ui.error?.let { Message(it, action = null, onClose = onClose) }
        if (saving) Saving()
    }

    if (asking) {
        val few = ui.frames < MIN_FRAMES
        AlertDialog(
            onDismissRequest = { asking = false },
            title = { Text(if (few) "Only ${ui.frames} photos" else "Finish this scan?") },
            text = {
                Text(
                    if (few) "The 3D tour needs at least $MIN_FRAMES. Keep walking along the walls, or save it anyway."
                    else "Save the ${ui.frames} photos taken so far, or throw them away."
                )
            },
            confirmButton = {
                TextButton({ asking = false; capture.stop()?.let(::save) }) { Text("Save") }
            },
            dismissButton = {
                Row {
                    TextButton({ asking = false; capture.stop()?.let(::discard); onClose() }) { Text("Discard") }
                    TextButton({ asking = false }) { Text("Keep scanning") }
                }
            },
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

@Composable
private fun StatusChips(ui: CaptureUi) {
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
        if (ui.recording) {
            Chip {
                Box(Modifier.size(8.dp).clip(CircleShape).background(RecordRed))
                Spacer(Modifier.width(6.dp))
                Text("%d:%02d".format(ui.seconds / 60, ui.seconds % 60), color = Color.White, fontSize = 13.sp)
            }
            val enough by animateColorAsState(if (ui.frames >= MIN_FRAMES) Mint else Color.White, label = "count")
            Chip { Text("${ui.frames} photos", color = enough, fontSize = 13.sp, fontWeight = FontWeight.SemiBold) }
            Chip { Text("%.1f m".format(ui.pathMetres), color = Color.White, fontSize = 13.sp) }
        }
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
private fun HintPill(text: String, warn: Boolean) {
    val bg by animateColorAsState(if (warn) Amber.copy(alpha = 0.92f) else Color.Black.copy(alpha = 0.55f), label = "hint")
    Text(
        text,
        color = if (warn) Color.Black else Color.White,
        fontSize = 15.sp,
        fontWeight = FontWeight.Medium,
        textAlign = TextAlign.Center,
        modifier = Modifier.clip(RoundedCornerShape(16.dp)).background(bg).padding(horizontal = 18.dp, vertical = 10.dp),
    )
}

@Composable
private fun ShutterButton(recording: Boolean, enabled: Boolean, onClick: () -> Unit) {
    val inner by animateDpAsState(if (recording) 28.dp else 58.dp, label = "shutter")
    val corner by animateDpAsState(if (recording) 8.dp else 29.dp, label = "corner")
    Box(
        Modifier.size(76.dp).clip(CircleShape).border(4.dp, Color.White.copy(alpha = if (enabled) 1f else 0.4f), CircleShape)
            .clickable(enabled = enabled, onClick = onClick),
        contentAlignment = Alignment.Center,
    ) {
        Box(Modifier.size(inner).clip(RoundedCornerShape(corner)).background(RecordRed.copy(alpha = if (enabled) 1f else 0.4f)))
    }
}

/** Which directions have been photographed: outer ring at eye level, inner ring looking down; the dot is where the phone faces. */
@Composable
private fun CoverageRing(ui: CaptureUi) {
    val empty = Color.White.copy(alpha = 0.18f)
    Box(Modifier.size(92.dp).clip(CircleShape).background(Color.Black.copy(alpha = 0.45f)), contentAlignment = Alignment.Center) {
        Canvas(Modifier.size(80.dp)) {
            val step = 360f / SECTORS
            fun ring(filled: List<Boolean>, inset: Float, width: Float) {
                val box = Size(size.width - 2 * inset, size.height - 2 * inset)
                filled.forEachIndexed { i, on ->
                    drawArc(
                        if (on) Mint else empty, startAngle = -90f + i * step + 1.5f, sweepAngle = step - 3f, useCenter = false,
                        topLeft = Offset(inset, inset), size = box, style = Stroke(width),
                    )
                }
            }
            ring(ui.level, 4.dp.toPx(), 7.dp.toPx())
            ring(ui.low, 15.dp.toPx(), 5.dp.toPx())
            rotate(ui.heading * step + step / 2) {
                drawCircle(Color.White, 3.dp.toPx(), Offset(center.x, 4.dp.toPx()))
            }
        }
        Text("${ui.level.count { it } * 100 / SECTORS}%", color = Color.White, fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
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
private fun RoundIcon(modifier: Modifier, onClick: () -> Unit, icon: @Composable () -> Unit) {
    IconButton(onClick, modifier.clip(CircleShape).background(Color.Black.copy(alpha = 0.45f))) { icon() }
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
    Box(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background).safeDrawingPadding(), contentAlignment = Alignment.Center) {
        Column(Modifier.padding(32.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            Text(text, style = MaterialTheme.typography.titleMedium, textAlign = TextAlign.Center)
            Spacer(Modifier.height(24.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                TextButton(onClose) { Text("Back") }
                action?.let { (label, run) -> Button(run) { Text(label) } }
            }
        }
    }
}
