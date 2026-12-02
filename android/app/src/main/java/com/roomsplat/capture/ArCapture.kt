package com.roomsplat.capture

import android.app.Activity
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.media.Image
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import androidx.core.content.ContextCompat
import com.google.ar.core.ArCoreApk
import com.google.ar.core.Camera
import com.google.ar.core.CameraConfig
import com.google.ar.core.CameraConfigFilter
import com.google.ar.core.Config
import com.google.ar.core.Frame
import com.google.ar.core.Pose
import com.google.ar.core.Session
import com.google.ar.core.TrackingFailureReason
import com.google.ar.core.TrackingState
import com.google.ar.core.exceptions.CameraNotAvailableException
import com.google.ar.core.exceptions.NotYetAvailableException
import com.google.ar.core.exceptions.UnavailableApkTooOldException
import com.google.ar.core.exceptions.UnavailableArcoreNotInstalledException
import com.google.ar.core.exceptions.UnavailableDeviceNotCompatibleException
import com.google.ar.core.exceptions.UnavailableException
import com.google.ar.core.exceptions.UnavailableSdkTooOldException
import com.google.ar.core.exceptions.UnavailableUserDeclinedInstallationException
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.EnumSet
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.min
import kotlin.math.sqrt

const val SECTORS = 24                 // headings around the room, 15 degrees each
private const val MIN_STEP_M = 0.10f   // a new photo after moving this far ...
private const val MIN_TURN_DEG = 10f   // ... or turning this much
private const val MAX_TURN_SPEED = 40f // degrees per second; faster than this smears the photo
private const val MAX_MOVE_SPEED = 0.5f
private const val MAX_FRAMES = 400
const val MIN_FRAMES = 20              // the notebook needs at least this many

data class CaptureUi(
    val running: Boolean = false,     // the camera is on
    val tracking: Boolean = false,
    val error: String? = null,
    val recording: Boolean = false,
    val frames: Int = 0,
    val seconds: Int = 0,
    val pathMetres: Float = 0f,
    val level: List<Boolean> = List(SECTORS) { false },
    val low: List<Boolean> = List(SECTORS) { false },
    val heading: Int = 0,             // sector the phone faces now
    val hint: String = "Starting camera…",
    val warn: Boolean = false,
    val shots: Int = 0,               // goes up by one per photo, for the shutter flash
)

/** One photo: its file and the camera pose (column-major 4x4, camera to world, OpenGL axes, metres). */
private class Keyframe(val file: String, val pose: FloatArray, val timestampNs: Long, val sharpness: Float)

/** The plain bytes of a YUV_420_888 camera image, copied so the image can be handed back to ARCore at once. */
private class RawYuv(image: Image) {
    val w = image.width
    val h = image.height
    private val y = image.planes[0].let { bytes(it) }
    private val yRow = image.planes[0].rowStride
    private val u = bytes(image.planes[1])
    private val v = bytes(image.planes[2])
    private val uvRow = image.planes[1].rowStride
    private val uvStep = image.planes[1].pixelStride

    private fun bytes(p: Image.Plane) = ByteArray(p.buffer.remaining()).also { p.buffer.duplicate().get(it) }

    fun writeJpeg(file: File, quality: Int) {
        val nv21 = ByteArray(w * h * 3 / 2)
        for (row in 0 until h) System.arraycopy(y, row * yRow, nv21, row * w, w)
        var o = w * h
        for (row in 0 until h / 2) {
            var i = row * uvRow
            repeat(w / 2) {
                nv21[o++] = v[i]
                nv21[o++] = u[i]
                i += uvStep
            }
        }
        file.outputStream().use { YuvImage(nv21, ImageFormat.NV21, w, h, null).compressToJpeg(Rect(0, 0, w, h), quality, it) }
    }
}

/** A scan in progress. Fields are touched only while holding ArCapture's lock, until stop() hands it over. */
class Recording internal constructor(val dir: File) {
    private val writer = Executors.newSingleThreadExecutor()
    private val pending = AtomicInteger()
    private val frames = ArrayList<Keyframe>()
    private var intrinsics: FloatArray? = null       // fx, fy, cx, cy in pixels
    private var size = IntArray(2)
    private val level = BooleanArray(SECTORS)
    private val low = BooleanArray(SECTORS)
    private val recentSharpness = ArrayDeque<Float>()
    private var waited = 0
    private var lastPose: Pose? = null
    private var startNs = 0L
    private var nowNs = 0L
    private var path = 0f
    private var shots = 0

    internal val frameCount get() = frames.size
    internal val seconds get() = if (startNs == 0L) 0 else ((nowNs - startNs) / 1_000_000_000L).toInt()

    internal fun tick(timestampNs: Long) {
        if (startNs == 0L) startNs = timestampNs
        nowNs = timestampNs
    }

    internal fun isDue(pose: Pose): Boolean {
        val last = lastPose ?: return true
        return frames.size < MAX_FRAMES && (distance(last, pose) >= MIN_STEP_M || angleDeg(last, pose) >= MIN_TURN_DEG)
    }

    /** Keep this frame if it is about as sharp as the recent ones. Returns its brightness (0..255), or null if no image. */
    internal fun offer(frame: Frame, camera: Camera): Float? {
        val image = try {
            frame.acquireCameraImage()
        } catch (e: NotYetAvailableException) {
            return null
        }
        image.use {
            val (sharpness, brightness) = measure(it)
            val median = recentSharpness.sorted().let { s -> if (s.isEmpty()) 0f else s[s.size / 2] }
            val sharpEnough = recentSharpness.size < 5 || sharpness >= 0.65f * median ||
                (waited >= 20 && sharpness >= 0.4f * median)   // after ~20 soft frames, settle for a softer one
            recentSharpness.addLast(sharpness)
            if (recentSharpness.size > 30) recentSharpness.removeFirst()
            if (!sharpEnough || pending.get() >= 3) {           // soft, or the writer is behind: try the next frame
                waited++
                return brightness
            }
            waited = 0
            if (intrinsics == null) {
                val k = camera.imageIntrinsics
                intrinsics = floatArrayOf(k.focalLength[0], k.focalLength[1], k.principalPoint[0], k.principalPoint[1])
                size = k.imageDimensions
            }
            val pose = camera.pose
            val name = "%05d.jpg".format(frames.size + 1)
            frames += Keyframe(name, FloatArray(16).also { m -> pose.toMatrix(m, 0) }, frame.timestamp, sharpness)
            val raw = RawYuv(it)
            pending.incrementAndGet()
            writer.execute {
                try {
                    raw.writeJpeg(File(dir, "images/$name"), 92)
                } finally {
                    pending.decrementAndGet()
                }
            }
            lastPose?.let { last -> path += distance(last, pose) }
            lastPose = pose
            val f = forward(pose)
            when {
                f[1] < -0.3f -> low[sectorOf(f)] = true        // looking down by more than ~17 degrees
                f[1] < 0.5f -> level[sectorOf(f)] = true       // ceiling shots count for neither ring
            }
            shots++
            return brightness
        }
    }

    internal fun ui(base: CaptureUi) = base.copy(
        recording = true, frames = frames.size, seconds = seconds, pathMetres = path,
        level = level.toList(), low = low.toList(), shots = shots,
    )

    internal fun hint(): Pair<String, Boolean>? {
        val levelShare = level.count { it } / SECTORS.toFloat()
        val lowShare = low.count { it } / SECTORS.toFloat()
        return when {
            frames.size >= MAX_FRAMES -> "Photo limit reached — tap stop" to false
            frames.size >= 12 && path < 0.5f ->
                "Walk sideways along the walls — turning on the spot gives no depth" to true
            levelShare >= 0.75f && lowShare < 0.3f -> "Now go round again, lower, tilting down" to false
            levelShare >= 0.9f && lowShare >= 0.6f && frames.size >= MIN_FRAMES -> "Good coverage — tap stop when done" to false
            else -> null
        }
    }

    /** Throws the scan away. Blocks until the writer has stopped; call off the main thread. */
    internal fun discard() {
        writer.shutdownNow()
        writer.awaitTermination(10, TimeUnit.SECONDS)
        dir.deleteRecursively()
    }

    /** Waits for the photos to be written, then saves the poses and summary. False if nothing usable was taken. */
    internal fun save(name: String): Boolean {
        writer.shutdown()
        writer.awaitTermination(2, TimeUnit.MINUTES)
        val kept = frames.filter { File(dir, "images/${it.file}").length() > 0 }
        val k = intrinsics
        if (kept.isEmpty() || k == null) {
            dir.deleteRecursively()
            return false
        }
        // Nerfstudio's transforms.json layout: camera to world, OpenGL axes (x right, y up, z back), world y is up.
        val transforms = JSONObject()
            .put("camera_model", "OPENCV")
            .put("fl_x", k[0]).put("fl_y", k[1]).put("cx", k[2]).put("cy", k[3])
            .put("w", size[0]).put("h", size[1])
            .put("source", "ARCore")
            .put("units", "metres")
            .put("frames", JSONArray(kept.map { kf ->
                val m = kf.pose
                JSONObject()
                    .put("file_path", "images/${kf.file}")
                    .put("transform_matrix", JSONArray((0 until 4).map { r -> JSONArray((0 until 4).map { c -> m[c * 4 + r] }) }))
                    .put("timestamp_ns", kf.timestampNs)
                    .put("sharpness", kf.sharpness)
            }))
        File(dir, "transforms.json").writeText(transforms.toString(2))
        val meta = JSONObject()
            .put("name", name)
            .put("created_ms", System.currentTimeMillis())
            .put("frames", kept.size)
            .put("seconds", seconds)
            .put("path_m", path)
            .put("coverage", level.count { it } / SECTORS.toFloat())
            .put("low_coverage", low.count { it } / SECTORS.toFloat())
            .put("thumb", kept[kept.size / 3].file)
        File(dir, "meta.json").writeText(meta.toString(2))
        return true
    }
}

class ArCapture(private val activity: Activity) : GLSurfaceView.Renderer {
    private val _ui = MutableStateFlow(CaptureUi())
    val ui: StateFlow<CaptureUi> = _ui

    private var session: Session? = null
    private var installRequested = false
    @Volatile private var resumed = false
    @Volatile private var textureBound = false
    @Volatile private var geometryDirty = true
    private var viewW = 0
    private var viewH = 0

    private val background = BackgroundRenderer()
    private val dots = DotRenderer()
    private val proj = FloatArray(16)
    private val view = FloatArray(16)
    private val mvp = FloatArray(16)

    private var prevPose: Pose? = null
    private var prevTimeNs = 0L
    private var tooFastUntilNs = 0L
    private var brightness = 128f
    private var frameNo = 0L

    private val lock = Any()
    private var recording: Recording? = null
    private val trail = DotList(512)

    /** Starts or resumes ARCore. Call from onResume, with the camera permission granted. */
    fun resume() {
        try {
            val s = session ?: run {
                if (ArCoreApk.getInstance().requestInstall(activity, !installRequested) ==
                    ArCoreApk.InstallStatus.INSTALL_REQUESTED
                ) {
                    installRequested = true      // Play Store opens; we come back through onResume
                    return
                }
                Session(activity).also { configure(it); session = it; textureBound = false }
            }
            s.resume()
            resumed = true
            geometryDirty = true
            _ui.value = _ui.value.copy(running = true, error = null)
        } catch (e: UnavailableException) {
            _ui.value = _ui.value.copy(running = false, error = unavailableMessage(e))
        } catch (e: CameraNotAvailableException) {
            _ui.value = _ui.value.copy(running = false, error = "The camera is in use by another app. Close it and try again.")
        }
    }

    fun pause() {
        resumed = false
        session?.pause()
        _ui.value = _ui.value.copy(running = false)
    }

    fun close() {
        session?.close()
        session = null
    }

    fun start(dir: File) = synchronized(lock) {
        recording = Recording(dir)
        trail.clear()
    }

    /** Ends the scan and hands it over for saving (Recording.save, off the main thread). */
    fun stop(): Recording? = synchronized(lock) {
        val r = recording
        recording = null
        _ui.value = _ui.value.copy(recording = false)
        r
    }

    private fun configure(s: Session) {
        // Highest-resolution CPU image the phone offers at 30 fps: these are the photos we save.
        val filter = CameraConfigFilter(s)
            .setFacingDirection(CameraConfig.FacingDirection.BACK)
            .setTargetFps(EnumSet.of(CameraConfig.TargetFps.TARGET_FPS_30))
        s.getSupportedCameraConfigs(filter)
            .maxByOrNull { it.imageSize.width.toLong() * it.imageSize.height }
            ?.let { s.cameraConfig = it }
        s.configure(Config(s).apply {
            focusMode = Config.FocusMode.AUTO              // ARCore's default fixed focus blurs anything near
            updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
            lightEstimationMode = Config.LightEstimationMode.DISABLED
            planeFindingMode = Config.PlaneFindingMode.DISABLED
        })
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES20.glClearColor(0f, 0f, 0f, 1f)
        background.create()
        dots.create()
        textureBound = false
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        GLES20.glViewport(0, 0, width, height)
        viewW = width
        viewH = height
        geometryDirty = true
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
        val s = session?.takeIf { resumed } ?: return
        if (!textureBound) {
            s.setCameraTextureName(background.textureId)
            textureBound = true
        }
        if (geometryDirty) {
            s.setDisplayGeometry(ContextCompat.getDisplayOrDefault(activity).rotation, viewW, viewH)
            geometryDirty = false
        }
        val frame = try {
            s.update()
        } catch (e: CameraNotAvailableException) {
            _ui.value = _ui.value.copy(error = "The camera stopped. Leave this screen and open it again.")
            return
        }
        background.draw(frame)

        val camera = frame.camera
        val tracking = camera.trackingState == TrackingState.TRACKING
        if (tracking) {
            camera.getProjectionMatrix(proj, 0, 0.05f, 50f)
            camera.getViewMatrix(view, 0)
            Matrix.multiplyMM(mvp, 0, proj, 0, view, 0)
            frame.acquirePointCloud().use { pc ->
                dots.draw(pc.points, pc.points.remaining() / 4, mvp, MINT, 36f)
            }
            synchronized(lock) { dots.draw(trail.buffer, trail.count, mvp, VIOLET, 70f) }
        }
        step(frame, camera, tracking)
    }

    private fun step(frame: Frame, camera: Camera, tracking: Boolean) {
        val now = frame.timestamp
        val pose = camera.pose
        prevPose?.let { p ->
            val dt = (now - prevTimeNs) / 1e9f
            if (tracking && dt > 0f && (angleDeg(p, pose) / dt > 70f || distance(p, pose) / dt > 0.8f)) {
                tooFastUntilNs = now + 700_000_000L
            }
        }
        val calm = prevPose?.let { p ->
            val dt = (now - prevTimeNs) / 1e9f
            dt > 0f && angleDeg(p, pose) / dt < MAX_TURN_SPEED && distance(p, pose) / dt < MAX_MOVE_SPEED
        } ?: false
        prevPose = if (tracking) pose else null
        prevTimeNs = now
        frameNo++

        synchronized(lock) {
            val r = recording
            var measured = false
            if (r != null && tracking) {
                r.tick(now)
                if (calm && r.isDue(pose)) {
                    r.offer(frame, camera)?.let { brightness = it; measured = true }
                }
            }
            if (!measured && frameNo % 15 == 0L) measureBrightness(frame)
            if (frameNo % 2 == 0L || r != null) publish(camera, tracking, now, r)
        }
    }

    private fun measureBrightness(frame: Frame) {
        try {
            frame.acquireCameraImage().use { brightness = measure(it).second }
        } catch (_: NotYetAvailableException) {
        }
    }

    private fun publish(camera: Camera, tracking: Boolean, now: Long, r: Recording?) {
        if (r != null && trail.count < r.frameCount) {   // a photo was just taken from here
            val c = camera.pose
            trail.add(c.tx(), c.ty(), c.tz())
        }
        val (hint, warn) = when {
            !tracking -> trackingHint(camera) to (camera.trackingFailureReason != TrackingFailureReason.NONE)
            now < tooFastUntilNs -> "Slow down" to true
            brightness < 40f -> "Too dark — turn on the lights" to true
            r == null -> "Hold the phone level, then tap record" to false
            else -> r.hint() ?: ("Walk slowly along the walls, facing into the room" to false)
        }
        val base = _ui.value.copy(
            running = true, tracking = tracking, hint = hint, warn = warn,
            heading = sectorOf(forward(camera.pose)),
        )
        _ui.value = r?.ui(base) ?: base.copy(recording = false)
    }

    private fun trackingHint(camera: Camera) = when (camera.trackingFailureReason) {
        TrackingFailureReason.INSUFFICIENT_LIGHT -> "Too dark — turn on the lights"
        TrackingFailureReason.EXCESSIVE_MOTION -> "Moving too fast — slow down"
        TrackingFailureReason.INSUFFICIENT_FEATURES -> "Point at furniture or the floor, not a blank wall"
        TrackingFailureReason.CAMERA_UNAVAILABLE -> "Camera busy — close other camera apps"
        TrackingFailureReason.BAD_STATE -> "Tracking lost — go back to where you were"
        else -> "Move the phone slowly to start tracking"
    }

    private fun unavailableMessage(e: UnavailableException) = when (e) {
        is UnavailableDeviceNotCompatibleException -> "This phone does not support ARCore, which scanning needs."
        is UnavailableUserDeclinedInstallationException -> "Scanning needs Google Play Services for AR. Install it from the Play Store."
        is UnavailableArcoreNotInstalledException, is UnavailableApkTooOldException ->
            "Update Google Play Services for AR from the Play Store."
        is UnavailableSdkTooOldException -> "Update this app."
        else -> "AR is not available: ${e.message}"
    }

    private companion object {
        val MINT = floatArrayOf(0.24f, 0.86f, 0.59f, 0.9f)
        val VIOLET = floatArrayOf(0.49f, 0.36f, 1f, 1f)
    }
}

// ---- small geometry and image helpers ----

private fun distance(a: Pose, b: Pose): Float {
    val dx = a.tx() - b.tx(); val dy = a.ty() - b.ty(); val dz = a.tz() - b.tz()
    return sqrt(dx * dx + dy * dy + dz * dz)
}

private fun angleDeg(a: Pose, b: Pose): Float {
    val dot = abs(a.qx() * b.qx() + a.qy() * b.qy() + a.qz() * b.qz() + a.qw() * b.qw())
    return (2.0 * acos(min(1f, dot).toDouble()) * 180.0 / PI).toFloat()
}

/** Direction the camera looks, in world coordinates (ARCore cameras look along their -z). */
private fun forward(p: Pose): FloatArray = p.zAxis.let { floatArrayOf(-it[0], -it[1], -it[2]) }

private fun sectorOf(f: FloatArray): Int {
    val a = atan2(f[0].toDouble(), -f[2].toDouble())               // -pi..pi around the vertical
    return (((a + PI) / (2 * PI)) * SECTORS).toInt().coerceIn(0, SECTORS - 1)
}

/** Sharpness (variance of the Laplacian) and mean brightness of the grey image, from a sparse grid of pixels. */
private fun measure(image: Image): Pair<Float, Float> {
    val plane = image.planes[0]
    val buf = plane.buffer
    val rs = plane.rowStride
    var sum = 0.0
    var sumSq = 0.0
    var grey = 0.0
    var n = 0
    var y = 4
    while (y < image.height - 4) {
        var x = 4
        while (x < image.width - 4) {
            val i = y * rs + x
            val c = buf.get(i).toInt() and 0xFF
            val lap = 4 * c - (buf.get(i - 1).toInt() and 0xFF) - (buf.get(i + 1).toInt() and 0xFF) -
                (buf.get(i - rs).toInt() and 0xFF) - (buf.get(i + rs).toInt() and 0xFF)
            sum += lap
            sumSq += lap.toDouble() * lap
            grey += c
            n++
            x += 4
        }
        y += 4
    }
    if (n == 0) return 0f to 0f
    val mean = sum / n
    return (sumSq / n - mean * mean).toFloat() to (grey / n).toFloat()
}
