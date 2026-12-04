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
import com.google.ar.core.ImageMetadata
import com.google.ar.core.Pose
import com.google.ar.core.Session
import com.google.ar.core.TrackingFailureReason
import com.google.ar.core.TrackingState
import com.google.ar.core.exceptions.CameraNotAvailableException
import com.google.ar.core.exceptions.MetadataNotFoundException
import com.google.ar.core.exceptions.NotYetAvailableException
import com.google.ar.core.exceptions.UnavailableApkTooOldException
import com.google.ar.core.exceptions.UnavailableArcoreNotInstalledException
import com.google.ar.core.exceptions.UnavailableDeviceNotCompatibleException
import com.google.ar.core.exceptions.UnavailableException
import com.google.ar.core.exceptions.UnavailableSdkTooOldException
import com.google.ar.core.exceptions.UnavailableUserDeclinedInstallationException
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.FloatBuffer
import java.util.EnumSet
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.PI
import kotlin.math.max
import kotlin.math.sqrt

private const val DEFAULT_EXPOSURE_S = 1f / 60
private const val DEFAULT_SCENE_M = 2f
private const val PROMPT_HOLD_NS = 500_000_000L

/** A place a photo was taken from, for the map: round 1 or 2, or 0 if it did not count for either. */
class Spot(val x: Float, val z: Float, val round: Int)

data class CaptureUi(
    val running: Boolean = false,     // the camera is on
    val error: String? = null,
    val tracking: Boolean = false,
    val bright: Boolean = true,
    val sideways: Boolean = true,
    val recording: Boolean = false,
    val seconds: Int = 0,
    val stats: ScanStats = ScanStats(),
    val level: List<Boolean> = List(SECTORS) { false },   // directions photographed at eye level
    val low: List<Boolean> = List(SECTORS) { false },     // and looking down
    val spots: List<Spot> = emptyList(),
    val x: Float = 0f,                // where the phone is now, on the floor plan
    val z: Float = 0f,
    val heading: Float = (-PI / 2).toFloat(),
    val prompt: Prompt? = null,
    val coverage: Float = 0f,         // share of the room's directions seen from two places
    val mapped: Boolean = true,       // positions are tracked, so the map can show where photos were taken
    val tooDark: Boolean = false,     // too dim for this (wide) lens: the scan should switch to a brighter one
)

/** How photos are taken: the camera's engine, and whether it tracks the phone's position or only its tilt and turn. */
class CaptureSource(val name: String, val positions: Boolean, val lens: LensOption?)

/** A camera engine the capture screen drives: ARCore, or Camera2 with the motion sensors. */
interface Capturer : GLSurfaceView.Renderer {
    val ui: StateFlow<CaptureUi>
    fun resume()
    fun pause()
    fun close()
    fun start(dir: File)
    fun stop(): Recording?
}

/** One saved photo: its file, the camera pose (column-major 4x4, camera to world, OpenGL axes, metres) and how it was taken. */
private class Keyframe(
    val file: String,
    val pose: FloatArray,
    val timestampNs: Long,
    val sharpness: Float,
    val smear: Float,
    val segment: Int,
    val turnOnly: Boolean,
    val walked: Boolean,
)

/** A camera frame copied out of ARCore so the image can be handed back at once. Reused from photo to photo. */
private class Shot {
    var at = CamPose(0, 0f, 0f, 0f, 0f, 0f, 0f, 1f)
    val pose = FloatArray(16)
    val size = IntArray(2)
    var sharpness = 0f
    var smear = 0f
    private var y = ByteArray(0)
    private var u = ByteArray(0)
    private var v = ByteArray(0)
    private var yRow = 0
    private var uvRow = 0
    private var uvStep = 0

    fun fill(image: Image, pose: FloatArray, at: CamPose, sharpness: Float, smear: Float) {
        this.at = at
        this.sharpness = sharpness
        this.smear = smear
        pose.copyInto(this.pose)
        size[0] = image.width
        size[1] = image.height
        val planes = image.planes
        y = bytes(planes[0], y)
        u = bytes(planes[1], u)
        v = bytes(planes[2], v)
        yRow = planes[0].rowStride
        uvRow = planes[1].rowStride
        uvStep = planes[1].pixelStride
    }

    private fun bytes(p: Image.Plane, into: ByteArray): ByteArray {
        val from = p.buffer.duplicate()
        val out = if (into.size == from.remaining()) into else ByteArray(from.remaining())
        from.get(out)
        return out
    }

    /** [nv21] is scratch space of at least width * height * 3 / 2 bytes. */
    fun writeJpeg(file: File, quality: Int, nv21: ByteArray) {
        val (w, h) = size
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
class Recording internal constructor(val dir: File, private val source: CaptureSource) {
    private val writer = Executors.newSingleThreadExecutor()
    private var nv21 = ByteArray(0)                               // the writer thread's scratch space
    // one frame being chosen and two waiting to be written: if the writer falls further behind, frames are skipped
    private val spare = ConcurrentLinkedQueue(List(3) { Shot() })
    private var held: Shot? = null
    private val selector = KeyframeSelector()
    private val turns = TurnMonitor()
    private val frames = ArrayList<Keyframe>()
    private val size = IntArray(2)                                // of the photos, in pixels
    private var intrinsics: FloatArray? = null                    // fx, fy, cx, cy in pixels
    private val level = BooleanArray(SECTORS)
    private val low = BooleanArray(SECTORS)
    private var levelShown = level.toList()
    private var lowShown = low.toList()
    private var spots = emptyList<Spot>()
    private var lastSpot: CamPose? = null
    private var segment = 0
    private var jumps = 0
    private var lastJumpNs = 0L
    private var jumpBeforeNs = 0L
    private var walked = 0
    private var path = 0f
    private var startNs = 0L
    private var nowNs = 0L
    private var lostSinceNs = 0L
    private var longestLossNs = 0L
    internal val dots = DotList(512)                              // where photos were taken, drawn into the camera view
    internal val coverage = CoverageMap()                         // which directions the photos have covered
    internal var tooFast = false
        private set
    internal val spinning get() = turns.spinning
    internal var stats = ScanStats()
        private set

    /** Two jumps within ten seconds: ARCore is struggling here. */
    internal fun jumpy(nowNs: Long) = jumpBeforeNs != 0L && nowNs - jumpBeforeNs < 10_000_000_000L

    /**
     * A tracked camera frame: [pose] is its camera-to-world matrix (column-major), [followed] is false if the
     * position jumped to get here. [image] gives the frame's picture, which is closed after use; [intrinsics] its
     * fx, fy, cx, cy in pixels. Returns the image's brightness (0..255) if the image was looked at.
     */
    internal fun tracked(
        at: CamPose, pose: FloatArray, followed: Boolean, smear: Float,
        image: () -> Image?, intrinsics: () -> FloatArray,
    ): Float? {
        clock(at.timeNs)
        if (lostSinceNs != 0L) endLoss()
        if (!followed) {
            jumps++
            jumpBeforeNs = lastJumpNs
            lastJumpNs = at.timeNs
            newSegment(at)
        }
        turns.update(at)
        val shot = held ?: spare.poll()
        val look = if (shot == null) KeyframeSelector.Look.NO else selector.look(at, smear)
        tooFast = look == KeyframeSelector.Look.TOO_FAST
        var brightness: Float? = null
        if (look == KeyframeSelector.Look.YES) {
            image()?.use { img ->
                val (sharpness, grey) = measure(img)
                brightness = grey
                if (selector.offer(sharpness)) {
                    shot!!.fill(img, pose, at, sharpness, smear)
                    held = shot
                    if (this.intrinsics == null) this.intrinsics = intrinsics()
                }
            }
        }
        if (held == null) shot?.let(spare::add)
        if (selector.ready(at.timeNs)) keep()
        return brightness
    }

    internal fun lost(nowNs: Long) {
        clock(nowNs)
        tooFast = false
        if (lostSinceNs == 0L) {
            lostSinceNs = nowNs
            newSegment(null)
        }
    }

    /** The scan is over: saves the frame still being chosen. */
    internal fun finish() {
        keep()
        if (lostSinceNs != 0L) endLoss()
    }

    private fun endLoss() {
        longestLossNs = max(longestLossNs, nowNs - lostSinceNs)
        lostSinceNs = 0L
        count()
    }

    private fun count() {
        stats = ScanStats(frames.size, walked, level.count { it }, low.count { it }, jumps, (longestLossNs / 1_000_000_000L).toInt())
    }

    private fun clock(timeNs: Long) {
        if (startNs == 0L) startNs = timeNs
        nowNs = timeNs
    }

    /** Poses from here on do not line up with the earlier ones. */
    private fun newSegment(from: CamPose?) {
        keep()
        segment++
        selector.restart(from)
        turns.reset()
        lastSpot = null
        spots = emptyList()
        dots.clear()
        count()
    }

    private fun keep() {
        val shot = held ?: return
        held = null
        val at = shot.at
        val turnOnly = selector.saved(at)
        val counts = !turnOnly && !turns.spinning
        val name = "%05d.jpg".format(frames.size + 1)
        shot.size.copyInto(size)
        frames += Keyframe(name, shot.pose.copyOf(), at.timeNs, shot.sharpness, shot.smear, segment, turnOnly, counts)
        writer.execute {
            try {
                val bytes = shot.size[0] * shot.size[1] * 3 / 2
                if (nv21.size < bytes) nv21 = ByteArray(bytes)
                shot.writeJpeg(File(dir, "images/$name"), 92, nv21)
            } finally {
                spare.add(shot)
            }
        }
        lastSpot?.let { path += at.distanceTo(it) }
        lastSpot = at
        val round = if (counts) roundOf(at) else 0
        if (counts) walked++
        if (round == 1) {
            level[at.sector] = true
            levelShown = level.toList()
        } else if (round == 2) {
            low[at.sector] = true
            lowShown = low.toList()
        }
        spots = spots + Spot(at.x, at.z, round)
        dots.add(at.x, at.y, at.z)
        intrinsics?.let { k -> coverage.add(shot.pose, shot.size[0] / 2f / k[0], shot.size[1] / 2f / k[1], at) }
        count()
    }

    internal fun describe(base: CaptureUi) = base.copy(
        recording = true,
        seconds = ((nowNs - startNs) / 1_000_000_000L).toInt(),
        stats = stats, level = levelShown, low = lowShown, spots = if (source.positions) spots else emptyList(),
        coverage = coverage.share, mapped = source.positions,
    )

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
        val seconds = (nowNs - startNs) / 1_000_000_000L
        val s = stats
        // Nerfstudio's transforms.json layout: camera to world, OpenGL axes (x right, y up, z back), world y is up.
        val transforms = JSONObject()
            .put("camera_model", "OPENCV")
            .put("fl_x", k[0]).put("fl_y", k[1]).put("cx", k[2]).put("cy", k[3])
            .put("w", size[0]).put("h", size[1])
            .put("source", source.name)
            // false: only the rotations are measured (motion sensors); the positions in the matrices are all zero
            .put("positions", source.positions)
            .put("units", "metres")
            .put("capture", JSONObject()
                .put("seconds", seconds)
                .put("path_m", path)
                .put("coverage", s.level / SECTORS.toFloat())
                .put("low_coverage", s.low / SECTORS.toFloat())
                .put("walked_frames", kept.count { it.walked })
                .put("jumps", s.jumps)
                .put("longest_loss_s", s.longestLossS)
                .put("directions_covered", coverage.share))
            .apply {
                source.lens?.let { l ->
                    put("lens", JSONObject().put("label", l.label).put("zoom", l.zoom).put("camera_id", l.cameraId)
                        .put("hfov_deg", l.hfovDeg).put("distortion_corrected", l.distortionCorrected))
                }
            }
            .put("frames", JSONArray(kept.map { kf ->
                val m = kf.pose
                JSONObject()
                    .put("file_path", "images/${kf.file}")
                    .put("transform_matrix", JSONArray((0 until 4).map { r -> JSONArray((0 until 4).map { c -> m[c * 4 + r] }) }))
                    .put("timestamp_ns", kf.timestampNs)
                    .put("sharpness", kf.sharpness)
                    .put("blur_px", kf.smear * k[0])
                    // ARCore's poses only agree with each other within a segment: it jumped or lost track in between
                    .put("segment", kf.segment)
                    .put("turn_only", kf.turnOnly)
            }))
        File(dir, "transforms.json").writeText(transforms.toString(2))
        val meta = JSONObject()
            .put("name", name)
            .put("created_ms", System.currentTimeMillis())
            .put("frames", kept.size)
            .put("seconds", seconds)
            .put("path_m", path)
            .put("coverage", s.level / SECTORS.toFloat())
            .put("low_coverage", s.low / SECTORS.toFloat())
            .put("walked_frames", kept.count { it.walked })
            .put("jumps", s.jumps)
            .put("longest_loss_s", s.longestLossS)
            .put("thumb", kept[kept.size / 3].file)
        File(dir, "meta.json").writeText(meta.toString(2))
        return true
    }
}

class ArCapture(private val activity: Activity, private val lens: LensOption?) : Capturer {
    private val _ui = MutableStateFlow(CaptureUi())
    override val ui: StateFlow<CaptureUi> = _ui

    private var session: Session? = null
    private var installRequested = false
    @Volatile private var resumed = false
    @Volatile private var textureBound = false
    @Volatile private var geometryDirty = true
    private var viewW = 0
    private var viewH = 0

    private val background = BackgroundRenderer()
    private val dots = DotRenderer()
    private val veil = CoverageRenderer()
    private val shown = FloatArray(16)
    private val proj = FloatArray(16)
    private val view = FloatArray(16)
    private val mvp = FloatArray(16)

    // the rest is the GL thread's
    private val stream = PoseStream()
    private val prompts = Steady<Prompt>(PROMPT_HOLD_NS)
    private val nearest = FloatArray(48)
    private val pose = FloatArray(16)
    private var scenePoints = 0
    private var sceneDistance = DEFAULT_SCENE_M
    private var exposureS = DEFAULT_EXPOSURE_S
    private var brightness = 128f
    private var dark = false
    private var levelSinceNs = 0L
    private var frameNs = 0L
    private var frameNo = 0L

    private val lock = Any()
    private var recording: Recording? = null

    /** Starts or resumes ARCore. Call from onResume, with the camera permission granted. */
    override fun resume() {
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
            _ui.update { it.copy(running = true, error = null) }
        } catch (e: UnavailableException) {
            _ui.update { it.copy(running = false, error = unavailableMessage(e)) }
        } catch (e: CameraNotAvailableException) {
            _ui.update { it.copy(running = false, error = "The camera is in use by another app. Close it and try again.") }
        }
    }

    override fun pause() {
        resumed = false
        session?.pause()
        _ui.update { it.copy(running = false) }
    }

    override fun close() {
        session?.close()
        session = null
    }

    override fun start(dir: File) = synchronized(lock) {
        recording = Recording(dir, CaptureSource("ARCore", positions = true, lens = lens))
    }

    /** Ends the scan and hands it over for saving (Recording.save, off the main thread). */
    override fun stop(): Recording? = synchronized(lock) {
        val r = recording
        recording = null
        r?.finish()
        _ui.update { it.copy(recording = false, prompt = null) }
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
            // Fixed focus is what ARCore's tracking is calibrated for, and it keeps the lens the same for every photo.
            // A room's surfaces are far enough away to be sharp with it.
            focusMode = Config.FocusMode.FIXED
            updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
            lightEstimationMode = Config.LightEstimationMode.DISABLED
            planeFindingMode = Config.PlaneFindingMode.DISABLED
        })
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES20.glClearColor(0f, 0f, 0f, 1f)
        background.create()
        dots.create()
        veil.create()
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
            _ui.update { it.copy(error = "The camera stopped. Leave this screen and open it again.") }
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
                val count = pc.points.remaining() / 4
                dots.draw(pc.points, count, mvp, MINT, 36f)
                lookAtScene(pc.points, count, camera.pose)
            }
            synchronized(lock) {
                recording?.let { r ->
                    camera.displayOrientedPose.toMatrix(shown, 0)
                    // the projection's scale and offset give the screen's edges as tan-angles from the view's centre
                    veil.draw(r.coverage, shown, 1f / proj[0], 1f / proj[5], proj[8] / proj[0], proj[9] / proj[5])
                    dots.draw(r.dots.buffer, r.dots.count, mvp, VIOLET, 70f)
                }
            }
        }
        if (frame.timestamp != frameNs) {    // the screen refreshes faster than the camera: only new images count
            frameNs = frame.timestamp
            step(frame, camera, tracking)
        }
    }

    /** How many things ARCore can see to hold on to, and how far away they typically are. */
    private fun lookAtScene(points: FloatBuffer, count: Int, cam: Pose) {
        val every = max(1, count / nearest.size)
        var n = 0
        var i = 0
        while (i < count && n < nearest.size) {
            val dx = points.get(i * 4) - cam.tx()
            val dy = points.get(i * 4 + 1) - cam.ty()
            val dz = points.get(i * 4 + 2) - cam.tz()
            nearest[n++] = sqrt(dx * dx + dy * dy + dz * dz)
            i += every
        }
        nearest.sort(0, n)
        scenePoints = count
        sceneDistance = if (n >= 8) max(0.2f, nearest[n / 2]) else DEFAULT_SCENE_M
    }

    private fun step(frame: Frame, camera: Camera, tracking: Boolean) {
        val now = frame.timestamp
        frameNo++
        val at = camera.pose.let { CamPose(now, it.tx(), it.ty(), it.tz(), it.qx(), it.qy(), it.qz(), it.qw()) }
        val followed = !tracking || stream.follows(at)
        if (!tracking) stream.reset()
        val sometimes = frameNo % 15 == 0L
        if (sometimes) readExposure(frame)
        val smear = smear(stream.turnRate, stream.moveRate, exposureS, sceneDistance)

        synchronized(lock) {
            val r = recording
            val measured = when {
                r == null -> null
                tracking -> {
                    camera.pose.toMatrix(pose, 0)
                    r.tracked(at, pose, followed, smear, { cameraImage(frame) }, {
                        camera.imageIntrinsics.let { k -> floatArrayOf(k.focalLength[0], k.focalLength[1], k.principalPoint[0], k.principalPoint[1]) }
                    })
                }
                else -> null.also { r.lost(now) }
            }
            if (measured != null) brightness = measured else if (sometimes) measureBrightness(frame)
            dark = brightness < if (dark) 48f else 38f
            // round 2 only counts photos that look down: remind after a few seconds of looking straight ahead
            if (r?.stats?.stage != Stage.ROUND_2 || at.pitch <= LOW_PITCH) levelSinceNs = 0L else if (levelSinceNs == 0L) levelSinceNs = now
            val prompt = if (r == null) null else prompts.update(problem(camera, tracking, at, r, now), now)
            _ui.update { old ->
                val base = old.copy(
                    running = true, tracking = tracking, bright = !dark, prompt = prompt,
                    sideways = if (tracking) at.roll < 0.5f else old.sideways,
                    x = if (tracking) at.x else old.x,
                    z = if (tracking) at.z else old.z,
                    heading = if (tracking) at.heading else old.heading,
                )
                r?.describe(base) ?: base.copy(recording = false)
            }
        }
    }

    private fun problem(camera: Camera, tracking: Boolean, at: CamPose, r: Recording, now: Long): Prompt? = when {
        !tracking -> when (camera.trackingFailureReason) {
            TrackingFailureReason.EXCESSIVE_MOTION -> Prompt.LOST_FAST
            TrackingFailureReason.INSUFFICIENT_FEATURES -> Prompt.LOST_BLANK
            TrackingFailureReason.INSUFFICIENT_LIGHT -> Prompt.LOST_DARK
            else -> Prompt.LOST
        }
        r.jumpy(now) -> Prompt.JUMPY
        r.tooFast -> Prompt.TOO_FAST
        dark -> Prompt.TOO_DARK
        at.roll >= 0.5f -> Prompt.UPRIGHT
        scenePoints >= 8 && sceneDistance < 0.5f -> Prompt.TOO_CLOSE
        scenePoints < 5 -> Prompt.BLANK
        roundOf(at) == 0 -> Prompt.TOO_HIGH
        r.spinning -> Prompt.SPINNING
        levelSinceNs != 0L && now - levelSinceNs > 4_000_000_000L -> Prompt.TILT_DOWN
        else -> null
    }

    private fun readExposure(frame: Frame) {
        try {
            val ns = frame.imageMetadata.getLong(ImageMetadata.SENSOR_EXPOSURE_TIME)
            if (ns > 0) exposureS = ns / 1e9f
        } catch (_: NotYetAvailableException) {
        } catch (_: MetadataNotFoundException) {
        }
    }

    private fun measureBrightness(frame: Frame) {
        cameraImage(frame)?.use { brightness = measure(it).second }
    }

    private fun cameraImage(frame: Frame): Image? = try {
        frame.acquireCameraImage()
    } catch (_: NotYetAvailableException) {
        null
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

/** Sharpness (variance of the Laplacian) and mean brightness of the grey image, from a sparse grid of pixels. */
internal fun measure(image: Image): Pair<Float, Float> {
    val plane = image.planes[0]
    val buf = plane.buffer
    val rs = plane.rowStride
    var sum = 0.0
    var sumSq = 0.0
    var grey = 0.0
    var n = 0
    var y = 6
    while (y < image.height - 6) {
        var x = 6
        while (x < image.width - 6) {
            val i = y * rs + x
            val c = buf.get(i).toInt() and 0xFF
            val lap = 4 * c - (buf.get(i - 1).toInt() and 0xFF) - (buf.get(i + 1).toInt() and 0xFF) -
                (buf.get(i - rs).toInt() and 0xFF) - (buf.get(i + rs).toInt() and 0xFF)
            sum += lap
            sumSq += lap.toDouble() * lap
            grey += c
            n++
            x += 6
        }
        y += 6
    }
    if (n == 0) return 0f to 0f
    val mean = sum / n
    return (sumSq / n - mean * mean).toFloat() to (grey / n).toFloat()
}
