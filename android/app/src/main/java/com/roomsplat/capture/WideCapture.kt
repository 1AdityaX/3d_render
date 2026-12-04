package com.roomsplat.capture

import android.annotation.SuppressLint
import android.app.Activity
import android.graphics.ImageFormat
import android.graphics.SurfaceTexture
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.media.Image
import android.media.ImageReader
import android.opengl.GLES20
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Range
import android.view.Surface
import androidx.core.content.ContextCompat
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import java.io.File
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

private const val SCENE_M = 2f                       // typical distance to the room's surfaces, for the blur estimate
private const val LIGHT_CHECK_NS = 1_500_000_000L    // how long the exposure must settle before judging the light

/**
 * Scans through Camera2 with any lens, including the ultra-wide one ARCore cannot use. The phone's motion sensors
 * give each photo's tilt and turn (which the pipeline uses for "down") and count steps to tell when the phone has
 * moved on; they cannot give positions, so the server works those out from the photos, as it already does.
 */
class WideCapture(private val activity: Activity, private val lens: LensOption) : Capturer {
    private val _ui = MutableStateFlow(CaptureUi(mapped = false))
    override val ui: StateFlow<CaptureUi> = _ui

    private val manager = activity.getSystemService(CameraManager::class.java)
    private val sensors = activity.getSystemService(SensorManager::class.java)
    private val cameraThread = HandlerThread("camera").apply { start() }
    private val camera = Handler(cameraThread.looper)
    private val framesThread = HandlerThread("frames").apply { start() }
    private val frames = Handler(framesThread.looper)

    private var device: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    private var reader: ImageReader? = null
    private var previewSurface: Surface? = null
    @Volatile private var texture: SurfaceTexture? = null
    @Volatile private var resumed = false
    @Volatile private var exposureS = 1f / 60
    @Volatile private var iso = 100
    @Volatile private var settledSinceNs = 0L

    private val preview = PreviewRenderer()
    private val veil = CoverageRenderer()
    private val st = FloatArray(16)
    private var viewW = 0
    private var viewH = 0

    // motion: written by the sensor thread, read under [motionLock]
    private val motionLock = Any()
    private val deviceToWorld = FloatArray(9)
    private var oriented = false
    private val odometer = StepOdometer()

    // the frames thread's
    private val stream = PoseStream()
    private val prompts = Steady<Prompt>(500_000_000L)
    private val pose = FloatArray(16)
    private val shownPose = FloatArray(16)
    private val rotation = FloatArray(9)
    private val intrinsics = floatArrayOf(lens.fx, lens.fy, lens.width / 2f, lens.height / 2f)
    private var brightness = 128f
    private var dark = false
    private var levelSinceNs = 0L
    private var frameNo = 0L

    private val lock = Any()
    private var recording: Recording? = null

    private val motion = object : SensorEventListener {
        override fun onSensorChanged(e: SensorEvent) {
            synchronized(motionLock) {
                when (e.sensor.type) {
                    Sensor.TYPE_GAME_ROTATION_VECTOR, Sensor.TYPE_ROTATION_VECTOR -> {
                        SensorManager.getRotationMatrixFromVector(deviceToWorld, e.values)
                        oriented = true
                    }
                    Sensor.TYPE_LINEAR_ACCELERATION -> odometer.update(e.timestamp, e.values[0], e.values[1], e.values[2])
                }
            }
        }

        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
    }

    // ------------------------------------------------------------------ lifecycle

    override fun resume() {
        resumed = true
        // the game rotation vector leaves out the compass, which steel and wiring in a building throw off
        val turn = sensors?.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR) ?: sensors?.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
        val push = sensors?.getDefaultSensor(Sensor.TYPE_LINEAR_ACCELERATION)
        if (turn == null || push == null) {
            _ui.update { it.copy(running = false, error = "This phone has no gyroscope, which the ${lens.label} lens needs. Pick the 1x lens.") }
            return
        }
        sensors.registerListener(motion, turn, SensorManager.SENSOR_DELAY_GAME, camera)
        sensors.registerListener(motion, push, SensorManager.SENSOR_DELAY_GAME, camera)
        camera.post { openCamera() }
    }

    override fun pause() {
        resumed = false
        sensors?.unregisterListener(motion)
        camera.post { closeCamera() }
        _ui.update { it.copy(running = false) }
    }

    override fun close() {
        val old = texture
        texture = null
        camera.post {
            closeCamera()
            old?.release()      // only once the camera no longer draws into it
        }
        cameraThread.quitSafely()
        framesThread.quitSafely()
    }

    override fun start(dir: File) = synchronized(lock) {
        recording = Recording(dir, CaptureSource("phone sensors", positions = false, lens = lens))
    }

    override fun stop(): Recording? = synchronized(lock) {
        val r = recording
        recording = null
        r?.finish()
        _ui.update { it.copy(recording = false, prompt = null) }
        r
    }

    // ------------------------------------------------------------------ the camera (camera thread)

    @SuppressLint("MissingPermission")    // the capture screen only opens once the camera is allowed
    private fun openCamera() {
        if (!resumed || device != null || texture == null) return
        try {
            manager.openCamera(lens.cameraId, object : CameraDevice.StateCallback() {
                override fun onOpened(d: CameraDevice) {
                    device = d
                    if (resumed) startSession(d) else closeCamera()
                }

                override fun onDisconnected(d: CameraDevice) {
                    d.close()
                    device = null
                }

                override fun onError(d: CameraDevice, error: Int) {
                    d.close()
                    device = null
                    _ui.update { it.copy(running = false, error = "The ${lens.label} camera could not be opened (error $error). Pick another lens.") }
                }
            }, camera)
        } catch (e: Exception) {
            _ui.update { it.copy(running = false, error = "The ${lens.label} camera could not be opened: ${e.message}") }
        }
    }

    @Suppress("DEPRECATION")    // the list form of createCaptureSession is the one that works back to Android 8
    private fun startSession(d: CameraDevice) {
        val chars = manager.getCameraCharacteristics(lens.cameraId)
        val size = previewSize(chars)
        val tex = texture ?: return
        tex.setDefaultBufferSize(size.width, size.height)
        val surface = Surface(tex).also { previewSurface = it }
        val r = ImageReader.newInstance(lens.width, lens.height, ImageFormat.YUV_420_888, 3).also { reader = it }
        // newest frame only: if one takes long to handle, the ones that came meanwhile are dropped
        r.setOnImageAvailableListener({ it.acquireLatestImage()?.let(::onImage) }, frames)
        d.createCaptureSession(listOf(surface, r.surface), object : CameraCaptureSession.StateCallback() {
            override fun onConfigured(s: CameraCaptureSession) {
                if (device !== d) return
                session = s
                val request = d.createCaptureRequest(CameraDevice.TEMPLATE_RECORD).apply {
                    addTarget(surface)
                    addTarget(r.surface)
                    configure(this, chars)
                }.build()
                try {
                    s.setRepeatingRequest(request, results, camera)
                    _ui.update { it.copy(running = true, error = null) }
                } catch (e: Exception) {
                    _ui.update { it.copy(running = false, error = "The camera stopped: ${e.message}") }
                }
            }

            override fun onConfigureFailed(s: CameraCaptureSession) {
                _ui.update { it.copy(running = false, error = "The ${lens.label} camera cannot take photos at ${lens.width}x${lens.height}. Pick another lens.") }
            }
        }, camera)
    }

    private fun configure(b: CaptureRequest.Builder, c: CameraCharacteristics) {
        if (Build.VERSION.SDK_INT >= 30 && lens.zoomRatio != 1f) b.set(CaptureRequest.CONTROL_ZOOM_RATIO, lens.zoomRatio)
        // straight lines must come out straight: the pipeline assumes a pinhole camera
        if (Build.VERSION.SDK_INT >= 28 && lens.distortionCorrected) {
            val modes = c.get(CameraCharacteristics.DISTORTION_CORRECTION_AVAILABLE_MODES) ?: IntArray(0)
            val mode = if (CameraMetadata.DISTORTION_CORRECTION_MODE_HIGH_QUALITY in modes) CameraMetadata.DISTORTION_CORRECTION_MODE_HIGH_QUALITY else CameraMetadata.DISTORTION_CORRECTION_MODE_FAST
            b.set(CaptureRequest.DISTORTION_CORRECTION_MODE, mode)
        }
        // stabilisation crops and shifts the picture from frame to frame, which breaks the shared calibration
        b.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_OFF)
        // a shutter no slower than 1/30 s: the shortest frame-rate range that still reaches 30 fps
        c.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
            ?.filter { it.upper >= 30 }?.maxByOrNull { it.lower }
            ?.let { b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, Range(it.lower, it.upper)) }
        val af = c.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES) ?: IntArray(0)
        if (CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_VIDEO in af) b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_VIDEO)
    }

    private val results = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(s: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
            result.get(CaptureResult.SENSOR_EXPOSURE_TIME)?.let { if (it > 0) exposureS = it / 1e9f }
            result.get(CaptureResult.SENSOR_SENSITIVITY)?.let { iso = it }
            val ae = result.get(CaptureResult.CONTROL_AE_STATE)
            val settled = ae == CaptureResult.CONTROL_AE_STATE_CONVERGED || ae == CaptureResult.CONTROL_AE_STATE_FLASH_REQUIRED
            settledSinceNs = if (!settled) 0L else if (settledSinceNs == 0L) SystemClock.elapsedRealtimeNanos() else settledSinceNs
        }
    }

    private fun closeCamera() {
        try {
            session?.close()
        } catch (_: Exception) {
        }
        session = null
        device?.close()
        device = null
        reader?.close()
        reader = null
        previewSurface?.release()
        previewSurface = null
    }

    // ------------------------------------------------------------------ photos (frames thread)

    private fun onImage(img: Image) {
        val now = SystemClock.elapsedRealtimeNanos()
        val metres: Float
        synchronized(motionLock) {
            if (!oriented) {
                img.close()
                return
            }
            deviceToWorld.copyInto(rotation)
            metres = odometer.metres.toFloat()
        }
        cameraToWorld(rotation, lens.sensorOrientation, pose)
        // the distance carried stands in for position along one line: enough to tell when the phone is somewhere new
        val at = camPose(now, metres, 0f, 0f, pose)
        stream.follows(at)
        frameNo++
        val smear = smear(stream.turnRate, stream.moveRate, exposureS, SCENE_M)
        val tooDark = lens.zoom < 0.995f && settledSinceNs != 0L && now - settledSinceNs > LIGHT_CHECK_NS && tooDarkForWide(exposureS, iso)

        synchronized(lock) {
            val r = recording
            var handed = false
            val measured = r?.tracked(at, pose, true, smear, { handed = true; img }, { intrinsics })
            if (!handed) {
                if (measured == null && frameNo % 15 == 0L) brightness = measure(img).second
                img.close()
            }
            if (measured != null) brightness = measured
            dark = brightness < if (dark) 48f else 38f
            if (r?.stats?.stage != Stage.ROUND_2 || at.pitch <= LOW_PITCH) levelSinceNs = 0L else if (levelSinceNs == 0L) levelSinceNs = now
            val prompt = if (r == null) null else prompts.update(problem(at, r, now), now)
            _ui.update { old ->
                val base = old.copy(
                    running = true, tracking = true, bright = !dark, prompt = prompt, tooDark = tooDark,
                    sideways = at.roll < 0.5f, heading = at.heading, mapped = false,
                )
                r?.describe(base) ?: base.copy(recording = false)
            }
        }
    }

    private fun problem(at: CamPose, r: Recording, now: Long): Prompt? = when {
        r.tooFast -> Prompt.TOO_FAST
        dark -> Prompt.TOO_DARK
        at.roll >= 0.5f -> Prompt.UPRIGHT
        roundOf(at) == 0 -> Prompt.TOO_HIGH
        r.spinning -> Prompt.SPINNING
        levelSinceNs != 0L && now - levelSinceNs > 4_000_000_000L -> Prompt.TILT_DOWN
        else -> null
    }

    // ------------------------------------------------------------------ drawing (GL thread)

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES20.glClearColor(0f, 0f, 0f, 1f)
        preview.create()
        veil.create()
        val old = texture
        texture = SurfaceTexture(preview.textureId)
        camera.post {
            closeCamera()
            old?.release()
            openCamera()
        }
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        viewW = width
        viewH = height
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES20.glViewport(0, 0, viewW, viewH)
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
        val tex = texture ?: return
        if (!resumed) return
        tex.updateTexImage()
        tex.getTransformMatrix(st)
        // the whole photo, letterboxed: what is on screen is exactly what is saved
        val aspect = lens.width / lens.height.toFloat()
        val w = minOf(viewW.toFloat(), viewH * aspect).toInt()
        val h = minOf(viewH.toFloat(), viewW / aspect).toInt()
        GLES20.glViewport((viewW - w) / 2, (viewH - h) / 2, w, h)
        val displayDeg = displayDegrees()
        preview.draw(st, displayDeg)
        val shown = synchronized(motionLock) {
            if (oriented) cameraToWorld(deviceToWorld, displayDeg, shownPose)
            oriented
        }
        if (shown) synchronized(lock) {
            recording?.let { veil.draw(it.coverage, shownPose, lens.width / 2f / lens.fx, lens.height / 2f / lens.fy) }
        }
    }

    private fun displayDegrees() = when (ContextCompat.getDisplayOrDefault(activity).rotation) {
        Surface.ROTATION_90 -> 90
        Surface.ROTATION_180 -> 180
        Surface.ROTATION_270 -> 270
        else -> 0
    }
}
