package com.roomsplat.capture

import android.content.Context
import android.graphics.ImageFormat
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.os.Build
import android.util.Size
import kotlin.math.abs
import kotlin.math.atan
import kotlin.math.max

private const val TARGET_LONG_SIDE = 1920        // 2x the training size: enough to downscale, small enough to save fast
private const val MAX_FRAME_NS = 41_666_667L     // the photo stream must keep up 24 frames a second

/**
 * The back lenses this phone offers for scanning, each with the photo size it would give: the main lens through
 * ARCore, then any wider lens through Camera2, reached either by zooming the main camera out below 1x (Android 11
 * and later) or as a camera of its own. How far a phone lets you zoom out is CONTROL_ZOOM_RATIO_RANGE's lower end.
 */
fun findLenses(context: Context): List<LensOption> {
    val manager = context.getSystemService(CameraManager::class.java) ?: return emptyList()
    val back = manager.cameraIdList.filter {
        manager.getCameraCharacteristics(it).get(CameraCharacteristics.LENS_FACING) == CameraMetadata.LENS_FACING_BACK
    }
    val mainId = back.firstOrNull() ?: return emptyList()
    val main = manager.getCameraCharacteristics(mainId)
    val (mainH, mainV) = fieldOfView(main) ?: return emptyList()
    val lenses = mutableListOf(LensOption(mainId, 1f, 1f, mainH, mainV, 1920, 1440, orientation(main), ar = true))

    // wider lenses that are cameras of their own
    for (id in back.drop(1)) {
        val c = manager.getCameraCharacteristics(id)
        val (h, v) = fieldOfView(c) ?: continue
        val zoom = (Math.tan(Math.toRadians(mainH / 2.0)) / Math.tan(Math.toRadians(h / 2.0))).toFloat()
        if (zoom > 0.9f) continue
        val size = photoSize(c) ?: continue
        lenses += LensOption(id, zoom, 1f, h, v, size.width, size.height, orientation(c), corrects(c))
    }
    // the main camera zoomed out below 1x, which switches to its ultra-wide lens
    if (Build.VERSION.SDK_INT >= 30) {
        val lowest = main.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE)?.lower ?: 1f
        val size = photoSize(main)
        if (lowest < 0.9f && size != null && lenses.none { abs(it.zoom - lowest) < 0.05f }) {
            lenses += LensOption(mainId, lowest, lowest, zoomedFov(mainH, lowest), zoomedFov(mainV, lowest),
                size.width, size.height, orientation(main), corrects(main))
        }
    }
    return lenses
}

/** The lens's field of view in degrees, along the sensor's long and short sides, at 4:3. */
private fun fieldOfView(c: CameraCharacteristics): Pair<Float, Float>? {
    val focal = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.minOrNull() ?: return null
    val physical = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE) ?: return null
    val pixels = c.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE) ?: return null
    val active = c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE) ?: return null
    if (focal <= 0f || pixels.width <= 0) return null
    val wMm = physical.width * active.width() / pixels.width
    val hMm = physical.height * active.height() / pixels.height
    // a 4:3 photo spans the sensor's whole width, or its whole height if the sensor is wider than 4:3
    val w43 = minOf(wMm, hMm * 4 / 3)
    fun fov(mm: Float) = Math.toDegrees(2 * atan(mm / 2.0 / focal)).toFloat()
    return fov(w43) to fov(w43 * 3 / 4)
}

private fun orientation(c: CameraCharacteristics) = c.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90

private fun corrects(c: CameraCharacteristics): Boolean {
    if (Build.VERSION.SDK_INT < 28) return false
    val modes = c.get(CameraCharacteristics.DISTORTION_CORRECTION_AVAILABLE_MODES) ?: return false
    return modes.any { it != CameraMetadata.DISTORTION_CORRECTION_MODE_OFF }
}

/** The 4:3 YUV size to save photos at: the smallest at least TARGET_LONG_SIDE wide that keeps up, or the largest that does. */
internal fun photoSize(c: CameraCharacteristics): Size? {
    val map = c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP) ?: return null
    val fast = map.getOutputSizes(ImageFormat.YUV_420_888).orEmpty().filter {
        abs(it.width * 3 - it.height * 4) <= it.width / 50 &&
            map.getOutputMinFrameDuration(ImageFormat.YUV_420_888, it) <= MAX_FRAME_NS
    }
    return fast.filter { it.width >= TARGET_LONG_SIDE }.minByOrNull { it.width } ?: fast.maxByOrNull { it.width }
}

/** A 4:3 preview size up to 1440 wide. */
internal fun previewSize(c: CameraCharacteristics): Size {
    val map = c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
    return map?.getOutputSizes(SurfaceTexture::class.java).orEmpty()
        .filter { abs(it.width * 3 - it.height * 4) <= it.width / 50 && it.width <= 1440 }
        .maxByOrNull { max(it.width, it.height) } ?: Size(1440, 1080)
}
