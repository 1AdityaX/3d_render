package com.roomsplat.capture

import kotlin.math.PI
import kotlin.math.atan
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.tan

// Which of the phone's back lenses to scan with. Free of Android so it can be tested on its own.
//
// A wider lens sees more of the room in every photo: neighbouring photos share more, so the poses hold together on
// plain walls, and fewer photos cover the room. Its cost is detail: the training images are TRAIN_LONG_SIDE pixels
// wide whatever the lens, so a lens twice as wide puts half as many pixels on each degree of the room. Ultra-wide
// sensors are also smaller and noisier, which only matters when the room is dim.

const val TRAIN_LONG_SIDE = 960          // long side of the images the 3D model trains on (roomsplat/job.py)
private const val MIN_LONG_SIDE = 1440   // photos are downscaled at least 1.5x to the training size: sharper, less noise
private const val MAX_HFOV_DEG = 125f    // wider than this is fisheye: straight lines bend more than the pipeline undoes
private const val MIN_DETAIL = 0.5f      // keep at least half the detail per degree of the 1x lens
const val MAX_LIGHT_NEED = 0.5f          // seconds of exposure at ISO 100 the scene needs; 1/30 s at ISO 1600 = 0.53

/** One way of taking photos: a lens and the photo size it gives. [zoom] is relative to the main lens (0.5 = "0.5x"). */
data class LensOption(
    val cameraId: String,
    val zoom: Float,
    val zoomRatio: Float,            // the CONTROL_ZOOM_RATIO to request; 1 when the camera is this lens on its own
    val hfovDeg: Float,              // of the saved photo, along its long side
    val vfovDeg: Float,
    val width: Int,                  // saved photo size, in the sensor's orientation (long side first)
    val height: Int,
    val sensorOrientation: Int = 90,
    val distortionCorrected: Boolean = true,
    val ar: Boolean = false,         // photographed through ARCore, which tracks position but only uses the main lens
) {
    val label: String get() = (if (zoom >= 0.995f) "1x" else "%.1fx".format(zoom).replace(".0x", "x")) + if (ar) " AR" else ""
    /** Focal length in pixels of the saved photo, from the field of view. */
    val fx: Float get() = (width / 2f) / tan(hfovDeg / 2f * DEG).toFloat()
    val fy: Float get() = (height / 2f) / tan(vfovDeg / 2f * DEG).toFloat()
}

/** How a lens compares with the main lens, and whether it is good enough to scan with. */
data class LensRating(
    val option: LensOption,
    val view: Float,                 // how much more of the room one photo sees than with the 1x lens (by area)
    val detail: Float,               // pixels per degree at training size, as a share of the 1x lens's
    val problem: String?,            // why it is not used, or null
) {
    val usable get() = problem == null
    val summary: String
        get() = "${option.label}: ${option.hfovDeg.roundToInt()}° view" +
            (if (option.zoom < 0.995f) ", sees %.1f× more, keeps %d%% of the detail".format(view, (detail * 100).roundToInt()) else "")
}

private const val DEG = PI / 180

/** Field of view, in degrees, of a lens [zoom] times narrower than one with [fovDeg]. */
fun zoomedFov(fovDeg: Float, zoom: Float): Float = (2 * atan(tan(fovDeg / 2 * DEG) / zoom) / DEG).toFloat()

fun rateLenses(options: List<LensOption>): List<LensRating> {
    val main = options.firstOrNull { it.zoom in 0.995f..1.005f } ?: return emptyList()
    val mainArea = tan(main.hfovDeg / 2 * DEG) * tan(main.vfovDeg / 2 * DEG)
    return options.map { o ->
        val view = (tan(o.hfovDeg / 2 * DEG) * tan(o.vfovDeg / 2 * DEG) / mainArea).toFloat()
        val detail = main.hfovDeg / o.hfovDeg
        val problem = when {
            o.ar -> null      // ARCore chooses its own image size; it is the fallback that always works
            max(o.width, o.height) < MIN_LONG_SIDE -> "its photos are only ${max(o.width, o.height)} px wide"
            o.hfovDeg > MAX_HFOV_DEG -> "it is a fisheye (${o.hfovDeg.roundToInt()}°): straight lines would bend"
            !o.distortionCorrected && o.zoom < 0.995f -> "the phone cannot straighten its lines"
            detail < MIN_DETAIL -> "it keeps only ${(detail * 100).roundToInt()}% of the detail"
            else -> null
        }
        LensRating(o, view, detail, problem)
    }
}

/** The lens to scan with: the widest usable one. [tooDark] lists lenses found too dim to use in this room. */
fun pickLens(ratings: List<LensRating>, tooDark: Set<LensOption> = emptySet()): LensRating? =
    ratings.filter { it.usable && it.option !in tooDark }.minByOrNull { it.option.zoom }

/** Too dim for a lens wider than 1x: its smaller sensor would need a slow shutter (blur) or high ISO (noise). */
fun tooDarkForWide(exposureS: Float, iso: Int) = exposureS * iso / 100f > MAX_LIGHT_NEED
