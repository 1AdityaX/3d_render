package com.roomsplat.capture

import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

// Where the camera points and how far the phone has been carried, from the motion sensors alone. Used when the
// photos come from a lens ARCore cannot use. Free of Android so it can be tested on its own.

/**
 * Camera to world for a camera whose image is turned [cameraDeg] from the phone's natural (portrait) upright, as
 * Camera2's SENSOR_ORIENTATION or the display rotation give it. [deviceToWorld] is Android's rotation matrix
 * (row-major 3x3, world x east, y north, z up). [out] gets a column-major 4x4 in ARCore's conventions: world +Y up,
 * camera axes x right and y up in the image, looking along -z. The position is left at zero.
 */
fun cameraToWorld(deviceToWorld: FloatArray, cameraDeg: Int, out: FloatArray) {
    // the image's right and up edges, in the phone's axes (x right and y up in portrait, z out of the screen)
    val (rx, ry, ux, uy) = when (((cameraDeg % 360) + 360) % 360) {
        90 -> listOf(0f, -1f, 1f, 0f)
        180 -> listOf(-1f, 0f, 0f, -1f)
        270 -> listOf(0f, 1f, -1f, 0f)
        else -> listOf(1f, 0f, 0f, 1f)
    }
    val r = deviceToWorld
    // phone axes -> Android world (east, north, up) -> ARCore-style world (x east, y up, z south)
    fun world(dx: Float, dy: Float, dz: Float, col: Int) {
        val e = r[0] * dx + r[1] * dy + r[2] * dz
        val n = r[3] * dx + r[4] * dy + r[5] * dz
        val u = r[6] * dx + r[7] * dy + r[8] * dz
        out[col * 4] = e; out[col * 4 + 1] = u; out[col * 4 + 2] = -n; out[col * 4 + 3] = 0f
    }
    world(rx, ry, 0f, 0)
    world(ux, uy, 0f, 1)
    world(0f, 0f, 1f, 2)          // the back camera looks out of the phone's back, along -z
    out[12] = 0f; out[13] = 0f; out[14] = 0f; out[15] = 1f
}

/** A CamPose from a column-major camera-to-world matrix's rotation, at the given position. */
fun camPose(timeNs: Long, x: Float, y: Float, z: Float, m: FloatArray): CamPose {
    val m00 = m[0]; val m10 = m[1]; val m20 = m[2]
    val m01 = m[4]; val m11 = m[5]; val m21 = m[6]
    val m02 = m[8]; val m12 = m[9]; val m22 = m[10]
    val trace = m00 + m11 + m22
    val qx: Float; val qy: Float; val qz: Float; val qw: Float
    if (trace > 0f) {
        val s = sqrt(trace + 1f) * 2f
        qw = 0.25f * s; qx = (m21 - m12) / s; qy = (m02 - m20) / s; qz = (m10 - m01) / s
    } else if (m00 > m11 && m00 > m22) {
        val s = sqrt(1f + m00 - m11 - m22) * 2f
        qw = (m21 - m12) / s; qx = 0.25f * s; qy = (m01 + m10) / s; qz = (m02 + m20) / s
    } else if (m11 > m22) {
        val s = sqrt(1f + m11 - m00 - m22) * 2f
        qw = (m02 - m20) / s; qx = (m01 + m10) / s; qy = 0.25f * s; qz = (m12 + m21) / s
    } else {
        val s = sqrt(1f + m22 - m00 - m11) * 2f
        qw = (m10 - m01) / s; qx = (m02 + m20) / s; qy = (m12 + m21) / s; qz = 0.25f * s
    }
    return CamPose(timeNs, x, y, z, qx, qy, qz, qw)
}

/**
 * How far the phone has been carried, in metres, from its acceleration: steps are counted and each is taken as a
 * short indoor stride. A slow shuffle can be too gentle to count as steps; while the phone keeps moving without
 * steps, it is taken to drift along at a slow pace. Only differences matter: it says when the phone is somewhere
 * new, not where.
 */
class StepOdometer {
    var metres = 0.0; private set
    var steps = 0; private set
    private var lastNs = 0L
    private var lastStepNs = 0L
    private var cadenceS = 0.6f
    private var smooth = 0f         // acceleration, lightly smoothed
    private var activity = 0f       // acceleration, averaged over about half a second
    private var armed = true        // fell below the low mark since the last step

    /** One reading of linear acceleration (gravity removed), m/s^2, in any axes. */
    fun update(timeNs: Long, ax: Float, ay: Float, az: Float) {
        val a = sqrt(ax * ax + ay * ay + az * az)
        val dt = if (lastNs == 0L) 0f else ((timeNs - lastNs) / 1e9f).coerceIn(0f, 0.2f)
        lastNs = timeNs
        smooth += (a - smooth) * min(1f, dt / 0.06f)
        activity += (a - activity) * min(1f, dt / 0.5f)
        if (smooth < STEP_LOW) armed = true
        if (armed && smooth > STEP_HIGH && timeNs - lastStepNs > MIN_STEP_NS) {
            if (lastStepNs != 0L) {
                val gap = (timeNs - lastStepNs) / 1e9f
                if (gap < 2f) cadenceS += (gap - cadenceS) * 0.3f
            }
            lastStepNs = timeNs
            steps++
            armed = false
        }
        val sinceStep = (timeNs - lastStepNs) / 1e9f
        val speed = when {
            lastStepNs != 0L && sinceStep < max(0.8f, 1.3f * cadenceS) -> STRIDE_M / max(cadenceS, 0.35f)
            activity > SHUFFLE_ACTIVITY -> SHUFFLE_SPEED
            else -> 0f
        }
        metres += speed * dt
    }

    private companion object {
        const val STEP_HIGH = 1.1f          // m/s^2
        const val STEP_LOW = 0.5f
        const val MIN_STEP_NS = 280_000_000L
        const val STRIDE_M = 0.45f          // a short indoor step, often sideways
        const val SHUFFLE_ACTIVITY = 0.25f
        const val SHUFFLE_SPEED = 0.2f      // m/s
    }
}
