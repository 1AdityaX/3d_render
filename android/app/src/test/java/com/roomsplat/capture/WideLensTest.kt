package com.roomsplat.capture

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

/** Android's rotation matrix (row-major, phone axes -> east, north, up) for a phone held sideways, top to the left,
 * its back camera facing north, then tilted down by [downDeg]. */
private fun sidewaysFacingNorth(downDeg: Double = 0.0): FloatArray {
    // columns: where the phone's x (towards its top, now up), y (now west) and z (now south) point
    val t = Math.toRadians(downDeg)
    val x = doubleArrayOf(0.0, sin(t), cos(t))           // top of the phone tips forward as the camera looks down
    val y = doubleArrayOf(-1.0, 0.0, 0.0)
    val z = doubleArrayOf(0.0, -cos(t), sin(t))
    return FloatArray(9) { i -> (when (i % 3) { 0 -> x; 1 -> y; else -> z })[i / 3].toFloat() }
}

class CameraToWorldTest {
    @Test fun `sideways phone facing north looks along -z with nothing turned`() {
        val m = FloatArray(16)
        cameraToWorld(sidewaysFacingNorth(), 90, m)
        val identity = floatArrayOf(1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f)
        for (i in 0 until 16) assertEquals("element $i", identity[i], m[i], 1e-5f)
        val p = camPose(0, 0f, 0f, 0f, m)
        assertEquals(0f, p.pitch, 1e-5f)
        assertEquals(0f, p.roll, 1e-5f)
    }

    @Test fun `tilting down shows as negative pitch`() {
        val m = FloatArray(16)
        cameraToWorld(sidewaysFacingNorth(30.0), 90, m)
        assertEquals(-0.5f, camPose(0, 0f, 0f, 0f, m).pitch, 1e-4f)
        assertEquals(2, roundOf(camPose(0, 0f, 0f, 0f, m)))
    }

    @Test fun `a sensor mounted the other way round turns the image half a turn`() {
        val a = FloatArray(16)
        val b = FloatArray(16)
        cameraToWorld(sidewaysFacingNorth(), 90, a)
        cameraToWorld(sidewaysFacingNorth(), 270, b)
        for (i in 0 until 3) {
            assertEquals(-a[i], b[i], 1e-5f)            // image right flips
            assertEquals(-a[4 + i], b[4 + i], 1e-5f)    // image up flips
            assertEquals(a[8 + i], b[8 + i], 1e-5f)     // still looking the same way
        }
    }

    @Test fun `the quaternion matches the matrix for turned and tilted views`() {
        for (yaw in listOf(0.0, 50.0, 170.0, -120.0)) for (down in listOf(0.0, 25.0, 70.0)) {
            val r = sidewaysFacingNorth(down)
            // turn the whole phone about the vertical (east-north plane) by yaw
            val c = cos(Math.toRadians(yaw)).toFloat()
            val s = sin(Math.toRadians(yaw)).toFloat()
            val turned = FloatArray(9)
            for (col in 0 until 3) {
                val e = r[col]; val n = r[3 + col]
                turned[col] = c * e - s * n
                turned[3 + col] = s * e + c * n
                turned[6 + col] = r[6 + col]
            }
            val m = FloatArray(16)
            cameraToWorld(turned, 90, m)
            val p = camPose(0, 0f, 0f, 0f, m)
            // pitch is the viewing direction's height: minus the camera's z axis
            assertEquals(-m[9], p.pitch, 1e-4f)
            assertEquals(-sin(Math.toRadians(down)).toFloat(), p.pitch, 1e-4f)
            assertEquals(0f, p.roll, 1e-4f)
        }
    }
}

class StepOdometerTest {
    /** [seconds] of 50 Hz readings: a bounce of [peak] m/s^2 at [stepsPerS], plus a little hand tremor. */
    private fun walk(o: StepOdometer, seconds: Double, stepsPerS: Double, peak: Double, startNs: Long = 0L): Long {
        var t = startNs
        val n = (seconds * 50).toInt()
        repeat(n) { i ->
            val s = i / 50.0
            val bounce = peak * maxOf(0.0, sin(2 * PI * stepsPerS * s))
            val tremor = 0.05 * sin(2 * PI * 7 * s)
            o.update(t, (bounce + tremor).toFloat(), 0.02f, 0f)
            t += 20_000_000L
        }
        return t
    }

    @Test fun `counts steps while walking`() {
        val o = StepOdometer()
        walk(o, 6.0, 1.6, 2.5)
        assertEquals(9.6, o.steps.toDouble(), 1.5)
        assertTrue("walked ${o.metres} m", o.metres in 3.0..5.5)
    }

    @Test fun `standing still goes nowhere`() {
        val o = StepOdometer()
        walk(o, 6.0, 1.6, 0.0)
        assertEquals(0, o.steps)
        assertEquals(0.0, o.metres, 0.01)
    }

    @Test fun `a gentle shuffle still moves on slowly`() {
        val o = StepOdometer()
        walk(o, 6.0, 1.2, 0.9)          // too soft to count as steps
        assertEquals(0, o.steps)
        assertTrue("shuffled ${o.metres} m", o.metres in 0.4..1.5)
    }

    @Test fun `stops adding once the walking stops`() {
        val o = StepOdometer()
        var t = walk(o, 4.0, 1.6, 2.5)
        val walked = o.metres
        t = walk(o, 2.0, 1.6, 0.0, t)
        val settled = o.metres
        assertTrue("added ${settled - walked} m after the last step", settled - walked < 0.8)   // about a stride
        walk(o, 3.0, 1.6, 0.0, t)
        assertEquals(settled, o.metres, 1e-6)
    }
}

class CoverageMapTest {
    private val northLevel = FloatArray(16).also { cameraToWorld(sidewaysFacingNorth(), 90, it) }
    private fun at(metres: Float) = camPose(0, metres, 0f, 0f, northLevel)

    @Test fun `directions need a second look from somewhere else`() {
        val map = CoverageMap()
        val notAskedFor = map.cells.count { it == CoverageMap.COVERED }
        map.add(northLevel, 1.4f, 1f, at(0f))
        val seen = map.cells.count { it == CoverageMap.SEEN_ONCE }
        assertTrue("seen $seen cells", seen > 50)
        assertEquals(0f, map.share, 0f)

        map.add(northLevel, 1.4f, 1f, at(0.1f))       // barely moved: the same viewpoint
        assertEquals(0f, map.share, 0f)

        map.add(northLevel, 1.4f, 1f, at(0.6f))
        assertEquals(seen, map.cells.count { it == CoverageMap.COVERED } - notAskedFor)
        assertTrue(map.share > 0.1f && map.share < 0.5f)
    }

    @Test fun `ceiling and feet are never asked for`() {
        val map = CoverageMap()
        val row = { lat: Double -> ((lat + 90) / 180 * CoverageMap.ROWS).toInt() }
        for (c in 0 until CoverageMap.COLS) {
            assertEquals(CoverageMap.COVERED, map.cells[row(70.0) * CoverageMap.COLS + c])
            assertEquals(CoverageMap.COVERED, map.cells[row(-80.0) * CoverageMap.COLS + c])
            assertEquals(CoverageMap.UNSEEN, map.cells[row(0.0) * CoverageMap.COLS + c])
        }
    }

    @Test fun `looking all the way round from two places covers the band`() {
        val map = CoverageMap()
        for (place in listOf(0f, 1f)) for (yaw in 0 until 360 step 20) for (down in listOf(0.0, 35.0)) {
            val r = sidewaysFacingNorth(down)
            val c = cos(Math.toRadians(yaw.toDouble())).toFloat()
            val s = sin(Math.toRadians(yaw.toDouble())).toFloat()
            val turned = FloatArray(9)
            for (col in 0 until 3) {
                turned[col] = c * r[col] - s * r[3 + col]
                turned[3 + col] = s * r[col] + c * r[3 + col]
                turned[6 + col] = r[6 + col]
            }
            val m = FloatArray(16)
            cameraToWorld(turned, 90, m)
            map.add(m, 1.4f, 1.05f, camPose(0, place, 0f, 0f, m))
        }
        assertEquals(1f, map.share, 0.02f)
    }
}

class LensTest {
    private val main = LensOption("0", 1f, 1f, 70f, 55f, 1920, 1440, ar = true)
    private fun wide(zoom: Float, width: Int = 1920, corrected: Boolean = true) =
        LensOption("2", zoom, 1f, zoomedFov(70f, zoom), zoomedFov(55f, zoom), width, width * 3 / 4, distortionCorrected = corrected)

    @Test fun `zooming out to half widens the view to about 109 degrees`() {
        assertEquals(108.9f, zoomedFov(70f, 0.5f), 0.2f)
        assertEquals(70f, zoomedFov(70f, 1f), 1e-3f)
    }

    @Test fun `half zoom sees four times as much and keeps about two thirds of the detail`() {
        val r = rateLenses(listOf(main, wide(0.5f)))
        assertEquals(4f, r[1].view, 0.01f)
        assertEquals(0.64f, r[1].detail, 0.01f)
        assertNull(r[1].problem)
        assertEquals(0.5f, pickLens(r)!!.option.zoom, 0f)
        assertEquals("0.5x", r[1].option.label)
        assertEquals("1x AR", r[0].option.label)
    }

    @Test fun `too wide, too small or uncorrected lenses are passed over`() {
        val r = rateLenses(listOf(main, wide(0.3f), wide(0.5f, width = 1280), wide(0.6f, corrected = false)))
        assertTrue(r.drop(1).all { !it.usable })
        assertTrue(pickLens(r)!!.option.ar)
    }

    @Test fun `the widest usable lens wins, unless the room is too dim for it`() {
        val half = wide(0.5f)
        val r = rateLenses(listOf(main, wide(0.6f), half))
        assertEquals(half, pickLens(r)!!.option)
        assertEquals(0.6f, pickLens(r, setOf(half))!!.option.zoom, 0f)
        assertTrue(pickLens(r, setOf(half, r[1].option))!!.option.ar)
    }

    @Test fun `light check`() {
        assertTrue(tooDarkForWide(1f / 30, 1600))
        assertFalse(tooDarkForWide(1f / 60, 800))
        assertFalse(tooDarkForWide(1f / 30, 1000))
    }

    @Test fun `focal length in pixels follows the field of view`() {
        assertEquals(960f / kotlin.math.tan(Math.toRadians(35.0)).toFloat(), main.fx, 0.5f)
        assertTrue(abs(wide(0.5f).fx * 2 - main.fx) < 1f)     // twice as wide in tan: half the focal length
    }
}
