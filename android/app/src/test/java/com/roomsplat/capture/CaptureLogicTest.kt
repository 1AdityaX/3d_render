package com.roomsplat.capture

import com.roomsplat.capture.KeyframeSelector.Look
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

private const val FRAME_NS = 33_000_000L

/** A camera at (x, z), 1.5 m up, turned [yaw] degrees to the left of where the scan started and tilted [pitch] degrees up. */
private fun pose(frame: Int, x: Float = 0f, z: Float = 0f, yaw: Float = 0f, pitch: Float = 0f, y: Float = 1.5f): CamPose {
    val a = Math.toRadians(yaw.toDouble()) / 2
    val b = Math.toRadians(pitch.toDouble()) / 2
    // yaw about the world's up axis, then pitch about the camera's own x axis
    return CamPose(
        frame * FRAME_NS, x, y, z,
        (cos(a) * sin(b)).toFloat(), (sin(a) * cos(b)).toFloat(), (-sin(a) * sin(b)).toFloat(), (cos(a) * cos(b)).toFloat(),
    )
}

class CamPoseTest {
    @Test fun `looks where it is turned`() {
        assertEquals(0f, pose(0).pitch, 1e-4f)
        assertEquals(-PI.toFloat() / 2, pose(0).heading, 1e-4f)          // the starting direction is "up" on the map
        assertEquals(sin(Math.toRadians(-30.0)).toFloat(), pose(0, pitch = -30f).pitch, 1e-4f)
        assertEquals(PI.toFloat(), kotlin.math.abs(pose(0, yaw = 90f).heading), 1e-4f)   // turned left: left on the map
        assertEquals(0f, pose(0, yaw = 40f, pitch = -20f).roll, 1e-4f)
    }

    @Test fun `a quarter turn moves six of the twenty-four sectors`() {
        val start = pose(0, yaw = 5f).sector
        assertEquals(6, (start - pose(0, yaw = 95f).sector + SECTORS) % SECTORS)
    }

    @Test fun `rounds go by tilt`() {
        assertEquals(1, roundOf(pose(0)))
        assertEquals(1, roundOf(pose(0, pitch = -10f)))
        assertEquals(2, roundOf(pose(0, pitch = -25f)))
        assertEquals(0, roundOf(pose(0, pitch = 45f)))
    }
}

class PoseStreamTest {
    @Test fun `walking follows and gives a speed`() {
        val stream = PoseStream()
        for (i in 0..30) assertTrue(stream.follows(pose(i, x = i * 0.01f)))      // 1 cm a frame: 0.3 m/s
        assertEquals(0.3f, stream.moveRate, 0.02f)
        assertEquals(0f, stream.turnRate, 1e-3f)
    }

    @Test fun `a jump does not follow, and the stream carries on from where it landed`() {
        val stream = PoseStream()
        for (i in 0..5) assertTrue(stream.follows(pose(i, x = i * 0.01f)))
        assertFalse(stream.follows(pose(6, x = 8f)))
        assertEquals(0f, stream.moveRate, 0f)
        assertTrue(stream.follows(pose(7, x = 8.01f)))
        assertFalse(stream.follows(pose(8, x = -10845f, z = 36567f, y = -2652f)))     // seen in a real scan
        assertFalse(stream.follows(pose(9, x = 5.4f, z = 3.7f, y = 1.3f)))
        assertTrue(stream.follows(pose(10, x = 5.41f, z = 3.7f, y = 1.3f)))
    }

    @Test fun `nonsense and drifting through the ceiling do not follow`() {
        val stream = PoseStream()
        assertTrue(stream.follows(pose(0)))
        assertFalse(stream.follows(pose(1, x = Float.NaN)))
        assertFalse(stream.follows(pose(2)))               // coming back from it is a jump too
        var broke = false
        for (i in 3..300) if (!stream.follows(pose(i, y = 1.5f + (i - 2) * 0.02f))) broke = true   // 0.6 m/s upwards for ten seconds
        assertTrue(broke)
    }

    @Test fun `after lost tracking the first pose is taken as it comes`() {
        val stream = PoseStream()
        assertTrue(stream.follows(pose(0)))
        stream.reset()
        assertTrue(stream.follows(pose(40, x = 3f)))
    }
}

class KeyframeSelectorTest {
    /** Looks at one frame as the capture loop does; returns whether a photo was saved, and feeds its pose back. */
    private fun KeyframeSelector.frame(p: CamPose, sharpness: Float = 100f, smear: Float = 0f): Boolean {
        if (look(p, smear) == Look.YES && offer(sharpness)) kept = p
        if (!ready(p.timeNs)) return false
        turnOnly = saved(kept!!)
        return true
    }
    private var kept: CamPose? = null
    private var turnOnly = false

    @Test fun `the first photo is due at once and saved after the window`() {
        val s = KeyframeSelector()
        assertFalse(s.frame(pose(0)))
        var savedAt = -1
        for (i in 1..10) if (savedAt < 0 && s.frame(pose(i))) savedAt = i
        assertEquals(5, savedAt)       // the window is 150 ms: five frames
    }

    @Test fun `the sharpest frame of the window is the one kept`() {
        val s = KeyframeSelector()
        val sharpness = listOf(80f, 120f, 200f, 90f, 60f, 60f)
        var saved = false
        for (i in sharpness.indices) saved = s.frame(pose(i, x = i * 0.001f), sharpness[i]) || saved
        assertTrue(saved)
        assertEquals(2 * FRAME_NS, kept!!.timeNs)
    }

    private fun KeyframeSelector.takeFirst(at: CamPose = pose(0)) {
        for (i in 0..5) frame(CamPose(at.timeNs + i * FRAME_NS, at.x, at.y, at.z, 0f, 0f, 0f, 1f))
    }

    @Test fun `no photo until the camera has moved on`() {
        val s = KeyframeSelector()
        s.takeFirst()
        assertEquals(Look.NO, s.look(pose(10, x = 0.05f), 0f))
        assertEquals(Look.NO, s.look(pose(11, x = 0.02f, yaw = 15f), 0f))     // turned, but hardly moved
        assertEquals(Look.YES, s.look(pose(12, x = 0.11f), 0f))
        assertEquals(Look.YES, s.look(pose(13, x = 0.05f, yaw = 12f), 0f))    // turned and moved a little
    }

    @Test fun `turning without moving takes fewer photos and marks them`() {
        val s = KeyframeSelector()
        s.takeFirst()
        assertEquals(Look.NO, s.look(pose(10, yaw = 15f), 0f))
        var photos = 0
        for (i in 10..200) if (s.frame(pose(i, yaw = (i - 10) * 1f))) {      // 190 degrees at 30 degrees a second
            photos++
            assertTrue(turnOnly)
        }
        assertTrue("took $photos", photos in 6..9)                           // one per 20 degrees or so, not one per 10
    }

    @Test fun `walking marks photos as taken from a new place`() {
        val s = KeyframeSelector()
        s.takeFirst()
        var photos = 0
        for (i in 10..110) if (s.frame(pose(i, x = (i - 10) * 0.01f))) {     // one metre at 0.3 m/s
            photos++
            assertFalse(turnOnly)
        }
        assertTrue("took $photos", photos in 6..10)
    }

    @Test fun `a blurred frame is passed over, but not for ever`() {
        val s = KeyframeSelector()
        s.takeFirst()
        val fast = 0.006f        // more than twice the smear that is fine
        assertEquals(Look.TOO_FAST, s.look(pose(10, x = 0.2f), fast))
        assertEquals(Look.TOO_FAST, s.look(pose(15, x = 0.3f), fast))
        assertEquals(Look.YES, s.look(pose(40, x = 0.8f), fast))             // a second overdue: a soft photo beats a gap
        assertEquals(Look.YES, s.look(pose(41, x = 0.8f), 0.001f))
    }

    /** Two photos at normal sharpness, so that the selector knows what normal is. */
    private fun KeyframeSelector.takeTwo() {
        for (i in 0..5) frame(pose(i), 100f)
        for (i in 6..11) frame(pose(i, x = 0.2f), 100f)
    }

    @Test fun `a soft window runs on until a sharp frame comes`() {
        val s = KeyframeSelector()
        s.takeTwo()
        var savedAt = -1
        for (i in 20..80) {
            val sharpness = if (i < 32) 30f else 100f                        // out of focus for the first 0.4 s
            if (savedAt < 0 && s.frame(pose(i, x = 0.4f), sharpness)) savedAt = i
        }
        assertEquals(32, savedAt)
    }

    @Test fun `when every frame is soft, soft becomes normal and the photo is taken`() {
        val s = KeyframeSelector()
        s.takeTwo()
        var savedAt = -1
        for (i in 20..80) if (savedAt < 0 && s.frame(pose(i, x = 0.4f), 30f)) savedAt = i
        assertTrue("saved at $savedAt", savedAt in 30..40)                   // within two thirds of a second
    }

    @Test fun `a soft frame is not held for ever when no better one can be had`() {
        val s = KeyframeSelector()
        s.takeTwo()
        assertFalse(s.frame(pose(20, x = 0.4f), 30f))
        var savedAt = -1
        for (i in 21..80) if (savedAt < 0 && s.frame(pose(i, x = 0.4f), 100f, smear = 0.03f)) savedAt = i    // too fast to look at
        assertTrue("saved at $savedAt", savedAt in 56..58)                   // 1.2 s after it was due
        assertEquals(20 * FRAME_NS, kept!!.timeNs)
    }

    @Test fun `coming back to where a photo was taken is not a new photo`() {
        val s = KeyframeSelector()
        s.takeFirst()
        for (i in 10..20) s.frame(pose(i, x = 0.12f))
        assertEquals(Look.NO, s.look(pose(30, x = 0.01f), 0f))               // back at the first photo
        assertEquals(Look.YES, s.look(pose(31, x = 0.01f, yaw = 25f), 0f))   // same place, another direction
    }

    @Test fun `a jump is not movement, and photos are compared with the pose after it`() {
        val s = KeyframeSelector()
        s.takeFirst()
        val landed = pose(10, x = 8f)
        s.restart(landed)
        assertEquals(Look.NO, s.look(landed, 0f))
        assertEquals(Look.NO, s.look(pose(11, x = 8.05f), 0f))
        assertEquals(Look.YES, s.look(pose(12, x = 8.11f), 0f))
    }

    @Test fun `after lost tracking a photo is due at once, even where one was taken before`() {
        val s = KeyframeSelector()
        s.takeFirst()
        s.restart(null)
        assertEquals(Look.YES, s.look(pose(50), 0f))
    }

    @Test fun `stops at the photo limit`() {
        val s = KeyframeSelector()
        var photos = 0
        for (i in 0 until MAX_FRAMES * 12) if (s.frame(pose(i, x = i * 0.02f))) photos++
        assertEquals(MAX_FRAMES, photos)
    }
}

class TurnMonitorTest {
    @Test fun `turning round at arm's length is noticed after a third of a turn`() {
        val m = TurnMonitor()
        var noticedAt = -1
        for (i in 0..360) {
            val a = Math.toRadians(i.toDouble())
            m.update(pose(i, x = (0.35 * sin(a)).toFloat(), z = (-0.35 * cos(a)).toFloat(), yaw = -i.toFloat()))
            if (noticedAt < 0 && m.spinning) noticedAt = i
        }
        assertTrue("noticed at $noticedAt degrees", noticedAt in 95..125)
        assertTrue(m.spinning)
    }

    @Test fun `walking round the room facing its middle is fine`() {
        val m = TurnMonitor()
        for (i in 0..720) {      // twice round a circle 1.5 m across the middle
            val a = Math.toRadians(i.toDouble())
            m.update(pose(i, x = (1.5 * sin(a)).toFloat(), z = (-1.5 * cos(a)).toFloat(), yaw = 180f - i))
            assertFalse("at $i degrees", m.spinning)
        }
    }

    @Test fun `walking along walls and turning at the corners is fine`() {
        val m = TurnMonitor()
        var frame = 0
        var x = 0f
        var z = 0f
        for (side in 0 until 8) {
            val yaw = side * 90f
            val a = Math.toRadians(yaw.toDouble())
            repeat(100) {            // three metres, facing the same way
                x += (0.03 * cos(a)).toFloat()
                z -= (0.03 * sin(a)).toFloat()
                m.update(pose(frame++, x, z, yaw))
                assertFalse(m.spinning)
            }
            for (turn in 1..90) {    // then a quarter turn on the spot
                m.update(pose(frame++, x, z, yaw + turn))
                assertFalse("side $side, $turn degrees into the corner", m.spinning)
            }
        }
    }

    @Test fun `walking on after turning on the spot clears it`() {
        val m = TurnMonitor()
        for (i in 0..200) m.update(pose(i, yaw = i.toFloat()))
        assertTrue(m.spinning)
        for (i in 1..100) m.update(pose(200 + i, x = i * 0.03f, yaw = 200f))
        assertFalse(m.spinning)
    }
}

class SteadyTest {
    @Test fun `shows a value only after it has lasted`() {
        val s = Steady<Prompt>(500)
        assertNull(s.update(Prompt.TOO_FAST, 0))
        assertNull(s.update(Prompt.TOO_FAST, 400))
        assertNull(s.update(null, 450))                         // a blip: never shown
        assertNull(s.update(Prompt.TOO_FAST, 500))
        assertEquals(Prompt.TOO_FAST, s.update(Prompt.TOO_FAST, 1000))
        assertEquals(Prompt.TOO_FAST, s.update(null, 1200))     // and stays until its absence has lasted too
        assertNull(s.update(null, 1700))
    }
}

class VerdictTest {
    private val good = ScanStats(frames = 150, walked = 140, level = 24, low = 20)

    private fun titles(s: ScanStats) = assess(s).issues.map { it.title }

    @Test fun `stages follow the two rounds`() {
        assertEquals(Stage.ROUND_1, ScanStats(frames = 30, walked = 30, level = 12).stage)
        assertEquals(Stage.ROUND_2, ScanStats(frames = 80, walked = 80, level = 21, low = 3).stage)
        assertEquals(Stage.ROUND_2, ScanStats(frames = 40, walked = 40, level = 24, low = 24).stage)    // both rings full but too few photos
        assertEquals(Stage.DONE, good.stage)
    }

    @Test fun `a full scan is good`() {
        assertEquals(Grade.GOOD, assess(good).grade)
        assertTrue(assess(good).issues.isEmpty())
    }

    @Test fun `turning on the spot must be redone, and says so rather than blaming coverage`() {
        val spun = ScanStats(frames = 60, walked = 12, level = 7, low = 0)
        assertEquals(Grade.REDO, assess(spun).grade)
        assertEquals(listOf("Mostly turning on the spot", "No second round"), titles(spun))
    }

    @Test fun `too few photos must be redone`() {
        assertEquals(Grade.REDO, assess(ScanStats(frames = 12, walked = 12, level = 6)).grade)
    }

    @Test fun `no second round is usable`() {
        val s = good.copy(low = 0)
        assertEquals(Grade.USABLE, assess(s).grade)
        assertEquals(listOf("No second round"), titles(s))
    }

    @Test fun `half the room missing must be redone, a gap is usable`() {
        assertEquals(Grade.REDO, assess(good.copy(level = 10)).grade)
        assertEquals(Grade.USABLE, assess(good.copy(level = 17)).grade)
    }

    @Test fun `a phone that kept losing its place counts against the scan and its numbers`() {
        val s = good.copy(jumps = 31, longestLossS = 16)
        assertEquals(Grade.USABLE, assess(s).grade)
        assertEquals(listOf("The phone lost its place 31 times", "No photos for 16 seconds"), titles(s))
        assertFalse(s.measurable)
        assertTrue(good.copy(jumps = 1).measurable)
        assertEquals(Grade.GOOD, assess(good.copy(jumps = 1, longestLossS = 2)).grade)
    }
}
