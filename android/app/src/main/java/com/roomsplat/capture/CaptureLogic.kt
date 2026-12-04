package com.roomsplat.capture

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.min
import kotlin.math.sqrt

// The decisions of a scan, free of Android and ARCore so they can be tested on their own:
// which camera frames become photos, what to tell the user, and how good the result is.

const val SECTORS = 24                  // directions around the room, 15 degrees each
const val MIN_FRAMES = 20               // fewer photos than this cannot make a tour
const val GOOD_FRAMES = 60
const val MAX_FRAMES = 400
const val ROUND_1_SECTORS = 20          // directions photographed at eye level before round 1 counts as done
const val ROUND_2_SECTORS = 14          // the same for round 2, looking down
const val LOW_PITCH = -0.26f            // looking down by 15 degrees or more counts for round 2
private const val HIGH_PITCH = 0.5f     // looking up by 30 degrees or more is the ceiling: counts for neither

private const val STEP_M = 0.10f        // a new photo after moving this far ...
private const val TURN_RAD = 0.175f     // ... or turning 10 degrees while also moving a little ...
private const val PIVOT_RAD = 0.35f     // ... or turning 20 degrees without moving
private const val TURN_ONLY_M = 0.04f   // less movement than this since the last photo adds no new viewpoint
private const val DUPLICATE_M = 0.05f   // a photo this close to an earlier one, pointing within DUPLICATE_RAD of it, is a repeat
private const val DUPLICATE_RAD = 0.14f
private const val SMEAR_OK = 0.0026f    // radians the scene may sweep during the exposure: about 4 pixels of a 1920 wide photo
private const val WINDOW_NS = 150_000_000L    // once a photo is due, the sharpest frame of this long is taken
private const val SETTLE_NS = 1_200_000_000L  // a photo this long overdue is saved from the best frame there is, soft or not
private const val MAX_MOVE_RATE = 3f          // metres per second; ARCore reporting more is a jump, not movement
private const val MAX_TURN_RATE = 12.5f       // radians per second
private const val MAX_CLIMB_M = 1.5f          // nobody's phone rises or sinks this far while walking round a room
private const val SPIN_TURN = 1.75f           // radians (100 degrees) of turning ...
private const val SPIN_M_PER_RAD = 0.5f       // ... with less walking than this per radian is turning on the spot

/** Where the camera is and how it is turned in one ARCore frame (world axes: y up, metres). */
class CamPose(
    val timeNs: Long,
    val x: Float, val y: Float, val z: Float,
    private val qx: Float, private val qy: Float, private val qz: Float, private val qw: Float,
) {
    /** How far the camera looks up (+) or down (-): the vertical part of its viewing direction. */
    val pitch = -2f * (qy * qz - qw * qx)
    /** Direction the camera faces as an angle on the floor plan; -90 degrees is where the scan started. */
    val heading = atan2(-(1f - 2f * (qx * qx + qy * qy)), -2f * (qx * qz + qw * qy))
    /** Near zero when the long side of the photo is level, near one when the phone is held upright. */
    val roll = abs(2f * (qx * qy + qw * qz))

    val sector: Int get() = (((heading + 2 * PI) % (2 * PI)) / (2 * PI) * SECTORS).toInt().coerceIn(0, SECTORS - 1)

    fun distanceTo(o: CamPose): Float {
        val dx = x - o.x; val dy = y - o.y; val dz = z - o.z
        return sqrt(dx * dx + dy * dy + dz * dz)
    }

    fun angleTo(o: CamPose): Float = 2f * acos(min(1f, abs(qx * o.qx + qy * o.qy + qz * o.qz + qw * o.qw)))
}

/** How far the scene sweeps across the photo while the shutter is open, in radians. */
fun smear(turnRate: Float, moveRate: Float, exposureS: Float, sceneDistanceM: Float) =
    (turnRate + moveRate / sceneDistanceM) * exposureS

/** The camera's speed from one frame to the next, and whether ARCore's poses still hang together. */
class PoseStream {
    var turnRate = 0f; private set      // radians per second
    var moveRate = 0f; private set      // metres per second
    private var prev: CamPose? = null
    private var startY = 0f

    /** Tracking was lost: the next pose starts a new stretch. */
    fun reset() {
        prev = null
        turnRate = 0f
        moveRate = 0f
    }

    /**
     * Takes the next tracked pose. False if it does not follow from the one before: ARCore sometimes reports
     * the camera metres away from one frame to the next, or drifting through the ceiling, while still claiming to
     * track. Poses before and after such a jump cannot be compared, so a new stretch starts at this pose.
     */
    fun follows(p: CamPose): Boolean {
        val last = prev
        prev = p
        if (last == null) {
            startY = p.y
            return true
        }
        val dt = (p.timeNs - last.timeNs) / 1e9f
        if (dt <= 0f) return true
        val move = p.distanceTo(last) / dt
        val turn = p.angleTo(last) / dt
        // written so that a NaN from ARCore fails the test too
        if (!(move <= MAX_MOVE_RATE && turn <= MAX_TURN_RATE && abs(p.y - startY) <= MAX_CLIMB_M)) {
            startY = p.y
            turnRate = 0f
            moveRate = 0f
            return false
        }
        moveRate = (moveRate + move) / 2
        turnRate = (turnRate + turn) / 2
        return true
    }
}

/**
 * Chooses which camera frames become photos. A photo is due once the camera has moved on from the last one;
 * frames are then looked at while the camera is steady enough, and the sharpest of a short window is kept.
 */
class KeyframeSelector {
    enum class Look { NO, TOO_FAST, YES }

    private val taken = ArrayList<CamPose>()
    private var stretchStart = 0             // photos before this index are from before a jump: not comparable
    private var anchor: CamPose? = null      // where the next photo's distance is measured from
    private val recent = ArrayDeque<Float>() // sharpness of the frames looked at lately
    private var dueSinceNs = 0L
    private var windowEndNs = 0L
    private var best = -1f

    /** Should this frame's image be looked at? [smear] is the motion blur it would have, see [smear]. */
    fun look(p: CamPose, smear: Float): Look {
        if (taken.size >= MAX_FRAMES || !due(p)) {
            if (best < 0f) dueSinceNs = 0L
            return Look.NO
        }
        if (dueSinceNs == 0L) dueSinceNs = p.timeNs
        // the longer a photo is overdue the more blur is accepted: a soft photo is better than a gap
        val waitedS = (p.timeNs - dueSinceNs) / 1e9f
        if (smear > SMEAR_OK * (1f + 2f * waitedS)) return Look.TOO_FAST
        if (windowEndNs == 0L) windowEndNs = p.timeNs + WINDOW_NS
        return Look.YES
    }

    /** Reports the sharpness of a looked-at frame. True if it is the best so far: the caller keeps its image. */
    fun offer(sharpness: Float): Boolean {
        recent.addLast(sharpness)
        if (recent.size > 30) recent.removeFirst()
        if (sharpness <= best) return false
        best = sharpness
        return true
    }

    /** True when the kept image should be saved now. A window whose best frame is soft (out of focus) runs on. */
    fun ready(nowNs: Long): Boolean {
        if (best < 0f || nowNs < windowEndNs) return false
        val typical = recent.sorted()[recent.size / 2]
        return recent.size < 5 || best >= 0.6f * typical || nowNs - dueSinceNs >= SETTLE_NS
    }

    /** The kept image, taken at [p], was saved. True if the camera only turned to get there, without moving. */
    fun saved(p: CamPose): Boolean {
        val turnOnly = anchor?.let { p.distanceTo(it) < TURN_ONLY_M } ?: false
        taken += p
        anchor = p
        closeWindow()
        return turnOnly
    }

    /**
     * Poses from here on cannot be compared with earlier ones. After a jump, [from] is the pose right after it, so
     * the jump itself does not count as movement; after lost tracking it is null and a photo is due at once.
     */
    fun restart(from: CamPose?) {
        stretchStart = taken.size
        anchor = from
        closeWindow()
    }

    private fun closeWindow() {
        dueSinceNs = 0L
        windowEndNs = 0L
        best = -1f
    }

    private fun due(p: CamPose): Boolean {
        val from = anchor ?: return true
        val move = p.distanceTo(from)
        val turn = p.angleTo(from)
        if (move < STEP_M && !(turn >= TURN_RAD && move >= TURN_ONLY_M) && turn < PIVOT_RAD) return false
        for (i in stretchStart until taken.size) {
            if (p.distanceTo(taken[i]) < DUPLICATE_M && p.angleTo(taken[i]) < DUPLICATE_RAD) return false
        }
        return true
    }
}

/** Notices the commonest mistake: standing in one place and turning round, which shows the room from one point only. */
class TurnMonitor {
    private class Mark(val timeNs: Long, val turned: Float, val walked: Float)

    private val marks = ArrayDeque<Mark>()
    private var last: CamPose? = null
    private var turned = 0f     // heading since the start, radians, not wrapped
    private var walked = 0f
    var spinning = false; private set

    fun reset() {
        marks.clear()
        last = null
        turned = 0f
        walked = 0f
        spinning = false
    }

    fun update(p: CamPose) {
        if (abs(p.pitch) > 0.9f) return                 // facing the floor or ceiling: heading means nothing
        val from = last
        if (from != null) {
            var turn = p.heading - from.heading
            if (turn > PI) turn -= (2 * PI).toFloat() else if (turn < -PI) turn += (2 * PI).toFloat()
            val step = p.distanceTo(from)
            if (step < 0.01f && abs(turn) < 0.035f) return   // hand tremor
            turned += turn
            walked += step
        }
        last = p
        marks.addLast(Mark(p.timeNs, turned, walked))
        // keep the shortest recent stretch over which the heading changed by SPIN_TURN
        while (marks.size > 2 && (abs(turned - marks[1].turned) >= SPIN_TURN || p.timeNs - marks[0].timeNs > 20_000_000_000L)) {
            marks.removeFirst()
        }
        val start = marks.first()
        val turn = abs(turned - start.turned)
        spinning = turn >= SPIN_TURN && walked - start.walked < SPIN_M_PER_RAD * turn
    }
}

/** Passes a value on only once it has stayed the same for a while, so on-screen prompts do not flicker. */
class Steady<T : Any>(private val holdNs: Long) {
    private var shown: T? = null
    private var candidate: T? = null
    private var sinceNs = 0L

    fun update(value: T?, nowNs: Long): T? {
        if (value != candidate) {
            candidate = value
            sinceNs = nowNs
        }
        if (nowNs - sinceNs >= holdNs) shown = candidate
        return shown
    }
}

/** Which round a photo counts for: 1 at eye level, 2 looking down, 0 for the ceiling. */
fun roundOf(p: CamPose) = when {
    p.pitch <= LOW_PITCH -> 2
    p.pitch < HIGH_PITCH -> 1
    else -> 0
}

/** What is wrong right now and what to do about it. */
enum class Prompt(val title: String, val detail: String) {
    LOST("Lost track of the room", "Go back to where you were and hold still"),
    LOST_FAST("Lost track of the room", "You moved too fast. Go back to where you were and hold still"),
    LOST_BLANK("Lost track of the room", "Point at furniture or the floor where you just were"),
    LOST_DARK("Lost track of the room", "It is too dark here. Turn on more lights"),
    JUMPY("The phone keeps losing its place", "Move slower and keep furniture in view"),
    TOO_FAST("Slow down", "Fast movement blurs the photos"),
    TOO_DARK("Too dark", "Turn on the lights or open the curtains"),
    UPRIGHT("Turn the phone sideways", "Hold it wide, as for a landscape photo"),
    TOO_CLOSE("Too close", "Step back from the wall or furniture"),
    BLANK("Nothing to see here", "Keep furniture or the floor in view, not a bare wall"),
    TOO_HIGH("Pointing too high", "Aim at the room, not the ceiling"),
    SPINNING("You are turning on the spot", "Step sideways along the wall instead"),
    TILT_DOWN("Tilt the phone down", "The floor should fill the lower half of the screen"),
}

enum class Stage { ROUND_1, ROUND_2, DONE }

/** What a scan amounts to. [level] and [low] count the directions (of [SECTORS]) photographed in each round. */
data class ScanStats(
    val frames: Int = 0,
    val walked: Int = 0,          // photos taken from a new place, not by turning on the spot
    val level: Int = 0,
    val low: Int = 0,
    val jumps: Int = 0,           // times ARCore's position jumped
    val longestLossS: Int = 0,    // longest stretch without tracking, so without photos
) {
    val stage
        get() = when {
            level < ROUND_1_SECTORS -> Stage.ROUND_1
            low < ROUND_2_SECTORS || frames < GOOD_FRAMES -> Stage.ROUND_2
            else -> Stage.DONE
        }

    /** False when the phone lost its place so often that its distances and directions are not worth showing. */
    val measurable get() = jumps < 3
}

enum class Grade { GOOD, USABLE, REDO }

class Issue(val title: String, val fix: String, val serious: Boolean)

class Verdict(val issues: List<Issue>) {
    val grade = when {
        issues.any { it.serious } -> Grade.REDO
        issues.isNotEmpty() -> Grade.USABLE
        else -> Grade.GOOD
    }
}

fun assess(s: ScanStats) = Verdict(buildList {
    if (s.frames < MIN_FRAMES) {
        add(Issue("Only ${s.frames} photos", "A tour needs at least $MIN_FRAMES, and 80 to 200 for a good one. Walk the whole way round the room.", true))
    } else if (s.frames < GOOD_FRAMES) {
        add(Issue("Few photos (${s.frames})", "80 to 200 give a detailed tour. Go round the room once more, slowly.", false))
    }
    if (s.frames >= MIN_FRAMES && s.walked * 2 < s.frames) {
        add(Issue("Mostly turning on the spot", "The room must be seen from many places. Step sideways along the walls instead of turning round in one place.", true))
    } else if (s.level < SECTORS / 2) {
        add(Issue("Most of the room is missing", "Walk the full loop along the walls until the outer ring is full.", true))
    } else if (s.level < ROUND_1_SECTORS) {
        add(Issue("Part of the room is missing", "Finish the loop: keep going until the outer ring is full.", false))
    }
    if (s.low < ROUND_2_SECTORS) {
        add(Issue(
            if (s.low == 0) "No second round" else "Second round not finished",
            "Go round again with the phone lower and tilted down. Without it the floor and the lower half of the furniture come out with holes.",
            false,
        ))
    }
    if (!s.measurable) {
        add(Issue(
            "The phone lost its place ${s.jumps} times",
            "Move slower, turn on more lights and keep furniture in view. If it keeps happening, this phone may be weak at following its own movement.",
            false,
        ))
    }
    if (s.longestLossS >= 4) {
        add(Issue(
            "No photos for ${s.longestLossS} seconds",
            "The phone lost track of the room, so part of it may be missing. When that happens, go back to where you were and hold still.",
            false,
        ))
    }
})
