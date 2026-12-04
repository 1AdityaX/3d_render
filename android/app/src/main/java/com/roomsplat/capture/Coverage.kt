package com.roomsplat.capture

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/**
 * Which directions around the phone the photos have covered, painted over the camera view like Polycam's scan
 * overlay: unseen directions are tinted, and the tint clears once photos from two different places have seen them.
 * Two places, because a 3D point seen from only one spot has no depth. Without a depth sensor the phone cannot know
 * where the room's surfaces are, so this tracks directions, not surfaces: walking round the room keeps it honest,
 * since the second sighting must come from somewhere else.
 *
 * Cells are COLS x ROWS in longitude and latitude (world +Y up). Directions above [TOP_DEG] (the ceiling) and below
 * [BOTTOM_DEG] (your feet) are not asked for.
 */
class CoverageMap {
    /** Per cell, row by row from the bottom: [UNSEEN], [SEEN_ONCE] or [COVERED]. Directions not asked for are COVERED. */
    val cells = ByteArray(COLS * ROWS)
    var version = 0; private set
    private val firstPlace = arrayOfNulls<CamPose>(COLS * ROWS)
    private val dirs = FloatArray(COLS * ROWS * 3)
    private val needed = BooleanArray(COLS * ROWS)
    private val neededCount: Int
    private var coveredCount = 0

    init {
        for (r in 0 until ROWS) {
            val lat = ((r + 0.5) / ROWS * PI - PI / 2)
            for (c in 0 until COLS) {
                val lon = (c + 0.5) / COLS * 2 * PI - PI
                val i = r * COLS + c
                dirs[i * 3] = (cos(lat) * cos(lon)).toFloat()
                dirs[i * 3 + 1] = sin(lat).toFloat()
                dirs[i * 3 + 2] = (cos(lat) * sin(lon)).toFloat()
                needed[i] = lat >= BOTTOM_DEG * PI / 180 && lat <= TOP_DEG * PI / 180
                cells[i] = if (needed[i]) UNSEEN else COVERED
            }
        }
        neededCount = needed.count { it }
    }

    /** Share of the asked-for directions that are covered, 0..1. */
    val share get() = coveredCount / neededCount.toFloat()

    fun clear() {
        for (i in cells.indices) {
            cells[i] = if (needed[i]) UNSEEN else COVERED
            firstPlace[i] = null
        }
        coveredCount = 0
        version++
    }

    /**
     * A photo was taken at [at], with camera-to-world [c2w] (column-major, camera looking along -z) and a view
     * reaching tan-angles [tanX] and [tanY] from its centre. Directions near the photo's edges are left for the next.
     */
    fun add(c2w: FloatArray, tanX: Float, tanY: Float, at: CamPose) {
        val limX = tanX * EDGE
        val limY = tanY * EDGE
        var changed = false
        for (i in cells.indices) {
            if (!needed[i] || cells[i] == COVERED) continue
            val x = dirs[i * 3]; val y = dirs[i * 3 + 1]; val z = dirs[i * 3 + 2]
            val ahead = -(c2w[8] * x + c2w[9] * y + c2w[10] * z)
            if (ahead <= 0.05f) continue
            val cx = (c2w[0] * x + c2w[1] * y + c2w[2] * z) / ahead
            val cy = (c2w[4] * x + c2w[5] * y + c2w[6] * z) / ahead
            if (cx > limX || cx < -limX || cy > limY || cy < -limY) continue
            val first = firstPlace[i]
            if (first == null) {
                firstPlace[i] = at
                cells[i] = SEEN_ONCE
                changed = true
            } else if (at.distanceTo(first) >= PLACE_M) {
                cells[i] = COVERED
                coveredCount++
                changed = true
            }
        }
        if (changed) version++
    }

    companion object {
        const val COLS = 64                 // powers of two: OpenGL ES 2 only wraps textures of those sizes
        const val ROWS = 32
        const val TOP_DEG = 30.0
        const val BOTTOM_DEG = -60.0
        const val UNSEEN: Byte = 0
        const val SEEN_ONCE: Byte = 110
        const val COVERED: Byte = -1        // 255 as a texture byte
        private const val EDGE = 0.85f
        private const val PLACE_M = 0.3f    // a second sighting must be from at least this far away
    }
}
