package com.roomsplat.capture.ui

import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.foundation.Canvas
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.unit.dp
import com.roomsplat.capture.SECTORS
import com.roomsplat.capture.Spot
import kotlin.math.hypot
import kotlin.math.max

/**
 * The scan seen from above, with the phone in the middle. The beam shows where it points; the dots are the places
 * photos were taken from; the rings fill in as each direction is photographed (outer: round 1, inner: round 2).
 */
@Composable
fun MiniMap(
    level: List<Boolean>, low: List<Boolean>, spots: List<Spot>,
    x: Float, z: Float, heading: Float,
    modifier: Modifier = Modifier,
) {
    val reach = spots.maxOfOrNull { hypot(it.x - x, it.z - z) } ?: 0f
    val metres by animateFloatAsState(max(1.5f, reach * 1.15f), label = "map scale")   // shown from the middle to the inner ring
    Canvas(modifier) {
        val radius = size.minDimension / 2
        drawCircle(Color.Black.copy(alpha = 0.55f), radius)

        val step = 360f / SECTORS
        fun ring(filled: List<Boolean>, color: Color, inset: Float, width: Float) {
            val box = Size(2 * (radius - inset), 2 * (radius - inset))
            filled.forEachIndexed { i, on ->
                drawArc(
                    if (on) color else Color.White.copy(alpha = 0.16f), startAngle = i * step + 1.5f, sweepAngle = step - 3f,
                    useCenter = false, topLeft = Offset(center.x - box.width / 2, center.y - box.height / 2), size = box, style = Stroke(width),
                )
            }
        }
        ring(level, Mint, 7.dp.toPx(), 8.dp.toPx())
        ring(low, Lilac, 18.dp.toPx(), 6.dp.toPx())

        val inner = radius - 26.dp.toPx()
        val degrees = Math.toDegrees(heading.toDouble()).toFloat()
        drawArc(
            Brush.radialGradient(listOf(Color.White.copy(alpha = 0.55f), Color.Transparent), center, inner),
            startAngle = degrees - 30f, sweepAngle = 60f, useCenter = true,
            topLeft = Offset(center.x - inner, center.y - inner), size = Size(2 * inner, 2 * inner),
        )
        val scale = inner / metres
        for (spot in spots) {
            val dx = (spot.x - x) * scale
            val dz = (spot.z - z) * scale
            if (hypot(dx, dz) > inner - 2.dp.toPx()) continue
            val color = when (spot.round) {
                1 -> Mint
                2 -> Lilac
                else -> Color.White.copy(alpha = 0.4f)
            }
            drawCircle(color, 2.dp.toPx(), Offset(center.x + dx, center.y + dz))
        }
        drawCircle(Color.White, 4.dp.toPx())
    }
}
