package com.roomsplat.capture.ui

import androidx.activity.compose.BackHandler
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Close
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.RoundRect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathMeasure
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.rotate
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import com.roomsplat.capture.SECTORS
import com.roomsplat.capture.Spot
import kotlinx.coroutines.launch
import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin

private class GuidePage(val title: String, val text: String, val picture: @Composable (t: Float) -> Unit)

private val pages = listOf(
    GuidePage(
        "Walk around the room",
        "Stand near a wall, face into the room and step sideways along the walls until you are back where you started. " +
            "Do not stand in the middle and turn round: the room has to be seen from many places.",
    ) { WalkNotSpin(it) },
    GuidePage(
        "Hold the phone sideways, move slowly",
        "Use both hands and take about one small step a second. The photos are taken for you. " +
            "If the app says Slow down, they are coming out blurred.",
    ) { PhoneSideways(it) },
    GuidePage(
        "Go round twice",
        "Round 1: phone at eye level, pointing straight ahead. Round 2: phone at chest height, tilted down, " +
            "so the floor and the lower half of the furniture are seen too.",
    ) { TwoRounds(it) },
    GuidePage(
        "Bright room, furniture in view",
        "Turn on all the lights and open the curtains. Keep furniture or the floor in the picture: " +
            "bare walls, windows and mirrors give the app nothing to hold on to. Ask people and pets to wait outside.",
    ) { ThingsInView() },
    GuidePage(
        "Fill both rings",
        "A blue veil covers what still needs photos and clears once two places have seen it. The map in the corner shows " +
            "which directions are photographed: the outer ring is round 1, the inner ring round 2. When both are full the app " +
            "tells you to finish. A good scan takes one to two minutes.",
    ) { MapDemo(it) },
)

/** The how-to-scan guide: a few pages to swipe through. [onDone] is the button on the last page, [onClose] leaving early. */
@Composable
fun GuideScreen(doneLabel: String, onDone: () -> Unit, onClose: () -> Unit) {
    BackHandler(onBack = onClose)
    val pager = rememberPagerState { pages.size }
    val scope = rememberCoroutineScope()
    val last = pager.currentPage == pages.lastIndex
    val t by rememberInfiniteTransition(label = "guide").animateFloat(0f, 1f, infiniteRepeatable(tween(7000, easing = LinearEasing)), label = "t")
    Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
        Column(Modifier.safeDrawingPadding()) {
            Row(Modifier.fillMaxWidth().padding(start = 24.dp, end = 12.dp, top = 8.dp), verticalAlignment = Alignment.CenterVertically) {
                Text("How to scan", Modifier.weight(1f), style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                TextButton(onClose) { Text(if (last) "Close" else "Skip") }
            }
            HorizontalPager(pager, Modifier.weight(1f)) { Page(pages[it], t) }
            Row(Modifier.fillMaxWidth().padding(horizontal = 24.dp, vertical = 16.dp), verticalAlignment = Alignment.CenterVertically) {
                Row(Modifier.weight(1f), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    repeat(pages.size) {
                        val on = it == pager.currentPage
                        Box(
                            Modifier.height(8.dp).width(if (on) 22.dp else 8.dp).clip(CircleShape)
                                .background(if (on) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.outline),
                        )
                    }
                }
                Button(
                    { if (last) onDone() else scope.launch { pager.animateScrollToPage(pager.currentPage + 1) } },
                    Modifier.height(52.dp).widthIn(min = 132.dp),
                ) { Text(if (last) doneLabel else "Next", fontWeight = FontWeight.SemiBold) }
            }
        }
    }
}

@Composable
private fun Page(page: GuidePage, t: Float) {
    BoxWithConstraints(Modifier.fillMaxSize().padding(horizontal = 24.dp)) {
        if (maxWidth > maxHeight) {     // sideways, as on the camera screen
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(24.dp)) {
                Box(Modifier.weight(1f).fillMaxHeight(), contentAlignment = Alignment.Center) { page.picture(t) }
                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(10.dp)) { Words(page, TextAlign.Start) }
            }
        } else {
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                Box(Modifier.weight(1f).fillMaxWidth().padding(bottom = 36.dp), contentAlignment = Alignment.BottomCenter) { page.picture(t) }
                // the same height on every page, so the words do not jump when swiping
                Column(Modifier.height(220.dp), verticalArrangement = Arrangement.spacedBy(12.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                    Words(page, TextAlign.Center)
                }
                Spacer(Modifier.weight(0.2f))
            }
        }
    }
}

@Composable
private fun Words(page: GuidePage, align: TextAlign) {
    Text(page.title, style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.SemiBold, textAlign = align)
    Text(page.text, style = MaterialTheme.typography.bodyLarge, color = MaterialTheme.colorScheme.onSurfaceVariant, textAlign = align)
}

@Composable
private fun Caption(good: Boolean, text: String) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Icon(if (good) Icons.Filled.Check else Icons.Filled.Close, null, Modifier.size(18.dp), tint = if (good) Mint else RecordRed)
        Spacer(Modifier.width(4.dp))
        Text(text, style = MaterialTheme.typography.labelLarge)
    }
}

/** Two rooms from above: walking the loop along the walls, and turning round in the middle. */
@Composable
fun WalkNotSpin(t: Float, modifier: Modifier = Modifier) {
    Row(modifier.widthIn(max = 420.dp), horizontalArrangement = Arrangement.spacedBy(16.dp)) {
        Column(Modifier.weight(1f), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Room(spin = false, t)
            Caption(true, "Step along the walls")
        }
        Column(Modifier.weight(1f), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Room(spin = true, t)
            Caption(false, "Turn on the spot")
        }
    }
}

@Composable
private fun Room(spin: Boolean, t: Float) {
    val floor = MaterialTheme.colorScheme.surfaceContainer
    val wall = MaterialTheme.colorScheme.outline
    val furniture = MaterialTheme.colorScheme.surfaceContainerHighest
    Canvas(Modifier.fillMaxWidth().aspectRatio(1f)) {
        val w = size.width
        val corner = CornerRadius(w * 0.06f)
        drawRoundRect(floor, cornerRadius = corner)
        drawRoundRect(wall, cornerRadius = corner, style = Stroke(2.dp.toPx()))
        drawRoundRect(furniture, Offset(w * 0.30f, w * 0.27f), Size(w * 0.40f, w * 0.12f), CornerRadius(w * 0.03f))   // a sofa
        drawCircle(furniture, w * 0.07f, Offset(w * 0.5f, w * 0.72f))                                                 // and a table
        if (spin) {
            val at = Offset(w * 0.5f, w * 0.53f)
            beam(at, t * 360f, w * 0.34f, RecordRed)
            drawArc(
                RecordRed, startAngle = t * 360f - 250f, sweepAngle = 250f, useCenter = false,
                topLeft = at - Offset(w * 0.06f, w * 0.06f), size = Size(w * 0.12f, w * 0.12f), style = Stroke(2.dp.toPx(), cap = StrokeCap.Round),
            )
            drawCircle(Color.White, 4.dp.toPx(), at)
        } else {
            val loop = Path().apply { addRoundRect(RoundRect(Rect(w * 0.13f, w * 0.13f, w * 0.87f, w * 0.87f), CornerRadius(w * 0.12f))) }
            val measure = PathMeasure().apply { setPath(loop, false) }
            val walked = measure.length * t
            drawPath(Path().also { measure.getSegment(0f, walked, it) }, Mint, style = Stroke(3.dp.toPx(), cap = StrokeCap.Round))
            val every = measure.length / 16
            var d = 0f
            while (d <= walked) {
                drawCircle(Color.White, 1.5.dp.toPx(), measure.getPosition(d))
                d += every
            }
            val at = measure.getPosition(walked)
            beam(at, Math.toDegrees(atan2(center.y - at.y, center.x - at.x).toDouble()).toFloat(), w * 0.34f, Mint)
            drawCircle(Color.White, 4.dp.toPx(), at)
        }
    }
}

/** What the camera sees, as a fan of light from [at] towards [degrees]. */
private fun DrawScope.beam(at: Offset, degrees: Float, reach: Float, colour: Color) = drawArc(
    Brush.radialGradient(listOf(colour.copy(alpha = 0.7f), Color.Transparent), at, reach),
    startAngle = degrees - 28f, sweepAngle = 56f, useCenter = true,
    topLeft = at - Offset(reach, reach), size = Size(2 * reach, 2 * reach),
)

/** A phone turning from upright to sideways, then gliding slowly along. */
@Composable
private fun PhoneSideways(t: Float) {
    Canvas(Modifier.size(240.dp, 200.dp)) {
        val turn = min(1f, t * 4f)
        val glide = if (t < 0.25f) 0f else sin((t - 0.25f) / 0.75f * 2 * PI.toFloat()) * size.width * 0.22f
        val colour = if (turn == 1f) Mint else Color.White
        val w = size.height * 0.42f
        val h = size.height * 0.82f
        val middle = center + Offset(glide, 0f)
        rotate(-90f * turn, middle) {
            drawRoundRect(colour, middle - Offset(w / 2, h / 2), Size(w, h), CornerRadius(w * 0.16f), style = Stroke(4.dp.toPx()))
            drawCircle(colour, w * 0.09f, middle - Offset(0f, h * 0.36f))
        }
    }
}

/** Seen from the side: round 1 at eye level looking straight ahead, round 2 lower and tilted down. */
@Composable
private fun TwoRounds(t: Float) {
    Row(Modifier.widthIn(max = 420.dp), horizontalArrangement = Arrangement.spacedBy(16.dp)) {
        Column(Modifier.weight(1f), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Person(phoneHeight = 0.86f, tilt = 0f, Mint, lit = t < 0.5f)
            Text("Round 1: eye level", style = MaterialTheme.typography.labelLarge)
        }
        Column(Modifier.weight(1f), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Person(phoneHeight = 0.64f, tilt = 30f, Lilac, lit = t >= 0.5f)
            Text("Round 2: lower, tilted down", style = MaterialTheme.typography.labelLarge)
        }
    }
}

@Composable
private fun Person(phoneHeight: Float, tilt: Float, colour: Color, lit: Boolean) {
    val body = MaterialTheme.colorScheme.onSurfaceVariant
    val ground = MaterialTheme.colorScheme.outline
    Canvas(Modifier.fillMaxWidth().aspectRatio(1f)) {
        val h = size.height * 0.86f
        val floor = size.height * 0.94f
        val x = size.width * 0.22f
        val line = Stroke(3.dp.toPx(), cap = StrokeCap.Round)
        fun up(share: Float) = floor - h * share
        drawLine(ground, Offset(0f, floor), Offset(size.width, floor), 2.dp.toPx())
        val phone = Offset(x + h * 0.26f, up(phoneHeight))
        beam(phone, tilt, size.width * 0.62f, colour.copy(alpha = if (lit) 1f else 0.35f))
        drawCircle(body, h * 0.075f, Offset(x, up(0.92f)), style = line)
        drawLine(body, Offset(x, up(0.84f)), Offset(x, up(0.42f)), line.width, StrokeCap.Round)
        drawLine(body, Offset(x, up(0.42f)), Offset(x - h * 0.08f, floor), line.width, StrokeCap.Round)
        drawLine(body, Offset(x, up(0.42f)), Offset(x + h * 0.08f, floor), line.width, StrokeCap.Round)
        drawLine(body, Offset(x, up(0.76f)), phone, line.width, StrokeCap.Round)
        rotate(tilt, phone) {
            drawLine(Color.White, phone - Offset(0f, h * 0.07f), phone + Offset(0f, h * 0.07f), 5.dp.toPx(), StrokeCap.Round)
        }
    }
}

/** Two camera views: one with furniture the app can hold on to, one of a bare wall. */
@Composable
private fun ThingsInView() {
    Row(Modifier.widthIn(max = 420.dp), horizontalArrangement = Arrangement.spacedBy(16.dp)) {
        Column(Modifier.weight(1f), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(8.dp)) {
            CameraView(furnished = true)
            Caption(true, "Furniture and floor")
        }
        Column(Modifier.weight(1f), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(8.dp)) {
            CameraView(furnished = false)
            Caption(false, "A bare wall")
        }
    }
}

@Composable
private fun CameraView(furnished: Boolean) {
    val wall = MaterialTheme.colorScheme.surfaceContainerHigh
    val floor = MaterialTheme.colorScheme.surfaceContainer
    val edge = MaterialTheme.colorScheme.outline
    val thing = MaterialTheme.colorScheme.onSurfaceVariant
    Canvas(Modifier.fillMaxWidth().aspectRatio(4f / 3f)) {
        val w = size.width
        val h = size.height
        val corner = CornerRadius(w * 0.07f)
        drawRoundRect(wall, cornerRadius = corner)
        if (furnished) {
            drawRect(floor, Offset(0f, h * 0.72f), Size(w, h * 0.2f))
            drawRoundRect(floor, Offset(0f, h * 0.8f), Size(w, h * 0.2f), corner)
            drawRoundRect(thing, Offset(w * 0.12f, h * 0.5f), Size(w * 0.46f, h * 0.3f), CornerRadius(w * 0.04f))                  // a sofa
            drawRoundRect(wall, Offset(w * 0.17f, h * 0.62f), Size(w * 0.36f, h * 0.1f), CornerRadius(w * 0.02f))
            drawLine(thing, Offset(w * 0.78f, h * 0.36f), Offset(w * 0.78f, h * 0.86f), 2.dp.toPx())                               // a lamp
            drawRoundRect(thing, Offset(w * 0.70f, h * 0.2f), Size(w * 0.16f, h * 0.16f), CornerRadius(w * 0.03f))
            drawRect(thing, Offset(w * 0.26f, h * 0.16f), Size(w * 0.2f, h * 0.2f), style = Stroke(2.dp.toPx()))                   // a picture
            for ((x, y) in listOf(0.13f to 0.5f, 0.58f to 0.52f, 0.36f to 0.62f, 0.7f to 0.2f, 0.86f to 0.36f, 0.26f to 0.16f, 0.46f to 0.36f, 0.78f to 0.86f, 0.5f to 0.9f, 0.2f to 0.84f)) {
                drawCircle(Mint, 3.dp.toPx(), Offset(w * x, h * y))                                                                // what the app holds on to
            }
        }
        drawRoundRect(edge, cornerRadius = corner, style = Stroke(2.dp.toPx()))
    }
}

/** The capture screen's map, filling in as somebody walks both rounds. */
@Composable
private fun MapDemo(t: Float) {
    val turns = t * 2f                                  // one turn per round
    val angle = (turns % 1f) * 2 * PI.toFloat()         // where on the loop the walker is
    fun passed(share: Float) = List(SECTORS) { ((it + 0.5f) / SECTORS + 0.5f) % 1f <= share }   // the walker faces the middle
    val spots = (0 until (turns * 40).toInt()).map {
        val a = it % 40 / 40f * 2 * PI.toFloat()
        val r = if (it < 40) 1.3f else 1.1f
        Spot(r * cos(a), r * sin(a), if (it < 40) 1 else 2)
    }
    val r = if (turns < 1f) 1.3f else 1.1f
    MiniMap(
        level = passed(if (turns < 1f) turns else 1f),
        low = passed(if (turns < 1f) 0f else turns - 1f),
        spots = spots, x = r * cos(angle), z = r * sin(angle), heading = angle + PI.toFloat(),
        modifier = Modifier.size(200.dp),
    )
}
