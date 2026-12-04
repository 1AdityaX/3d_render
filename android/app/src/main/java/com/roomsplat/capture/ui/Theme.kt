package com.roomsplat.capture.ui

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.produceState
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

val Violet = Color(0xFF7C5CFF)
val Mint = Color(0xFF3DDC97)
val Lilac = Color(0xFFA892FF)
val Amber = Color(0xFFFFB547)
val RecordRed = Color(0xFFFF4D4F)

private val colors = darkColorScheme(
    primary = Violet,
    onPrimary = Color.White,
    primaryContainer = Color(0xFF2A2250),
    onPrimaryContainer = Color(0xFFE4DCFF),
    secondary = Mint,
    onSecondary = Color(0xFF00210F),
    background = Color(0xFF0B0B10),
    onBackground = Color(0xFFECECF2),
    surface = Color(0xFF0B0B10),
    onSurface = Color(0xFFECECF2),
    surfaceVariant = Color(0xFF1C1C25),
    onSurfaceVariant = Color(0xFFA3A3B5),
    surfaceContainer = Color(0xFF15151C),
    surfaceContainerHigh = Color(0xFF1C1C25),
    surfaceContainerHighest = Color(0xFF24242F),
    outline = Color(0xFF3A3A48),
    error = RecordRed,
)

@Composable
fun RoomScanTheme(content: @Composable () -> Unit) = MaterialTheme(colorScheme = colors, content = content)

/** A picture from disk, decoded small enough for maxPx; cropped to fill unless told otherwise. */
@Composable
fun Thumbnail(file: File?, maxPx: Int, modifier: Modifier = Modifier, scale: ContentScale = ContentScale.Crop) {
    val bitmap by produceState<Bitmap?>(null, file) {
        value = file?.let { withContext(Dispatchers.IO) { decode(it, maxPx) } }
    }
    Box(modifier.background(MaterialTheme.colorScheme.surfaceVariant)) {
        bitmap?.let { Image(it.asImageBitmap(), null, Modifier.matchParentSize(), contentScale = scale) }
    }
}

private fun decode(file: File, maxPx: Int): Bitmap? {
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeFile(file.path, bounds)
    var sample = 1
    while (maxOf(bounds.outWidth, bounds.outHeight) / (sample * 2) >= maxPx) sample *= 2
    return BitmapFactory.decodeFile(file.path, BitmapFactory.Options().apply { inSampleSize = sample })
}
