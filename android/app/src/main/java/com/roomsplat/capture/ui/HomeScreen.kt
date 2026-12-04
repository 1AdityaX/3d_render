package com.roomsplat.capture.ui

import android.text.format.DateUtils
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExtendedFloatingActionButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LargeTopAppBar
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.roomsplat.capture.R
import com.roomsplat.capture.Scan
import com.roomsplat.capture.ScanStore
import com.roomsplat.capture.TourJob
import com.roomsplat.capture.TourJobs
import com.roomsplat.capture.TourRecord

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun HomeScreen(
    store: ScanStore, tours: TourJobs,
    onNewScan: () -> Unit, onOpen: (String) -> Unit, onGuide: () -> Unit, onSettings: () -> Unit,
) {
    val scans by store.scans.collectAsStateWithLifecycle()
    val jobs by tours.jobs.collectAsStateWithLifecycle()
    val scroll = TopAppBarDefaults.exitUntilCollapsedScrollBehavior()
    Scaffold(
        modifier = Modifier.nestedScroll(scroll.nestedScrollConnection),
        topBar = {
            LargeTopAppBar(
                title = { Text("Room Scan", fontWeight = FontWeight.SemiBold) },
                actions = {
                    TextButton(onGuide) { Text("How to scan") }
                    IconButton(onSettings) { Icon(Icons.Filled.Settings, "Settings") }
                },
                scrollBehavior = scroll,
                colors = TopAppBarDefaults.topAppBarColors(containerColor = MaterialTheme.colorScheme.background),
            )
        },
        floatingActionButton = {
            if (scans.isNotEmpty()) {
                ExtendedFloatingActionButton(
                    onClick = onNewScan,
                    icon = { Icon(painterResource(R.drawable.ic_scan), null) },
                    text = { Text("New scan", fontWeight = FontWeight.SemiBold) },
                    containerColor = MaterialTheme.colorScheme.primary,
                    contentColor = MaterialTheme.colorScheme.onPrimary,
                )
            }
        },
    ) { pad ->
        if (scans.isEmpty()) {
            EmptyState(Modifier.padding(pad), onNewScan, onGuide)
        } else {
            LazyVerticalGrid(
                columns = GridCells.Adaptive(160.dp),
                contentPadding = PaddingValues(
                    start = 16.dp, end = 16.dp, top = pad.calculateTopPadding(), bottom = pad.calculateBottomPadding() + 96.dp,
                ),
                horizontalArrangement = Arrangement.spacedBy(12.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                items(scans, key = { it.id }) { ScanCard(it, jobs[it.id]) { onOpen(it.id) } }
            }
        }
    }
}

@Composable
private fun ScanCard(scan: Scan, job: TourJob?, onClick: () -> Unit) {
    Card(
        onClick = onClick,
        shape = RoundedCornerShape(20.dp),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer),
    ) {
        Box {
            Thumbnail(scan.thumb, 480, Modifier.fillMaxWidth().aspectRatio(4f / 3f))
            val (status, colour) = tourStatus(scan, job)
            Row(
                Modifier.padding(8.dp).clip(RoundedCornerShape(50)).background(Color.Black.copy(alpha = 0.65f)).padding(horizontal = 8.dp, vertical = 4.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Box(Modifier.size(8.dp).clip(CircleShape).background(colour))
                Spacer(Modifier.width(6.dp))
                Text(status, style = MaterialTheme.typography.labelSmall, fontWeight = FontWeight.SemiBold, color = Color.White)
            }
        }
        Column(Modifier.padding(horizontal = 12.dp, vertical = 10.dp)) {
            Text(scan.name, style = MaterialTheme.typography.titleSmall, maxLines = 1, overflow = TextOverflow.Ellipsis)
            Text(
                "${scan.stats.frames} photos · ${DateUtils.getRelativeTimeSpanString(scan.createdMs)}",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 1,
            )
        }
    }
}

/** Where a scan is on its way to a tour, in two or three words. */
private fun tourStatus(scan: Scan, job: TourJob?): Pair<String, Color> {
    fun percent() = job?.progress?.let { " ${(it * 100).toInt()}%" }.orEmpty()
    return when {
        job?.error != null -> "Needs attention" to Amber
        job != null -> when (job.phase) {
            TourJob.Phase.UPLOADING -> "Uploading${percent()}"
            TourJob.Phase.QUEUED -> "Waiting in line"
            TourJob.Phase.BUILDING -> "Making tour${percent()}"
            TourJob.Phase.DOWNLOADING -> "Downloading${percent()}"
        } to Lilac
        scan.hasTour -> "Tour ready" to Mint
        else -> when (scan.tourRecord?.state) {
            TourRecord.State.FAILED -> "Failed" to RecordRed
            TourRecord.State.UPLOADING -> "Upload paused" to Amber
            TourRecord.State.PROCESSING -> "Making tour" to Lilac
            else -> "No tour yet" to Color.White.copy(alpha = 0.5f)
        }
    }
}

@Composable
private fun EmptyState(modifier: Modifier, onNewScan: () -> Unit, onGuide: () -> Unit) {
    val t by rememberInfiniteTransition(label = "walk").animateFloat(0f, 1f, infiniteRepeatable(tween(7000, easing = LinearEasing)), label = "t")
    Column(
        modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 32.dp, vertical = 16.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        WalkNotSpin(t)
        Spacer(Modifier.height(28.dp))
        Text("Scan your first room", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.SemiBold)
        Spacer(Modifier.height(10.dp))
        Text(
            "Walk round a room with your phone and get a 3D tour you can move through. Scanning takes about two minutes.",
            style = MaterialTheme.typography.bodyLarge,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            textAlign = TextAlign.Center,
        )
        Spacer(Modifier.height(24.dp))
        Button(onNewScan, Modifier.fillMaxWidth().height(52.dp)) {
            Icon(painterResource(R.drawable.ic_scan), null)
            Spacer(Modifier.width(8.dp))
            Text("Start scanning", fontWeight = FontWeight.SemiBold)
        }
        TextButton(onGuide, Modifier.fillMaxWidth().height(52.dp)) { Text("See how it works") }
    }
}
