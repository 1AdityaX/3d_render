package com.roomsplat.capture.ui

import android.content.Intent
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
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
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.MoreVert
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.roomsplat.capture.Grade
import com.roomsplat.capture.SECTORS
import com.roomsplat.capture.Scan
import com.roomsplat.capture.ScanStore
import com.roomsplat.capture.Settings
import com.roomsplat.capture.TourJob
import com.roomsplat.capture.TourJobs
import com.roomsplat.capture.TourRecord
import com.roomsplat.capture.Verdict
import com.roomsplat.capture.assess
import kotlinx.coroutines.launch
import kotlin.math.roundToInt

/** A finished scan: how good it is, and the way from it to a 3D tour. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ScanScreen(
    store: ScanStore, tours: TourJobs, settings: Settings, id: String,
    onBack: () -> Unit, onTour: () -> Unit, onSettings: () -> Unit, onRescan: () -> Unit,
) {
    val scans by store.scans.collectAsStateWithLifecycle()
    val scan = scans.firstOrNull { it.id == id }
    if (scan == null) {
        LaunchedEffect(Unit) { onBack() }
        return
    }
    BackHandler(onBack = onBack)
    val jobs by tours.jobs.collectAsStateWithLifecycle()
    val job = jobs[id]
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var menu by remember { mutableStateOf(false) }
    var renaming by remember { mutableStateOf(false) }
    var deleting by remember { mutableStateOf(false) }
    var cancelling by remember { mutableStateOf(false) }
    val pickTour = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) scope.launch { store.importTour(scan, uri) }
    }

    fun export() = scope.launch {
        val zip = store.exportZip(scan)
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.files", zip)
        val send = Intent(Intent.ACTION_SEND)
            .setType("application/zip")
            .putExtra(Intent.EXTRA_STREAM, uri)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        context.startActivity(Intent.createChooser(send, "Send ${zip.name}"))
    }

    // an upload stops when the phone goes to sleep, so the screen stays on while one is running here
    val view = LocalView.current
    val transferring = job != null && job.error == null && (job.phase == TourJob.Phase.UPLOADING || job.phase == TourJob.Phase.DOWNLOADING)
    DisposableEffect(transferring) {
        view.keepScreenOn = transferring
        onDispose { view.keepScreenOn = false }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text(scan.name, fontWeight = FontWeight.SemiBold) },
                navigationIcon = { IconButton(onBack) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back") } },
                actions = {
                    IconButton({ menu = true }) { Icon(Icons.Filled.MoreVert, "More") }
                    DropdownMenu(menu, { menu = false }) {
                        DropdownMenuItem({ Text("Rename") }, { menu = false; renaming = true })
                        DropdownMenuItem({ Text("Export zip") }, { menu = false; export() })
                        DropdownMenuItem({ Text("Add tour from file") }, { menu = false; pickTour.launch(arrayOf("text/html", "*/*")) })
                        DropdownMenuItem({ Text("Delete", color = MaterialTheme.colorScheme.error) }, { menu = false; deleting = true })
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(containerColor = MaterialTheme.colorScheme.background),
            )
        },
    ) { pad ->
        Column(
            Modifier.fillMaxSize().padding(pad).verticalScroll(rememberScrollState()).padding(horizontal = 16.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            val photos = remember(scan.id) { scan.images.listFiles().orEmpty().sorted() }
            val megabytes = remember(photos) { (photos.sumOf { it.length() } + 500_000) / 1_000_000 }
            val verdict = remember(scan.stats) { assess(scan.stats) }
            val redo = verdict.grade == Grade.REDO
            val tour = @Composable {
                Tour(
                    scan, job, megabytes, redo,
                    onCreate = { if (settings.apiKey.isBlank()) onSettings() else tours.start(id) },
                    onCancel = { cancelling = true }, onOpen = onTour, onSettings = onSettings,
                )
            }
            Hero(scan, onTour)
            // a fresh scan is judged first; once its tour is under way or made, that comes first
            val begun = job != null || scan.tourRecord != null || scan.hasTour
            if (begun) tour()
            Quality(verdict, primary = redo && !begun, onRescan)
            if (!begun) tour()
            Stats(scan)
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Photos", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp), contentPadding = PaddingValues(end = 8.dp)) {
                    items(photos, key = { it.name }) {
                        Thumbnail(it, 240, Modifier.width(120.dp).aspectRatio(4f / 3f).clip(RoundedCornerShape(10.dp)))
                    }
                }
            }
            Spacer(Modifier.height(24.dp))
        }
    }

    if (renaming) {
        var name by remember { mutableStateOf(scan.name) }
        AlertDialog(
            onDismissRequest = { renaming = false },
            title = { Text("Rename scan") },
            text = { OutlinedTextField(name, { name = it }, singleLine = true) },
            confirmButton = {
                TextButton({ store.rename(scan, name); renaming = false }, enabled = name.isNotBlank()) { Text("Save") }
            },
            dismissButton = { TextButton({ renaming = false }) { Text("Cancel") } },
        )
    }
    if (deleting) {
        AlertDialog(
            onDismissRequest = { deleting = false },
            title = { Text("Delete ${scan.name}?") },
            text = { Text("Its ${scan.stats.frames} photos and any 3D tour are removed from this phone and from the server.") },
            confirmButton = {
                TextButton({ deleting = false; tours.cancel(id); store.delete(scan) }) { Text("Delete", color = MaterialTheme.colorScheme.error) }
            },
            dismissButton = { TextButton({ deleting = false }) { Text("Cancel") } },
        )
    }
    if (cancelling) {
        AlertDialog(
            onDismissRequest = { cancelling = false },
            title = { Text("Stop making this tour?") },
            text = { Text("What has been uploaded is removed from the server. The photos stay on this phone, so you can start again later.") },
            confirmButton = { TextButton({ cancelling = false; tours.cancel(id) }) { Text("Stop", color = MaterialTheme.colorScheme.error) } },
            dismissButton = { TextButton({ cancelling = false }) { Text("Carry on") } },
        )
    }
}

@Composable
private fun Hero(scan: Scan, onTour: () -> Unit) {
    Box(
        Modifier.fillMaxWidth().aspectRatio(16f / 9f).clip(RoundedCornerShape(24.dp))
            .then(if (scan.hasTour) Modifier.clickable(onClick = onTour) else Modifier),
        contentAlignment = Alignment.Center,
    ) {
        Thumbnail(scan.thumb, 1280, Modifier.matchParentSize())
        if (scan.hasTour) {
            Row(
                Modifier.clip(RoundedCornerShape(50)).background(Color.Black.copy(alpha = 0.6f)).padding(horizontal = 18.dp, vertical = 10.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Icon(Icons.Filled.PlayArrow, null, tint = Color.White)
                Spacer(Modifier.width(6.dp))
                Text("Open 3D tour", color = Color.White, fontWeight = FontWeight.SemiBold)
            }
        }
    }
}

@Composable
private fun Panel(content: @Composable () -> Unit) {
    Column(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(20.dp)).background(MaterialTheme.colorScheme.surfaceContainer).padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) { content() }
}

/** The way from the scan to its tour: the button to make it, how far it has got, or the result. */
@Composable
private fun Tour(
    scan: Scan, job: TourJob?, megabytes: Long, redo: Boolean,
    onCreate: () -> Unit, onCancel: () -> Unit, onOpen: () -> Unit, onSettings: () -> Unit,
) {
    val record = scan.tourRecord
    Panel {
        when {
            job?.error != null -> {
                Notice(job.error)
                if (job.inSettings) BigButton("Open Settings", onSettings) else BigButton("Try again", onCreate, Icons.Filled.Refresh)
                TextButton(onCancel, Modifier.fillMaxWidth()) { Text("Stop making this tour") }
            }
            job != null -> {
                Text(job.title, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                val progress = job.progress
                if (progress == null) {
                    LinearProgressIndicator(Modifier.fillMaxWidth())
                } else {
                    LinearProgressIndicator({ progress }, Modifier.fillMaxWidth())
                }
                val percent = progress?.let { "${(it * 100).toInt()}%" }
                Small(
                    when {
                        job.waiting -> "The server is not answering. Trying again by itself; check your internet connection."
                        else -> listOfNotNull(percent, job.detail.ifBlank { null }).joinToString(" · ")
                    },
                )
                if (job.phase == TourJob.Phase.QUEUED || job.phase == TourJob.Phase.BUILDING) {
                    Small("The server needs 10 to 15 minutes. You can leave the app; the tour will be here when you come back.")
                } else {
                    Small("Keep the app open until this is done.")
                }
                TextButton(onCancel, Modifier.fillMaxWidth()) { Text("Stop") }
            }
            scan.hasTour -> {
                BigButton("Open 3D tour", onOpen, Icons.Filled.PlayArrow)
                record?.metrics?.let(::summary)?.takeIf { it.isNotEmpty() }?.let { Small(it) }
                record?.warnings?.forEach { Small(it) }
                if (scan.hasPlan) {
                    Thumbnail(scan.plan, 1280, Modifier.fillMaxWidth().aspectRatio(4f / 3f).clip(RoundedCornerShape(12.dp)), ContentScale.Fit)
                }
            }
            record?.state == TourRecord.State.FAILED -> {
                Notice(record.error ?: "The server could not build the tour.")
                record.warnings.forEach { Small(it) }
                BigButton("Try again", onCreate, Icons.Filled.Refresh)
            }
            record?.state == TourRecord.State.UPLOADING || record?.state == TourRecord.State.PROCESSING -> {
                Small("Making this tour was interrupted.")
                BigButton("Carry on", onCreate)
                TextButton(onCancel, Modifier.fillMaxWidth()) { Text("Stop making this tour") }
            }
            else -> {
                // a scan that should be redone still may be tried, but scanning again is the button that stands out
                if (redo) {
                    OutlinedButton(onCreate, Modifier.fillMaxWidth().height(52.dp)) { Text("Create 3D tour anyway") }
                } else {
                    BigButton("Create 3D tour", onCreate)
                }
                Small("Sends the ${scan.stats.frames} photos (about $megabytes MB) to the server; Wi-Fi is best. The tour is ready 10 to 15 minutes later.")
            }
        }
    }
}

/** The server's figures about the finished tour that mean something to a user, whichever of them it sent. */
private fun summary(metrics: Map<String, String>) = listOfNotNull(
    metrics["room_size"]?.let { "Room $it" },
    metrics["frames_used"]?.toDoubleOrNull()?.let { "${it.toInt()} photos used" },
    metrics["minutes"]?.toDoubleOrNull()?.let { "built in ${it.roundToInt()} min" },
).joinToString(" · ")

@Composable
private fun BigButton(text: String, onClick: () -> Unit, icon: ImageVector? = null) {
    Button(onClick, Modifier.fillMaxWidth().height(52.dp)) {
        if (icon != null) {
            Icon(icon, null)
            Spacer(Modifier.width(8.dp))
        }
        Text(text, fontWeight = FontWeight.SemiBold)
    }
}

@Composable
private fun Small(text: String) {
    Text(text, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
}

@Composable
private fun Notice(text: String) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Icon(Icons.Filled.Warning, null, tint = Amber)
        Spacer(Modifier.width(12.dp))
        Text(text, style = MaterialTheme.typography.bodyLarge)
    }
}

/** The verdict on the scan itself, with what to do differently next time. */
@Composable
private fun Quality(verdict: Verdict, primary: Boolean, onRescan: () -> Unit) {
    Panel {
        Row(verticalAlignment = Alignment.CenterVertically) {
            val (icon, tint) = when (verdict.grade) {
                Grade.GOOD -> Icons.Filled.CheckCircle to Mint
                Grade.USABLE -> Icons.Filled.CheckCircle to Amber
                Grade.REDO -> Icons.Filled.Warning to RecordRed
            }
            Icon(icon, null, Modifier.size(32.dp), tint = tint)
            Spacer(Modifier.width(12.dp))
            Column {
                Text(
                    when (verdict.grade) {
                        Grade.GOOD -> "Good scan"
                        Grade.USABLE -> "Usable scan"
                        Grade.REDO -> "Scan this room again"
                    },
                    style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.SemiBold,
                )
                Small(
                    when (verdict.grade) {
                        Grade.GOOD -> "Enough photos, from all round the room."
                        Grade.USABLE -> "A tour can be made. It would be better with:"
                        Grade.REDO -> "A tour from these photos would come out broken:"
                    },
                )
            }
        }
        verdict.issues.forEach { IssueText(it.title, it.fix) }
        if (primary) {
            BigButton("Scan again", onRescan)
        } else if (verdict.grade != Grade.GOOD) {
            OutlinedButton(onRescan, Modifier.fillMaxWidth().height(52.dp)) { Text("Scan again") }
        }
    }
}

@Composable
private fun Stats(scan: Scan) {
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Stat("${scan.stats.frames}", "photos", Modifier.weight(1f))
        Stat("%d:%02d".format(scan.seconds / 60, scan.seconds % 60), "time", Modifier.weight(1f))
        // distances and directions come from the phone's own sense of where it is: not worth showing if that kept failing
        if (scan.stats.measurable) {
            Stat("%.1f m".format(scan.pathMetres), "walked", Modifier.weight(1f))
            Stat("${scan.stats.level * 100 / SECTORS}%", "round 1", Modifier.weight(1f))
            Stat("${scan.stats.low * 100 / SECTORS}%", "round 2", Modifier.weight(1f))
        }
    }
}

@Composable
private fun Stat(value: String, label: String, modifier: Modifier) {
    Column(
        modifier.clip(RoundedCornerShape(16.dp)).background(MaterialTheme.colorScheme.surfaceContainer).padding(vertical = 12.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Text(value, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
        Text(label, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}
