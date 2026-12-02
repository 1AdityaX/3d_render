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
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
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
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.roomsplat.capture.MIN_FRAMES
import com.roomsplat.capture.Scan
import com.roomsplat.capture.ScanStore
import kotlinx.coroutines.launch

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ScanScreen(store: ScanStore, id: String, onBack: () -> Unit, onTour: () -> Unit) {
    val scans by store.scans.collectAsStateWithLifecycle()
    val scan = scans.firstOrNull { it.id == id }
    if (scan == null) {
        LaunchedEffect(Unit) { onBack() }
        return
    }
    BackHandler(onBack = onBack)
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var renaming by remember { mutableStateOf(false) }
    var deleting by remember { mutableStateOf(false) }
    var exporting by remember { mutableStateOf(false) }
    var importing by remember { mutableStateOf(false) }
    val pickTour = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) scope.launch {
            importing = true
            store.importTour(scan, uri)
            importing = false
        }
    }

    fun export() = scope.launch {
        exporting = true
        val zip = store.exportZip(scan)
        exporting = false
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.files", zip)
        val send = Intent(Intent.ACTION_SEND)
            .setType("application/zip")
            .putExtra(Intent.EXTRA_STREAM, uri)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        context.startActivity(Intent.createChooser(send, "Send ${zip.name} to Google Drive or your computer"))
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text(scan.name, fontWeight = FontWeight.SemiBold) },
                navigationIcon = { IconButton(onBack) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back") } },
                actions = {
                    IconButton({ renaming = true }) { Icon(Icons.Filled.Edit, "Rename") }
                    IconButton({ deleting = true }) { Icon(Icons.Filled.Delete, "Delete") }
                },
                colors = TopAppBarDefaults.topAppBarColors(containerColor = MaterialTheme.colorScheme.background),
            )
        },
    ) { pad ->
        Column(
            Modifier.fillMaxSize().padding(pad).verticalScroll(rememberScrollState()).padding(horizontal = 16.dp),
            verticalArrangement = Arrangement.spacedBy(20.dp),
        ) {
            Hero(scan, onTour)
            Stats(scan)
            Section("Quality") { Checks(scan) }
            Section("Photos") {
                val photos = remember(scan.id, scan.frames) { scan.images.listFiles().orEmpty().sorted() }
                LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp), contentPadding = PaddingValues(end = 8.dp)) {
                    items(photos, key = { it.name }) {
                        Thumbnail(it, 240, Modifier.width(120.dp).aspectRatio(4f / 3f).clip(RoundedCornerShape(10.dp)))
                    }
                }
            }
            Section("Make the 3D tour") {
                Step(1, "Export the scan and save the zip to Google Drive or your computer.")
                Step(2, "Open room_to_splat.ipynb in Google Colab on a T4 GPU, drag the zip into the Files panel, then Run all.")
                Step(3, "Download outputs/<room>/<room>.html and add it here to walk through the room.")
                Spacer(Modifier.height(4.dp))
                Button({ export() }, Modifier.fillMaxWidth().height(52.dp), enabled = !exporting) {
                    if (exporting) CircularProgressIndicator(Modifier.size(20.dp), strokeWidth = 2.dp)
                    else Icon(Icons.Filled.Share, null)
                    Spacer(Modifier.width(8.dp))
                    Text("Export for Colab")
                }
                OutlinedButton({ pickTour.launch(arrayOf("*/*")) }, Modifier.fillMaxWidth().height(52.dp), enabled = !importing) {
                    if (importing) CircularProgressIndicator(Modifier.size(20.dp), strokeWidth = 2.dp)
                    else Icon(Icons.Filled.Add, null)
                    Spacer(Modifier.width(8.dp))
                    Text(if (scan.hasTour) "Replace 3D tour (.html)" else "Add 3D tour (.html)")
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
            text = { Text("Its ${scan.frames} photos and any 3D tour are removed from this phone.") },
            confirmButton = { TextButton({ deleting = false; store.delete(scan) }) { Text("Delete", color = MaterialTheme.colorScheme.error) } },
            dismissButton = { TextButton({ deleting = false }) { Text("Cancel") } },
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
private fun Stats(scan: Scan) {
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Stat("${scan.frames}", "photos", Modifier.weight(1f))
        Stat("%d:%02d".format(scan.seconds / 60, scan.seconds % 60), "time", Modifier.weight(1f))
        Stat("%.1f m".format(scan.pathMetres), "walked", Modifier.weight(1f))
        Stat("${(scan.coverage * 100).toInt()}%", "coverage", Modifier.weight(1f))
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

@Composable
private fun Checks(scan: Scan) {
    Check(scan.frames >= MIN_FRAMES, "Enough photos", "${scan.frames} taken; the tour needs at least $MIN_FRAMES")
    Check(scan.pathMetres >= 2f, "Moved around the room", "%.1f m walked; turning on the spot gives no depth".format(scan.pathMetres))
    Check(scan.coverage >= 0.75f, "All walls covered", "${(scan.coverage * 100).toInt()}% of directions at eye level")
    Check(scan.lowCoverage >= 0.4f, "Lower pass", "${(scan.lowCoverage * 100).toInt()}% of directions looking down")
}

@Composable
private fun Check(ok: Boolean, title: String, detail: String) {
    Row(Modifier.padding(vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
        val (icon: ImageVector, tint) = if (ok) Icons.Filled.CheckCircle to Mint else Icons.Filled.Warning to Amber
        Icon(icon, null, tint = tint)
        Spacer(Modifier.width(12.dp))
        Column {
            Text(title, style = MaterialTheme.typography.bodyLarge)
            Text(detail, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@Composable
private fun Section(title: String, content: @Composable () -> Unit) {
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(title, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
        content()
    }
}

@Composable
private fun Step(n: Int, text: String) {
    Row(verticalAlignment = Alignment.Top) {
        Box(
            Modifier.size(24.dp).clip(CircleShape).background(MaterialTheme.colorScheme.primaryContainer),
            contentAlignment = Alignment.Center,
        ) {
            Text("$n", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onPrimaryContainer)
        }
        Spacer(Modifier.width(12.dp))
        Text(text, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}
