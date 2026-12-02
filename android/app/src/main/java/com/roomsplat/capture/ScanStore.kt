package com.roomsplat.capture

import android.content.Context
import android.net.Uri
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.zip.Deflater
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/** One scan on disk: <root>/<id>/images/00001.jpg ..., transforms.json, meta.json and, once added, tour.html. */
data class Scan(
    val id: String,
    val dir: File,
    val name: String,
    val createdMs: Long,
    val frames: Int,
    val seconds: Int,
    val pathMetres: Float,
    val coverage: Float,      // share of headings photographed at eye level, 0..1
    val lowCoverage: Float,   // the same, looking down
    val thumb: File?,
) {
    val images get() = File(dir, "images")
    val tour get() = File(dir, "tour.html")
    val hasTour get() = tour.exists()
}

class ScanStore(private val context: Context) {
    private val root = File(context.getExternalFilesDir(null) ?: context.filesDir, "scans").apply {
        mkdirs()
        listFiles().orEmpty().filter { !File(it, "meta.json").exists() }.forEach { it.deleteRecursively() }  // cut short by a crash
    }
    /** For work that must finish even if the screen that started it closes, such as saving a scan. */
    val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private val _scans = MutableStateFlow(load())
    val scans: StateFlow<List<Scan>> = _scans

    fun get(id: String) = _scans.value.firstOrNull { it.id == id }

    fun refresh() {
        _scans.value = load()
    }

    /** A new, empty scan folder. */
    fun newScanDir(): File {
        val id = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date())
        return File(root, id).apply { File(this, "images").mkdirs() }
    }

    fun nextName(): String {
        val used = _scans.value.map { it.name }.toSet()
        return generateSequence(1) { it + 1 }.map { "Room $it" }.first { it !in used }
    }

    fun rename(scan: Scan, name: String) {
        val file = File(scan.dir, "meta.json")
        file.writeText(JSONObject(file.readText()).put("name", name.trim()).toString(2))
        refresh()
    }

    fun delete(scan: Scan) {
        scan.dir.deleteRecursively()
        refresh()
    }

    /** Zip of the photos and camera poses, laid out as the Colab notebook expects. JPEGs are stored, not recompressed. */
    suspend fun exportZip(scan: Scan): File = withContext(Dispatchers.IO) {
        val outDir = File(context.cacheDir, "exports").apply { deleteRecursively(); mkdirs() }
        val folder = scan.name.replace(Regex("[^A-Za-z0-9_-]+"), "_").trim('_').ifEmpty { scan.id }
        val zip = File(outDir, "$folder.zip")
        ZipOutputStream(zip.outputStream().buffered()).use { out ->
            out.setLevel(Deflater.NO_COMPRESSION)
            val files = listOf(File(scan.dir, "transforms.json")) + scan.images.listFiles().orEmpty().sorted()
            for (f in files) {
                out.putNextEntry(ZipEntry("$folder/${f.relativeTo(scan.dir).path}"))
                f.inputStream().use { it.copyTo(out) }
                out.closeEntry()
            }
        }
        zip
    }

    /** Copy the .html tour the notebook made into the scan, so it opens offline. */
    suspend fun importTour(scan: Scan, uri: Uri) = withContext(Dispatchers.IO) {
        val tmp = File(scan.dir, "tour.html.part")
        context.contentResolver.openInputStream(uri)!!.use { input -> tmp.outputStream().use { input.copyTo(it) } }
        tmp.renameTo(scan.tour)
        withContext(Dispatchers.Main) { refresh() }
    }

    private fun load(): List<Scan> = root.listFiles().orEmpty()
        .mapNotNull { dir ->
            val meta = File(dir, "meta.json").takeIf { it.exists() } ?: return@mapNotNull null
            runCatching {
                val j = JSONObject(meta.readText())
                Scan(
                    id = dir.name,
                    dir = dir,
                    name = j.getString("name"),
                    createdMs = j.getLong("created_ms"),
                    frames = j.getInt("frames"),
                    seconds = j.getInt("seconds"),
                    pathMetres = j.getDouble("path_m").toFloat(),
                    coverage = j.getDouble("coverage").toFloat(),
                    lowCoverage = j.getDouble("low_coverage").toFloat(),
                    thumb = File(dir, "images/" + j.getString("thumb")).takeIf { it.exists() },
                )
            }.getOrNull()
        }
        .sortedByDescending { it.createdMs }
}
