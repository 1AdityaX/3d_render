package com.roomsplat.capture

import android.content.Context
import android.net.Uri
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.zip.Deflater
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlin.math.roundToInt

/** A scan's copy on the server, kept in meta.json so that a restarted app picks up where it was. */
data class TourRecord(
    val serverId: String,
    val state: State,
    val zipBytes: Long,               // size of the zip being uploaded; a zip of another size is not the same upload
    val chunkBytes: Long,
    val error: String? = null,        // why there is no tour, when FAILED
    val metrics: Map<String, String> = emptyMap(),
    val warnings: List<String> = emptyList(),
) {
    enum class State { UPLOADING, PROCESSING, DONE, FAILED }

    fun toJson(): JSONObject = JSONObject()
        .put("id", serverId).put("state", state.name).put("zip_bytes", zipBytes).put("chunk_bytes", chunkBytes)
        .put("error", error).put("metrics", JSONObject(metrics)).put("warnings", JSONArray(warnings))

    companion object {
        fun parse(j: JSONObject) = TourRecord(
            serverId = j.getString("id"),
            state = State.valueOf(j.getString("state")),
            zipBytes = j.getLong("zip_bytes"),
            chunkBytes = j.getLong("chunk_bytes"),
            error = if (j.isNull("error")) null else j.getString("error"),
            metrics = j.getJSONObject("metrics").let { m -> m.keys().asSequence().associateWith(m::getString) },
            warnings = j.getJSONArray("warnings").let { a -> (0 until a.length()).map(a::getString) },
        )
    }
}

/** One scan on disk: <root>/<id>/images/00001.jpg ..., transforms.json, meta.json and, once made, tour.html and floorplan.jpg. */
data class Scan(
    val id: String,
    val dir: File,
    val name: String,
    val createdMs: Long,
    val seconds: Int,
    val pathMetres: Float,
    val stats: ScanStats,
    val thumb: File?,
    val tourRecord: TourRecord?,
    val hasTour: Boolean,
    val hasPlan: Boolean,
) {
    val images get() = File(dir, "images")
    val tour get() = File(dir, "tour.html")
    val plan get() = File(dir, "floorplan.jpg")
}

/** The scans on this phone. Everything that changes them runs on the main thread. */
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

    fun rename(scan: Scan, name: String) = edit(scan.id) { it.put("name", name.trim()) }

    fun setTour(id: String, record: TourRecord?) = edit(id) { it.put("tour", record?.toJson()) }

    fun delete(scan: Scan) {
        scan.dir.deleteRecursively()
        uploadZip(scan).delete()
        refresh()
    }

    /** Changes a scan's meta.json, if the scan still exists. The file is swapped in whole: a scan without it counts as broken. */
    private fun edit(id: String, change: (JSONObject) -> Unit) {
        val file = File(root, "$id/meta.json")
        if (!file.exists()) return
        val tmp = File(root, "$id/meta.json.tmp")
        tmp.writeText(JSONObject(file.readText()).also(change).toString(2))
        tmp.renameTo(file)
        refresh()
    }

    /** Where the zip of a scan waits while it is being uploaded. */
    fun uploadZip(scan: Scan) = File(context.cacheDir, "uploads/${scan.id}.zip")

    /** Zip of the photos and camera poses, laid out as the server expects. JPEGs are stored, not recompressed. */
    suspend fun writeZip(scan: Scan, zip: File) = withContext(Dispatchers.IO) {
        val folder = fileName(scan)
        val part = File(zip.path + ".part")
        part.parentFile!!.mkdirs()
        ZipOutputStream(part.outputStream().buffered()).use { out ->
            out.setLevel(Deflater.NO_COMPRESSION)
            val files = listOf(File(scan.dir, "transforms.json")) + scan.images.listFiles().orEmpty().sorted()
            for (f in files) {
                out.putNextEntry(ZipEntry("$folder/${f.relativeTo(scan.dir).path}"))
                f.inputStream().use { it.copyTo(out) }
                out.closeEntry()
            }
        }
        if (!part.renameTo(zip)) throw IOException("could not write ${zip.name}")
    }

    /** The same zip, named after the scan, for sharing by hand. */
    suspend fun exportZip(scan: Scan): File {
        val outDir = File(context.cacheDir, "exports").apply { deleteRecursively() }
        return File(outDir, "${fileName(scan)}.zip").also { writeZip(scan, it) }
    }

    private fun fileName(scan: Scan) = scan.name.replace(Regex("[^A-Za-z0-9_-]+"), "_").trim('_').ifEmpty { scan.id }

    /** Copy a tour .html made elsewhere into the scan, so it opens offline. */
    suspend fun importTour(scan: Scan, uri: Uri) {
        withContext(Dispatchers.IO) {
            val tmp = File(scan.dir, "tour.html.part")
            context.contentResolver.openInputStream(uri)!!.use { input -> tmp.outputStream().use { input.copyTo(it) } }
            tmp.renameTo(scan.tour)
        }
        refresh()
    }

    private fun load(): List<Scan> = root.listFiles().orEmpty()
        .mapNotNull { dir ->
            val meta = File(dir, "meta.json").takeIf { it.exists() } ?: return@mapNotNull null
            runCatching {
                val j = JSONObject(meta.readText())
                val frames = j.getInt("frames")
                Scan(
                    id = dir.name,
                    dir = dir,
                    name = j.getString("name"),
                    createdMs = j.getLong("created_ms"),
                    seconds = j.getInt("seconds"),
                    pathMetres = j.getDouble("path_m").toFloat(),
                    stats = ScanStats(
                        frames = frames,
                        walked = j.optInt("walked_frames", frames),     // scans from before these were recorded
                        level = (j.getDouble("coverage") * SECTORS).roundToInt(),
                        low = (j.getDouble("low_coverage") * SECTORS).roundToInt(),
                        jumps = j.optInt("jumps"),
                        longestLossS = j.optInt("longest_loss_s"),
                    ),
                    thumb = File(dir, "images/" + j.getString("thumb")).takeIf { it.exists() },
                    tourRecord = j.optJSONObject("tour")?.let(TourRecord::parse),
                    hasTour = File(dir, "tour.html").exists(),
                    hasPlan = File(dir, "floorplan.jpg").exists(),
                )
            }.getOrNull()
        }
        .sortedByDescending { it.createdMs }
}
