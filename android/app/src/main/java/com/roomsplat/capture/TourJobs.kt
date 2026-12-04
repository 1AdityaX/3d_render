package com.roomsplat.capture

import kotlinx.coroutines.Job
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.filterNotNull
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import okhttp3.OkHttpClient
import java.io.File
import java.io.IOException
import java.util.concurrent.TimeUnit
import kotlin.math.min

/** What is happening right now to turn a scan into a tour, in words that can be shown as they are. */
data class TourJob(
    val phase: Phase,
    val title: String,
    val detail: String = "",
    val progress: Float? = null,      // of this phase, 0..1; null when there is nothing to measure
    val waiting: Boolean = false,     // the server cannot be reached; trying again by itself
    val error: String? = null,        // stopped: the user has to do something
    val inSettings: Boolean = false,  // ... namely fix the server address or key
) {
    enum class Phase { UPLOADING, QUEUED, BUILDING, DOWNLOADING }
}

private const val POLL_MS = 5_000L

/**
 * Uploads scans, waits for the server to build their tours and downloads them. One job per scan, all on the main
 * thread; they outlive the screens, and what they have reached is written to the scan so a restarted app carries on.
 */
class TourJobs(private val store: ScanStore, private val settings: Settings) {
    private val client = OkHttpClient.Builder()
        .connectTimeout(20, TimeUnit.SECONDS)
        .readTimeout(60, TimeUnit.SECONDS)
        .writeTimeout(60, TimeUnit.SECONDS)
        .build()
    private val running = HashMap<String, Job>()
    private val _jobs = MutableStateFlow(emptyMap<String, TourJob>())
    val jobs: StateFlow<Map<String, TourJob>> = _jobs

    /** Carries on with every scan that was being uploaded or built when the app last closed, or that stopped over the settings. */
    fun resumeAll() {
        if (settings.apiKey.isBlank()) return
        val unfinished = store.scans.value
            .filter { it.tourRecord?.state == TourRecord.State.UPLOADING || it.tourRecord?.state == TourRecord.State.PROCESSING }
            .map { it.id }
        val stopped = _jobs.value.filterValues { it.inSettings }.keys
        (unfinished + stopped).distinct().forEach(::start)
    }

    /** Makes the tour for a scan, from wherever it had got to. */
    fun start(id: String) {
        if (running[id]?.isActive == true) return
        running[id] = store.scope.launch { run(id) }
    }

    /** Stops making the tour and removes the scan from the server. */
    fun cancel(id: String) {
        running.remove(id)?.cancel()
        _jobs.update { it - id }
        val scan = store.get(id) ?: return
        store.uploadZip(scan).delete()
        File(scan.dir, "tour.html.part").delete()
        val record = scan.tourRecord ?: return
        store.setTour(id, null)
        val api = api() ?: return
        store.scope.launch { forget(api, record.serverId) }
    }

    private fun api() = settings.apiUrl.toHttpUrlOrNull()?.let { Api(client, it.toString(), settings.apiKey) }

    private suspend fun run(id: String) {
        val scan = store.get(id) ?: return
        val building = scan.tourRecord?.state == TourRecord.State.PROCESSING
        show(id, TourJob(if (building) TourJob.Phase.QUEUED else TourJob.Phase.UPLOADING, "Connecting to the server"))
        val api = api() ?: return stop(id, "The server address in Settings is not a web address.", inSettings = true)
        try {
            val record = scan.tourRecord?.takeIf { it.state == TourRecord.State.PROCESSING } ?: upload(api, scan)
            val result = build(api, id, record)
            val tour = result.files["tour"]
            if (result.status == "failed" || tour == null) {
                val why = result.error
                    ?: if (result.status == "failed") "The server could not build the tour." else "The server built the 3D scene but could not pack it into a tour."
                store.setTour(id, record.copy(state = TourRecord.State.FAILED, error = why, warnings = result.warnings))
            } else {
                download(api, scan, record.serverId, tour, result.files["plan"])
                store.setTour(id, record.copy(state = TourRecord.State.DONE, metrics = result.metrics, warnings = result.warnings))
            }
            _jobs.update { it - id }
        } catch (e: HttpError) {
            val record = store.get(id)?.tourRecord
            when {
                e.code == 401 -> stop(id, "The server did not accept the API key.", inSettings = true)
                e.code == 404 && record == null -> stop(id, "There is no scan server at this address.", inSettings = true)
                record == null -> stop(id, e.message!!)
                e.code == 404 -> {
                    store.setTour(id, null)
                    stop(id, "The server no longer has this scan. Create the tour again.")
                }
                else -> {
                    store.setTour(id, record.copy(state = TourRecord.State.FAILED, error = e.message))
                    _jobs.update { it - id }
                }
            }
        } catch (e: StorageError) {
            stop(id, "Could not write to this phone's storage. Free some space and try again.")
        }
    }

    /** Gets the whole zip onto the server and the job started. */
    private suspend fun upload(api: Api, scan: Scan): TourRecord {
        val zip = store.uploadZip(scan)
        // an upload can only be continued with the very zip it was begun with
        var record = scan.tourRecord?.takeIf { it.state == TourRecord.State.UPLOADING && zip.length() == it.zipBytes }
        if (record == null) {
            scan.tourRecord?.let { old -> store.scope.launch { forget(api, old.serverId) } }
            show(scan.id, TourJob(TourJob.Phase.UPLOADING, "Getting the photos ready"))
            try {
                store.writeZip(scan, zip)
            } catch (e: IOException) {
                throw StorageError(e)
            }
            val made = retrying(scan.id) { api.create(scan.name, scan.stats.frames, zip.length()) }
            record = TourRecord(made.id, TourRecord.State.UPLOADING, zip.length(), made.chunkBytes)
            store.setTour(scan.id, record)
        }
        val serverId = record.serverId
        val chunks = Chunks(record.zipBytes, record.chunkBytes)
        val megabytes = record.zipBytes.megabytes()
        retrying(scan.id) {
            repeat(3) {
                val server = api.status(serverId)
                if (server.status != "uploading") return@retrying       // already started; only the reply got lost
                if (chunks.missing(server.chunks).isEmpty()) {
                    api.start(serverId, chunks.count)
                    return@retrying
                }
                reporting<Long>(
                    scan.id,
                    { sent -> TourJob(TourJob.Phase.UPLOADING, "Uploading photos", "${sent.megabytes()} of $megabytes MB", sent.toFloat() / record.zipBytes) },
                ) { report -> api.sendMissing(serverId, zip, chunks, server.chunks, report) }
            }
            throw HttpError(0, "The server did not keep the upload.")
        }
        zip.delete()
        return record.copy(state = TourRecord.State.PROCESSING).also { store.setTour(scan.id, it) }
    }

    /** Waits for the server to finish or give up, showing how far it is. */
    private suspend fun build(api: Api, id: String, record: TourRecord): ServerScan {
        while (true) {
            val server = retrying(id) { api.status(record.serverId) }
            when (server.status) {
                "done", "failed" -> return server
                "running" -> show(id, TourJob(TourJob.Phase.BUILDING, stageName(server.stage), server.message, server.progress))
                else -> show(id, TourJob(TourJob.Phase.QUEUED, "Waiting for a free computer", server.message))
            }
            delay(POLL_MS)
        }
    }

    private suspend fun download(api: Api, scan: Scan, serverId: String, tour: String, plan: String?) {
        if (plan != null) {
            try {       // a nice extra: the tour does not wait for it
                api.download(serverId, plan, scan.plan) { _, _ -> }
            } catch (_: IOException) {
                scan.plan.delete()
            } catch (_: HttpError) {
            }
        }
        val part = File(scan.dir, "tour.html.part")
        retrying(scan.id) {
            reporting<Pair<Long, Long>>(
                scan.id,
                { (done, total) ->
                    if (total > 0) TourJob(TourJob.Phase.DOWNLOADING, "Downloading the tour", "${done.megabytes()} of ${total.megabytes()} MB", done.toFloat() / total)
                    else TourJob(TourJob.Phase.DOWNLOADING, "Downloading the tour", "${done.megabytes()} MB")
                },
            ) { report -> api.download(serverId, tour, part) { done, total -> report(done to total) } }
        }
        if (!part.renameTo(scan.tour)) throw StorageError(IOException("could not save the tour"))
    }

    /** Best effort: the server tidies up after itself if this does not arrive. */
    private suspend fun forget(api: Api, serverId: String) {
        try {
            api.delete(serverId)
        } catch (_: IOException) {
        } catch (_: HttpError) {
        }
    }

    /** Keeps trying while the trouble is the connection or a busy server, backing off up to 15 seconds. */
    private suspend fun <T> retrying(id: String, block: suspend () -> T): T {
        var waitMs = 1_000L
        while (true) {
            try {
                return block()
            } catch (_: IOException) {
            } catch (e: HttpError) {
                if (!e.passing) throw e
            }
            _jobs.update { all -> all[id]?.let { all + (id to it.copy(waiting = true)) } ?: all }
            delay(waitMs)
            waitMs = min(waitMs * 2, 15_000L)
        }
    }

    /**
     * Runs [work], showing what it reports. The reports come from network threads; they are shown from the job's
     * own coroutine, so that nothing can appear after the job was cancelled.
     */
    private suspend fun <P : Any> reporting(id: String, describe: (P) -> TourJob, work: suspend ((P) -> Unit) -> Unit) = coroutineScope {
        val latest = MutableStateFlow<P?>(null)
        val shower = launch { latest.filterNotNull().collect { show(id, describe(it)) } }
        try {
            work { latest.value = it }
        } finally {
            shower.cancel()
        }
    }

    private fun show(id: String, job: TourJob) = _jobs.update { it + (id to job) }

    private fun stop(id: String, error: String, inSettings: Boolean = false) = _jobs.update { all ->
        all[id]?.let { all + (id to it.copy(waiting = false, error = error, inSettings = inSettings)) } ?: all
    }

    private fun stageName(stage: String) = when (stage) {
        "frames" -> "Checking the photos"
        "poses" -> "Working out where each photo was taken"
        "refine" -> "Fine-tuning the camera positions"
        "train" -> "Building the 3D scene"
        "export" -> "Packing the tour"
        "mesh" -> "Making the 3D model and floor plan"
        else -> "Building the tour"
    }

    private fun Long.megabytes() = (this + 500_000) / 1_000_000
}
