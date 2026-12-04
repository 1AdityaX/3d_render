package com.roomsplat.capture

import kotlinx.coroutines.suspendCancellableCoroutine
import okhttp3.Call
import okhttp3.Callback
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import okio.BufferedSink
import org.json.JSONException
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.math.min

/** The server answered, but not with success. A connection that fails is an IOException instead. */
class HttpError(val code: Int, detail: String) : Exception(detail) {
    /** Worth sending the same request again: the server is busy or briefly broken. */
    val passing get() = code >= 500 || code == 408 || code == 429
}

/** This phone could not store a file: retrying the network will not help. */
class StorageError(cause: IOException) : Exception(cause)

/** How the zip is cut up for sending. */
class Chunks(private val totalBytes: Long, private val chunkBytes: Long) {
    val count = ((totalBytes + chunkBytes - 1) / chunkBytes).toInt()

    fun offset(index: Int) = index * chunkBytes
    fun length(index: Int) = min(chunkBytes, totalBytes - offset(index))
    fun missing(received: Set<Int>) = (0 until count).filter { it !in received }
    fun bytesIn(received: Set<Int>) = (0 until count).filter { it in received }.sumOf { length(it) }
}

/** GET /scans/{id}: where the server is with a scan. */
class ServerScan(
    val status: String,               // uploading, queued, running, done, failed
    val stage: String,                // while running: frames, poses, refine, train, export, mesh
    val progress: Float,              // 0..1 over the whole job
    val message: String,
    val error: String?,
    val chunks: Set<Int>,             // parts of the zip received so far
    val files: Map<String, String>,   // when done: role to file name
    val metrics: Map<String, String>,
    val warnings: List<String>,       // what the reconstruction has to say about the scan, in plain sentences
) {
    companion object {
        fun parse(json: String): ServerScan {
            val j = JSONObject(json)
            fun strings(key: String) = j.optJSONObject(key)
                ?.let { o -> o.keys().asSequence().filter { !o.isNull(it) }.associateWith { o.get(it).toString() } }.orEmpty()
            return ServerScan(
                status = j.getString("status"),
                stage = if (j.isNull("stage")) "" else j.getString("stage"),
                progress = j.optDouble("progress", 0.0).toFloat().coerceIn(0f, 1f),
                message = if (j.isNull("message")) "" else j.getString("message"),
                error = if (j.isNull("error")) null else j.getString("error"),
                chunks = j.optJSONArray("chunks")?.let { a -> (0 until a.length()).map(a::getInt).toSet() }.orEmpty(),
                files = strings("files"),
                metrics = strings("metrics"),
                warnings = j.optJSONArray("warnings")?.let { a -> (0 until a.length()).map(a::getString) }.orEmpty(),
            )
        }
    }
}

class NewScan(val id: String, val chunkBytes: Long)

/** The backend that turns a scan into a 3D tour. Every call throws IOException or HttpError when it does not succeed. */
class Api(private val client: OkHttpClient, baseUrl: String, private val key: String) {
    private val base = baseUrl.trimEnd('/')

    suspend fun create(name: String, frames: Int, bytes: Long): NewScan {
        val body = JSONObject().put("name", name).put("frames", frames).put("bytes", bytes)
        return send(request("/scans").post(json(body))) {
            val j = JSONObject(it.body!!.string())
            NewScan(j.getString("id"), j.getLong("chunk_bytes").also { n -> if (n <= 0) throw JSONException("chunk_bytes") })
        }
    }

    suspend fun status(id: String): ServerScan = send(request("/scans/$id")) { ServerScan.parse(it.body!!.string()) }

    /** Tells the server all [chunks] parts are up, which starts the job. Harmless to repeat. */
    suspend fun start(id: String, chunks: Int) =
        send(request("/scans/$id/start").post(json(JSONObject().put("chunks", chunks)))) { }

    suspend fun delete(id: String) = send(request("/scans/$id").delete()) { }

    /**
     * Sends the parts of [zip] that are not in [received]. If it fails part-way, ask the server what it has
     * and call again: parts are whole or absent, and a part sent twice simply replaces itself.
     * [sent] is told how many bytes of the zip are up so far, from a network thread.
     */
    suspend fun sendMissing(id: String, zip: File, chunks: Chunks, received: Set<Int>, sent: (Long) -> Unit) {
        var done = chunks.bytesIn(received)
        sent(done)
        for (index in chunks.missing(received)) {
            val before = done
            val part = FilePart(zip, chunks.offset(index), chunks.length(index)) { sent(before + it) }
            send(request("/scans/$id/chunks/$index").put(part)) { }
            done += chunks.length(index)
        }
    }

    /** Streams a result file to [to]. [progress] gets bytes so far and the total (-1 if the server does not say). */
    suspend fun download(id: String, name: String, to: File, progress: (Long, Long) -> Unit) =
        send(request("/scans/$id/files/$name")) { response ->
            val body = response.body!!
            val total = body.contentLength()
            val out = try {
                to.outputStream()
            } catch (e: IOException) {
                throw StorageError(e)
            }
            out.use {
                val buffer = ByteArray(64 * 1024)
                var done = 0L
                val input = body.byteStream()
                while (true) {
                    val n = input.read(buffer)
                    if (n < 0) break
                    try {
                        out.write(buffer, 0, n)
                    } catch (e: IOException) {
                        throw StorageError(e)
                    }
                    done += n
                    progress(done, total)
                }
            }
        }

    private fun request(path: String) = Request.Builder().url(base + path).header("Authorization", "Bearer $key")

    private fun json(body: JSONObject) = body.toString().toRequestBody("application/json; charset=utf-8".toMediaType())

    /** Runs the request; cancelling the coroutine closes the connection. [read] runs on a network thread. */
    private suspend fun <T> send(request: Request.Builder, read: (Response) -> T): T = suspendCancellableCoroutine { cont ->
        val call = client.newCall(request.build())
        cont.invokeOnCancellation { call.cancel() }
        call.enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) = cont.resumeWithException(e)

            override fun onResponse(call: Call, response: Response) = response.use {
                try {
                    if (!it.isSuccessful) throw HttpError(it.code, detail(it))
                    cont.resume(read(it))
                } catch (e: JSONException) {
                    cont.resumeWithException(HttpError(it.code, "The server sent a reply this app does not understand."))
                } catch (e: Exception) {
                    cont.resumeWithException(e)
                }
            }
        })
    }

    private fun detail(response: Response): String {
        val text = try {
            JSONObject(response.body!!.string()).optString("detail")
        } catch (_: JSONException) {
            ""
        } catch (_: IOException) {
            ""
        }
        return text.ifBlank { "The server answered with error ${response.code}." }
    }
}

/** One part of a file as a request body. [sent] is told how many of its bytes have gone out. */
private class FilePart(val file: File, val offset: Long, val length: Long, val sent: (Long) -> Unit) : RequestBody() {
    override fun contentType() = "application/octet-stream".toMediaType()
    override fun contentLength() = length

    override fun writeTo(sink: BufferedSink) {
        RandomAccessFile(file, "r").use { raf ->
            raf.seek(offset)
            val buffer = ByteArray(64 * 1024)
            var done = 0L
            while (done < length) {
                val n = raf.read(buffer, 0, min(buffer.size.toLong(), length - done).toInt())
                if (n < 0) throw IOException("the zip is shorter than expected")
                sink.write(buffer, 0, n)
                done += n
                sent(done)
            }
        }
    }
}
