package com.roomsplat.capture

import kotlinx.coroutines.runBlocking
import okhttp3.OkHttpClient
import okhttp3.mockwebserver.Dispatcher
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okhttp3.mockwebserver.RecordedRequest
import okhttp3.mockwebserver.SocketPolicy
import okio.Buffer
import org.json.JSONArray
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.io.IOException
import java.util.TreeMap
import kotlin.random.Random

class ChunksTest {
    @Test fun `cuts into equal parts and a remainder`() {
        val c = Chunks(totalBytes = 2500, chunkBytes = 1000)
        assertEquals(3, c.count)
        assertEquals(listOf(0L, 1000L, 2000L), (0 until 3).map(c::offset))
        assertEquals(listOf(1000L, 1000L, 500L), (0 until 3).map(c::length))
    }

    @Test fun `a total that divides evenly has no empty last part`() {
        val c = Chunks(totalBytes = 3000, chunkBytes = 1000)
        assertEquals(3, c.count)
        assertEquals(1000L, c.length(2))
        assertEquals(1, Chunks(totalBytes = 10, chunkBytes = 1000).count)
    }

    @Test fun `knows what is still to send`() {
        val c = Chunks(totalBytes = 4200, chunkBytes = 1000)
        assertEquals(listOf(0, 1, 2, 3, 4), c.missing(emptySet()))
        assertEquals(listOf(1, 4), c.missing(setOf(0, 2, 3)))
        assertEquals(2200L, c.bytesIn(setOf(0, 2, 4, 9)))       // an index the zip does not have is ignored
        assertTrue(c.missing(setOf(0, 1, 2, 3, 4)).isEmpty())
    }
}

class ServerScanTest {
    @Test fun `reads a running scan`() {
        val s = ServerScan.parse(
            """{"id":"a1","name":"Room 1","status":"running","stage":"train","progress":0.42,
               "message":"Training: step 6300 of 15000","error":null,"chunks":[0,1,2],"files":{},"metrics":{}}""",
        )
        assertEquals("running", s.status)
        assertEquals("train", s.stage)
        assertEquals(0.42f, s.progress, 1e-6f)
        assertEquals("Training: step 6300 of 15000", s.message)
        assertNull(s.error)
        assertEquals(setOf(0, 1, 2), s.chunks)
    }

    @Test fun `reads a finished scan with whatever files and metrics it has`() {
        val s = ServerScan.parse(
            """{"id":"a1","name":"Room 1","status":"done","stage":null,"progress":1.0,"message":"Done","error":null,"chunks":[],
               "files":{"tour":"tour.html","splat":"room.sog"},
               "metrics":{"test_psnr":27.431,"frames_used":138,"room_size":"3.8 m x 2.8 m","minutes":11.4,"skipped":null},
               "warnings":["12 of 150 photos could not be matched to any other and are left out"]}""",
        )
        assertEquals("tour.html", s.files["tour"])
        assertNull(s.files["mesh"])
        assertEquals("", s.stage)
        assertEquals(27.431, s.metrics.getValue("test_psnr").toDouble(), 1e-9)
        assertEquals(138.0, s.metrics.getValue("frames_used").toDouble(), 0.0)
        assertEquals("3.8 m x 2.8 m", s.metrics["room_size"])
        assertFalse("skipped" in s.metrics)
        assertEquals(listOf("12 of 150 photos could not be matched to any other and are left out"), s.warnings)
    }

    @Test fun `reads a failed scan and one with fields left out`() {
        val failed = ServerScan.parse("""{"status":"failed","error":"Too few photos could be matched","progress":0.2}""")
        assertEquals("Too few photos could be matched", failed.error)
        val bare = ServerScan.parse("""{"status":"queued"}""")
        assertEquals(0f, bare.progress, 0f)
        assertEquals("", bare.message)
        assertTrue(bare.chunks.isEmpty() && bare.files.isEmpty() && bare.metrics.isEmpty() && bare.warnings.isEmpty())
    }
}

/** The backend as the contract describes it, kept in memory, with ways to make it misbehave. */
private class FakeBackend : Dispatcher() {
    val parts = TreeMap<Int, ByteArray>()
    val puts = ArrayList<Int>()
    var started: Int? = null
    var failPut: (index: Int, attempt: Int) -> MockResponse? = { _, _ -> null }
    var tour = ByteArray(0)

    override fun dispatch(request: RecordedRequest): MockResponse {
        if (request.getHeader("Authorization") != "Bearer secret") return json(401, """{"detail":"Invalid API key"}""")
        val path = request.path!!
        val chunk = Regex("/scans/s1/chunks/(\\d+)").matchEntire(path)
        return when {
            request.method == "POST" && path == "/scans" -> json(200, """{"id":"s1","chunk_bytes":1000}""")
            request.method == "PUT" && chunk != null -> {
                val index = chunk.groupValues[1].toInt()
                puts += index
                failPut(index, puts.count { it == index }) ?: run {
                    parts[index] = request.body.readByteArray()
                    json(200, """{"index":$index}""")
                }
            }
            request.method == "GET" && path == "/scans/s1" -> json(
                200,
                JSONObject().put("id", "s1").put("status", if (started == null) "uploading" else "queued").put("chunks", JSONArray(parts.keys)).toString(),
            )
            request.method == "POST" && path == "/scans/s1/start" -> {
                started = JSONObject(request.body.readUtf8()).getInt("chunks")
                json(200, """{"status":"queued"}""")
            }
            request.method == "GET" && path == "/scans/s1/files/tour.html" -> MockResponse().setBody(Buffer().write(tour))
            request.method == "DELETE" && path == "/scans/s1" -> json(200, "{}")
            else -> json(404, """{"detail":"Not found"}""")
        }
    }

    fun assembled() = parts.values.fold(ByteArray(0)) { all, part -> all + part }

    private fun json(code: Int, body: String) = MockResponse().setResponseCode(code).setBody(body)
}

class ApiTest {
    @get:Rule val folder = TemporaryFolder()
    private val server = MockWebServer()
    private val backend = FakeBackend().also { server.dispatcher = it }
    // without OkHttp's own silent retry, so that a dropped connection reaches the code under test
    private val client = OkHttpClient.Builder().retryOnConnectionFailure(false).build()
    private val api by lazy { Api(client, server.url("/").toString(), "secret") }
    private val chunks = Chunks(totalBytes = 4200, chunkBytes = 1000)

    @After fun stop() = server.shutdown()

    private fun zip(): File = folder.newFile("scan.zip").apply { writeBytes(Random(7).nextBytes(4200)) }

    @Test fun `uploads a scan in parts and starts the job`() = runBlocking {
        val zip = zip()
        val made = api.create("Room 1", 142, zip.length())
        assertEquals("s1", made.id)
        assertEquals(1000L, made.chunkBytes)
        val sent = ArrayList<Long>()
        api.sendMissing("s1", zip, chunks, emptySet()) { synchronized(sent) { sent += it } }
        assertEquals(listOf(0, 1, 2, 3, 4), backend.puts)
        assertArrayEquals(zip.readBytes(), backend.assembled())
        assertEquals(4200L, sent.last())
        assertEquals(sent.sorted(), sent)
        api.start("s1", chunks.count)
        assertEquals(5, backend.started)
        assertEquals("queued", api.status("s1").status)

        val create = server.takeRequest()
        assertEquals("Bearer secret", create.getHeader("Authorization"))
        val body = JSONObject(create.body.readUtf8())
        assertEquals("Room 1", body.getString("name"))
        assertEquals(142, body.getInt("frames"))
        assertEquals(4200L, body.getLong("bytes"))
        val put = server.takeRequest()
        assertEquals("application/octet-stream", put.getHeader("Content-Type"))
        assertEquals("1000", put.getHeader("Content-Length"))
    }

    @Test fun `after a server error the upload carries on with what is missing`() = runBlocking {
        val zip = zip()
        backend.failPut = { index, attempt -> if (index == 2 && attempt == 1) MockResponse().setResponseCode(503).setBody("""{"detail":"Busy"}""") else null }
        try {
            api.sendMissing("s1", zip, chunks, emptySet()) { }
            fail("the upload should have stopped")
        } catch (e: HttpError) {
            assertEquals(503, e.code)
            assertEquals("Busy", e.message)
            assertTrue(e.passing)
        }
        val received = api.status("s1").chunks
        assertEquals(setOf(0, 1), received)
        val sent = ArrayList<Long>()
        api.sendMissing("s1", zip, chunks, received) { synchronized(sent) { sent += it } }
        assertEquals(2000L, sent.first())                               // progress starts from what the server already has
        assertEquals(listOf(0, 1, 2, 2, 3, 4), backend.puts)            // nothing that arrived is sent again
        assertArrayEquals(zip.readBytes(), backend.assembled())
    }

    @Test fun `after a dropped connection the upload carries on with what is missing`() = runBlocking {
        val zip = zip()
        backend.failPut = { index, attempt -> if (index == 3 && attempt == 1) MockResponse().setSocketPolicy(SocketPolicy.DISCONNECT_AFTER_REQUEST) else null }
        try {
            api.sendMissing("s1", zip, chunks, emptySet()) { }
            fail("the upload should have stopped")
        } catch (_: IOException) {
        }
        val received = api.status("s1").chunks
        assertEquals(setOf(0, 1, 2), received)
        api.sendMissing("s1", zip, chunks, received) { }
        assertArrayEquals(zip.readBytes(), backend.assembled())
    }

    @Test fun `a part sent twice replaces itself`() = runBlocking {
        val zip = zip()
        api.sendMissing("s1", zip, chunks, emptySet()) { }
        api.sendMissing("s1", zip, chunks, setOf(0, 1, 3)) { }          // the server claims less than it has
        assertArrayEquals(zip.readBytes(), backend.assembled())
    }

    @Test fun `a wrong key is reported as such, not retried`() = runBlocking {
        val wrong = Api(client, server.url("/").toString(), "nope")
        try {
            wrong.create("Room 1", 10, 100)
            fail("should have been refused")
        } catch (e: HttpError) {
            assertEquals(401, e.code)
            assertEquals("Invalid API key", e.message)
            assertFalse(e.passing)
        }
    }

    @Test fun `an error without the usual body still says something`() = runBlocking {
        server.dispatcher = object : Dispatcher() {
            override fun dispatch(request: RecordedRequest) = MockResponse().setResponseCode(502).setBody("<html>Bad gateway</html>")
        }
        try {
            api.status("s1")
            fail("should have failed")
        } catch (e: HttpError) {
            assertEquals("The server answered with error 502.", e.message)
        }
    }

    @Test fun `a reply that makes no sense is an error, not a crash`() = runBlocking {
        server.dispatcher = object : Dispatcher() {
            override fun dispatch(request: RecordedRequest) = MockResponse().setBody("""{"id":"s1","chunk_bytes":0}""")
        }
        try {
            api.create("Room 1", 10, 100)
            fail("should have failed")
        } catch (e: HttpError) {
            assertFalse(e.passing)
        }
    }

    @Test fun `downloads the tour to a file and reports how far it is`() = runBlocking {
        backend.tour = Random(3).nextBytes(300_000)
        val to = File(folder.root, "tour.html.part")
        var last = 0L to 0L
        api.download("s1", "tour.html", to) { done, total -> last = done to total }
        assertArrayEquals(backend.tour, to.readBytes())
        assertEquals(300_000L to 300_000L, last)
    }

    @Test fun `a download cut short is an error`() = runBlocking {
        server.dispatcher = object : Dispatcher() {
            override fun dispatch(request: RecordedRequest) =
                MockResponse().setBody(Buffer().write(ByteArray(300_000))).setSocketPolicy(SocketPolicy.DISCONNECT_DURING_RESPONSE_BODY)
        }
        try {
            api.download("s1", "tour.html", File(folder.root, "tour.html.part")) { _, _ -> }
            fail("should have failed")
        } catch (_: IOException) {
        }
    }

    @Test fun `deletes a scan`() = runBlocking {
        api.delete("s1")
        assertEquals("DELETE", server.takeRequest().method)
    }
}
