package com.roomsplat.capture

import android.opengl.GLES11Ext
import android.opengl.GLES20
import com.google.ar.core.Coordinates2d
import com.google.ar.core.Frame
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

private fun floats(n: Int): FloatBuffer =
    ByteBuffer.allocateDirect(n * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()

private fun program(vertex: String, fragment: String): Int {
    fun shader(type: Int, src: String) = GLES20.glCreateShader(type).also {
        GLES20.glShaderSource(it, src)
        GLES20.glCompileShader(it)
        val ok = IntArray(1)
        GLES20.glGetShaderiv(it, GLES20.GL_COMPILE_STATUS, ok, 0)
        check(ok[0] != 0) { GLES20.glGetShaderInfoLog(it) }
    }
    return GLES20.glCreateProgram().also {
        GLES20.glAttachShader(it, shader(GLES20.GL_VERTEX_SHADER, vertex))
        GLES20.glAttachShader(it, shader(GLES20.GL_FRAGMENT_SHADER, fragment))
        GLES20.glLinkProgram(it)
    }
}

/** Draws ARCore's camera image full screen. */
class BackgroundRenderer {
    var textureId = 0
        private set
    private var prog = 0
    private val ndc = floats(8).apply { put(floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f)); position(0) }
    private val uv = floats(8)

    fun create() {
        val t = IntArray(1)
        GLES20.glGenTextures(1, t, 0)
        textureId = t[0]
        val target = GLES11Ext.GL_TEXTURE_EXTERNAL_OES
        GLES20.glBindTexture(target, textureId)
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        prog = program(
            """
            attribute vec2 aPos; attribute vec2 aUv; varying vec2 vUv;
            void main() { gl_Position = vec4(aPos, 0.0, 1.0); vUv = aUv; }
            """,
            """
            #extension GL_OES_EGL_image_external : require
            precision mediump float; varying vec2 vUv; uniform samplerExternalOES uTex;
            void main() { gl_FragColor = texture2D(uTex, vUv); }
            """,
        )
    }

    fun draw(frame: Frame) {
        if (frame.hasDisplayGeometryChanged()) {
            ndc.position(0); uv.position(0)
            frame.transformCoordinates2d(
                Coordinates2d.OPENGL_NORMALIZED_DEVICE_COORDINATES, ndc,
                Coordinates2d.TEXTURE_NORMALIZED, uv,
            )
            ndc.position(0); uv.position(0)
        }
        if (frame.timestamp == 0L) return   // no camera image yet
        GLES20.glDisable(GLES20.GL_DEPTH_TEST)
        GLES20.glDepthMask(false)
        GLES20.glUseProgram(prog)
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, textureId)
        val aPos = GLES20.glGetAttribLocation(prog, "aPos")
        val aUv = GLES20.glGetAttribLocation(prog, "aUv")
        GLES20.glVertexAttribPointer(aPos, 2, GLES20.GL_FLOAT, false, 0, ndc)
        GLES20.glVertexAttribPointer(aUv, 2, GLES20.GL_FLOAT, false, 0, uv)
        GLES20.glEnableVertexAttribArray(aPos)
        GLES20.glEnableVertexAttribArray(aUv)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
        GLES20.glDisableVertexAttribArray(aPos)
        GLES20.glDisableVertexAttribArray(aUv)
        GLES20.glDepthMask(true)
    }
}

/** Round dots in 3D: ARCore's tracked feature points, and the places where photos were taken. */
class DotRenderer {
    private var prog = 0
    private var buffer = floats(4 * 1024)

    fun create() {
        prog = program(
            """
            uniform mat4 uMvp; uniform float uSize; attribute vec4 aPoint; varying float vConf;
            void main() {
                gl_Position = uMvp * vec4(aPoint.xyz, 1.0);
                gl_PointSize = uSize / max(gl_Position.w, 0.3);   // nearer dots are bigger
                vConf = aPoint.w;
            }
            """,
            """
            precision mediump float; uniform vec4 uColor; varying float vConf;
            void main() {
                vec2 d = gl_PointCoord - 0.5;
                if (dot(d, d) > 0.25) discard;
                gl_FragColor = vec4(uColor.rgb, uColor.a * clamp(vConf, 0.3, 1.0));
            }
            """,
        )
    }

    /** points: x, y, z, confidence (0..1) per dot. */
    fun draw(points: FloatBuffer, count: Int, mvp: FloatArray, rgba: FloatArray, size: Float) {
        if (count == 0) return
        if (buffer.capacity() < count * 4) buffer = floats(count * 4 * 2)
        buffer.clear()
        points.position(0)
        points.limit(count * 4)
        buffer.put(points)
        buffer.position(0)
        points.limit(points.capacity())

        GLES20.glEnable(GLES20.GL_BLEND)
        GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA)
        GLES20.glUseProgram(prog)
        GLES20.glUniformMatrix4fv(GLES20.glGetUniformLocation(prog, "uMvp"), 1, false, mvp, 0)
        GLES20.glUniform4fv(GLES20.glGetUniformLocation(prog, "uColor"), 1, rgba, 0)
        GLES20.glUniform1f(GLES20.glGetUniformLocation(prog, "uSize"), size)
        val a = GLES20.glGetAttribLocation(prog, "aPoint")
        GLES20.glVertexAttribPointer(a, 4, GLES20.GL_FLOAT, false, 0, buffer)
        GLES20.glEnableVertexAttribArray(a)
        GLES20.glDrawArrays(GLES20.GL_POINTS, 0, count)
        GLES20.glDisableVertexAttribArray(a)
        GLES20.glDisable(GLES20.GL_BLEND)
    }
}

/** A growable list of dots kept in a direct buffer. */
class DotList(capacity: Int) {
    var buffer: FloatBuffer = floats(capacity * 4)
        private set
    var count = 0
        private set

    fun add(x: Float, y: Float, z: Float) {
        if ((count + 1) * 4 > buffer.capacity()) {
            val bigger = floats(buffer.capacity() * 2)
            buffer.position(0); buffer.limit(count * 4)
            bigger.put(buffer)
            buffer = bigger
        }
        buffer.limit(buffer.capacity())
        buffer.position(count * 4)
        buffer.put(x).put(y).put(z).put(1f)
        count++
    }

    fun clear() {
        count = 0
    }
}

/** Draws a Camera2 preview from a SurfaceTexture, upright on a screen turned [displayDeg] from the phone's natural upright. */
class PreviewRenderer {
    var textureId = 0
        private set
    private var prog = 0
    private val quad = floats(8).apply { put(floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f)); position(0) }

    fun create() {
        val t = IntArray(1)
        GLES20.glGenTextures(1, t, 0)
        textureId = t[0]
        val target = GLES11Ext.GL_TEXTURE_EXTERNAL_OES
        GLES20.glBindTexture(target, textureId)
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        // Camera2 sets the texture transform so the image is upright in the phone's natural orientation;
        // uTurn turns the screen's coordinates into that orientation first.
        prog = program(
            """
            attribute vec2 aPos; uniform mat4 uSt; uniform mat2 uTurn; varying vec2 vUv;
            void main() {
                vec2 p = uTurn * (aPos * 0.5) + 0.5;
                vUv = (uSt * vec4(p, 0.0, 1.0)).xy;
                gl_Position = vec4(aPos, 0.0, 1.0);
            }
            """,
            """
            #extension GL_OES_EGL_image_external : require
            precision mediump float; varying vec2 vUv; uniform samplerExternalOES uTex;
            void main() { gl_FragColor = texture2D(uTex, vUv); }
            """,
        )
    }

    fun draw(st: FloatArray, displayDeg: Int) {
        val a = Math.toRadians(displayDeg.toDouble())
        val c = Math.cos(a).toFloat()
        val s = Math.sin(a).toFloat()
        GLES20.glDisable(GLES20.GL_DEPTH_TEST)
        GLES20.glUseProgram(prog)
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, textureId)
        GLES20.glUniformMatrix4fv(GLES20.glGetUniformLocation(prog, "uSt"), 1, false, st, 0)
        // column-major: p.x = c*x + s*y, p.y = -s*x + c*y
        GLES20.glUniformMatrix2fv(GLES20.glGetUniformLocation(prog, "uTurn"), 1, false, floatArrayOf(c, -s, s, c), 0)
        val aPos = GLES20.glGetAttribLocation(prog, "aPos")
        GLES20.glVertexAttribPointer(aPos, 2, GLES20.GL_FLOAT, false, 0, quad)
        GLES20.glEnableVertexAttribArray(aPos)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
        GLES20.glDisableVertexAttribArray(aPos)
    }
}

/**
 * Paints the coverage map over the camera view: a blue veil over directions no photo has covered yet, lighter once
 * one photo has seen them, and a faint grid over what is done, so the room looks scanned in as you go.
 */
class CoverageRenderer {
    private var prog = 0
    private var texture = 0
    private var shownVersion = -1
    private val pixels = ByteBuffer.allocateDirect(CoverageMap.COLS * CoverageMap.ROWS)
    private val quad = floats(8).apply { put(floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f)); position(0) }
    private val ray = FloatArray(9)

    fun create() {
        val t = IntArray(1)
        GLES20.glGenTextures(1, t, 0)
        texture = t[0]
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texture)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_REPEAT)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        shownVersion = -1
        prog = program(
            """
            attribute vec2 aPos; varying vec2 vNdc;
            void main() { vNdc = aPos; gl_Position = vec4(aPos, 0.0, 1.0); }
            """,
            """
            precision highp float;
            varying vec2 vNdc; uniform mat3 uRay; uniform sampler2D uCov; uniform vec2 uBand;
            const float PI = 3.14159265;
            void main() {
                vec3 d = normalize(uRay * vec3(vNdc, 1.0));
                float lat = asin(clamp(d.y, -1.0, 1.0));
                vec2 uv = vec2(atan(d.z, d.x) / (2.0 * PI) + 0.5, lat / PI + 0.5);
                float done = texture2D(uCov, uv).r;
                float inBand = step(uBand.x, lat) * step(lat, uBand.y);
                float veil = (1.0 - done) * 0.5 * inBand;
                vec2 g = fract(uv * vec2(${CoverageMap.COLS}.0, ${CoverageMap.ROWS}.0));
                float edge = min(min(g.x, 1.0 - g.x), min(g.y, 1.0 - g.y));
                float grid = (1.0 - smoothstep(0.0, 0.05, edge)) * smoothstep(0.3, 0.9, done) * 0.3 * inBand;
                // premultiplied: blue veil, white grid lines
                vec3 rgb = vec3(0.36, 0.34, 0.95) * veil + vec3(1.0) * grid;
                gl_FragColor = vec4(rgb, veil + grid * (1.0 - veil));
            }
            """,
        )
    }

    /**
     * [c2w]: the displayed view's camera-to-world (column-major 4x4, looking along -z). The view's edges are at
     * tan-angles [tanX], [tanY] from its centre, which sits at tan-offsets [offX], [offY].
     */
    fun draw(map: CoverageMap, c2w: FloatArray, tanX: Float, tanY: Float, offX: Float = 0f, offY: Float = 0f) {
        if (map.version != shownVersion) {
            pixels.position(0)
            pixels.put(map.cells)
            pixels.position(0)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texture)
            GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1)
            GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_LUMINANCE, CoverageMap.COLS, CoverageMap.ROWS, 0,
                GLES20.GL_LUMINANCE, GLES20.GL_UNSIGNED_BYTE, pixels)
            shownVersion = map.version
        }
        // screen (x, y, 1) -> camera ray (x * tanX + offX, y * tanY + offY, -1) -> world: uRay = R * that (column-major)
        for (row in 0 until 3) {
            ray[row] = c2w[row] * tanX
            ray[3 + row] = c2w[4 + row] * tanY
            ray[6 + row] = c2w[row] * offX + c2w[4 + row] * offY - c2w[8 + row]
        }
        GLES20.glEnable(GLES20.GL_BLEND)
        GLES20.glBlendFunc(GLES20.GL_ONE, GLES20.GL_ONE_MINUS_SRC_ALPHA)
        GLES20.glUseProgram(prog)
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texture)
        GLES20.glUniform1i(GLES20.glGetUniformLocation(prog, "uCov"), 0)
        GLES20.glUniformMatrix3fv(GLES20.glGetUniformLocation(prog, "uRay"), 1, false, ray, 0)
        GLES20.glUniform2f(GLES20.glGetUniformLocation(prog, "uBand"),
            Math.toRadians(CoverageMap.BOTTOM_DEG).toFloat(), Math.toRadians(CoverageMap.TOP_DEG).toFloat())
        val aPos = GLES20.glGetAttribLocation(prog, "aPos")
        GLES20.glVertexAttribPointer(aPos, 2, GLES20.GL_FLOAT, false, 0, quad)
        GLES20.glEnableVertexAttribArray(aPos)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
        GLES20.glDisableVertexAttribArray(aPos)
        GLES20.glDisable(GLES20.GL_BLEND)
    }
}
