package com.chessar.offline.vision

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfFloat
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Size
import org.opencv.core.TermCriteria
import org.opencv.video.Video
import java.nio.FloatBuffer
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

data class DetectedHead(
    val centerX: Float,
    val topY: Float,
    val width: Float,
    val height: Float,
    val rollDegrees: Float,
    val trackId: Int = 0
)

data class PoseKeypoint(val x: Float, val y: Float, val vis: Float)

/**
 * 360-degree offline multi-human head tracker combining:
 * 1. YOLO11n-pose FP16 ONNX (human_pose.onnx, 384x384): detects ALL humans from front, 3/4,
 *    side profile, looking down at the chessboard, and even from behind (back of head).
 * 2. 60 FPS OpenCV Lucas-Kanade optical flow per tracked head between AI keyframes so hats stay
 *    glued to moving heads with zero lag even while Chess AI is running.
 * 3. Persistent track IDs + per-head 1-Euro temporal smoothing + 550ms grace period so hats
 *    never flicker when someone turns their head quickly.
 */
class HumanHeadDetector(
    context: Context,
    private val ortEnv: OrtEnvironment
) : AutoCloseable {

    private val session: OrtSession
    private val inputName: String

    private val tracksLock = Any()
    private val activeTracks = mutableListOf<HeadTrack>()
    private var nextTrackId = 1
    private var prevGray: Mat? = null

    companion object {
        const val MODEL_ASSET = "models/human_pose.onnx"
        const val INPUT_SIZE = 384
        private const val TRACK_GRACE_MS = 550L
    }

    private class HeadTrack(
        val id: Int,
        var head: DetectedHead,
        var lastAiSeenMs: Long
    ) {
        val fx = OneEuroFilter(minCutoff = 2.2f, beta = 0.04f)
        val fy = OneEuroFilter(minCutoff = 2.2f, beta = 0.04f)
        val fw = OneEuroFilter(minCutoff = 1.4f, beta = 0.02f)
        val fh = OneEuroFilter(minCutoff = 1.4f, beta = 0.02f)
        val fr = OneEuroFilter(minCutoff = 1.6f, beta = 0.02f)

        fun smoothUpdate(raw: DetectedHead, timestampSec: Double, nowMs: Long, fromAi: Boolean): DetectedHead {
            val smoothed = DetectedHead(
                centerX = fx.filter(raw.centerX, timestampSec),
                topY = fy.filter(raw.topY, timestampSec),
                width = fw.filter(raw.width, timestampSec),
                height = fh.filter(raw.height, timestampSec),
                rollDegrees = fr.filter(raw.rollDegrees, timestampSec),
                trackId = id
            )
            head = smoothed
            if (fromAi) lastAiSeenMs = nowMs
            return smoothed
        }
    }

    init {
        val modelBytes = context.assets.open(MODEL_ASSET).use { it.readBytes() }
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(2, 4))
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            runCatching { addXnnpack(emptyMap()) }
        }
        session = ortEnv.createSession(modelBytes, opts)
        inputName = session.inputNames.first()
    }

    /**
     * Runs YOLO11n-pose FP16 on [frameBitmap] and reconciles detections with persistent tracks.
     * Safe to invoke on a dedicated background thread independently of chess AI!
     */
    fun detectAndUpdateTracks(frameBitmap: Bitmap, nowMs: Long): List<DetectedHead> {
        val (tensor, scale, padX, padY) = preprocessLetterbox(frameBitmap)
        val output = try {
            tensor.use { inputTensor ->
                session.run(mapOf(inputName to inputTensor)).use { results ->
                    @Suppress("UNCHECKED_CAST")
                    (results[0].value as Array<Array<FloatArray>>)[0] // [56, 3024]
                }
            }
        } catch (_: Exception) {
            return getCurrentHeads(nowMs)
        }

        val detections = decodeHumanHeadsFromPoseOutput(
            output = output,
            scale = scale,
            padX = padX,
            padY = padY,
            imgW = frameBitmap.width,
            imgH = frameBitmap.height
        )

        val timestampSec = nowMs / 1000.0
        synchronized(tracksLock) {
            val unmatchedTracks = activeTracks.indices.toMutableSet()
            val unmatchedDets = detections.indices.toMutableSet()

            // Greedy nearest-neighbor matching weighted by head size
            while (unmatchedTracks.isNotEmpty() && unmatchedDets.isNotEmpty()) {
                var bestTi = -1
                var bestDi = -1
                var bestDist = Float.MAX_VALUE

                for (ti in unmatchedTracks) {
                    val tr = activeTracks[ti].head
                    val maxGate = max(tr.width * 1.6f, 110f)
                    for (di in unmatchedDets) {
                        val d = detections[di]
                        val dist = hypot((d.centerX - tr.centerX).toDouble(), (d.topY - tr.topY).toDouble()).toFloat()
                        if (dist < maxGate && dist < bestDist) {
                            bestDist = dist
                            bestTi = ti
                            bestDi = di
                        }
                    }
                }
                if (bestTi < 0) break

                val track = activeTracks[bestTi]
                val det = detections[bestDi]
                // Keep previous roll smoothly if side/back profile reported neutral 0°
                val mergedRoll = if (abs(det.rollDegrees) < 0.01f) track.head.rollDegrees * 0.85f else det.rollDegrees
                track.smoothUpdate(det.copy(rollDegrees = mergedRoll), timestampSec, nowMs, fromAi = true)
                unmatchedTracks.remove(bestTi)
                unmatchedDets.remove(bestDi)
            }

            // Spawn new tracks for unmatched humans
            for (di in unmatchedDets) {
                val det = detections[di]
                val track = HeadTrack(nextTrackId++, det, nowMs)
                track.smoothUpdate(det, timestampSec, nowMs, fromAi = true)
                activeTracks.add(track)
            }

            // Prune stale tracks after grace period
            activeTracks.removeAll { nowMs - it.lastAiSeenMs > TRACK_GRACE_MS }
            return activeTracks.map { it.head }
        }
    }

    /**
     * Ultra-fast (~3 ms) per-frame Lucas-Kanade optical flow update for all active heads.
     * Keeps hats locked to moving people at 30-60 FPS between YOLO pose keyframes.
     */
    fun trackHeadsWithOpticalFlow(currentGray: Mat, nowMs: Long): List<DetectedHead> {
        val timestampSec = nowMs / 1000.0
        synchronized(tracksLock) {
            activeTracks.removeAll { nowMs - it.lastAiSeenMs > TRACK_GRACE_MS }
            val pGray = prevGray
            if (pGray == null || pGray.size() != currentGray.size() || activeTracks.isEmpty()) {
                updatePrevGrayLocked(currentGray)
                return activeTracks.map { it.head }
            }

            val imgW = currentGray.cols().toFloat()
            val imgH = currentGray.rows().toFloat()

            // Sample 3x3 points inside each tracked head's upper-head/face region
            val allPts = ArrayList<Point>(activeTracks.size * 9)
            val trackRanges = ArrayList<IntRange>(activeTracks.size)

            for (track in activeTracks) {
                val h = track.head
                val startIdx = allPts.size
                for (gy in 0..2) {
                    for (gx in -1..1) {
                        val px = (h.centerX + gx * h.width * 0.28f).coerceIn(4f, imgW - 5f)
                        val py = (h.topY + h.height * (0.18f + gy * 0.26f)).coerceIn(4f, imgH - 5f)
                        allPts.add(Point(px.toDouble(), py.toDouble()))
                    }
                }
                trackRanges.add(startIdx until allPts.size)
            }

            val prevPts = MatOfPoint2f(*allPts.toTypedArray())
            val nextPts = MatOfPoint2f()
            val status = MatOfByte()
            val err = MatOfFloat()

            try {
                Video.calcOpticalFlowPyrLK(
                    pGray,
                    currentGray,
                    prevPts,
                    nextPts,
                    status,
                    err,
                    Size(17.0, 17.0),
                    2,
                    TermCriteria(TermCriteria.COUNT + TermCriteria.EPS, 15, 0.05)
                )

                val st = status.toArray()
                val pArr = prevPts.toArray()
                val nArr = nextPts.toArray()

                for (tIdx in activeTracks.indices) {
                    val range = trackRanges[tIdx]
                    val dxs = ArrayList<Float>(9)
                    val dys = ArrayList<Float>(9)
                    for (i in range) {
                        if (i < st.size && st[i].toInt() == 1) {
                            val dx = (nArr[i].x - pArr[i].x).toFloat()
                            val dy = (nArr[i].y - pArr[i].y).toFloat()
                            if (abs(dx) < imgW * 0.12f && abs(dy) < imgH * 0.12f) {
                                dxs.add(dx)
                                dys.add(dy)
                            }
                        }
                    }
                    if (dxs.size >= 3) {
                        dxs.sort(); dys.sort()
                        val medDx = dxs[dxs.size / 2]
                        val medDy = dys[dys.size / 2]
                        val cur = activeTracks[tIdx].head
                        val shifted = cur.copy(
                            centerX = (cur.centerX + medDx).coerceIn(0f, imgW),
                            topY = (cur.topY + medDy).coerceIn(0f, imgH)
                        )
                        activeTracks[tIdx].smoothUpdate(shifted, timestampSec, nowMs, fromAi = false)
                    }
                }
            } finally {
                prevPts.release(); nextPts.release(); status.release(); err.release()
                updatePrevGrayLocked(currentGray)
            }

            return activeTracks.map { it.head }
        }
    }

    fun getCurrentHeads(nowMs: Long): List<DetectedHead> = synchronized(tracksLock) {
        activeTracks.removeAll { nowMs - it.lastAiSeenMs > TRACK_GRACE_MS }
        activeTracks.map { it.head }
    }

    private fun updatePrevGrayLocked(gray: Mat) {
        prevGray?.release()
        prevGray = gray.clone()
    }

    private data class LetterboxInput(
        val tensor: OnnxTensor,
        val scale: Float,
        val padX: Int,
        val padY: Int
    )

    private fun preprocessLetterbox(bitmap: Bitmap): LetterboxInput {
        val iw = bitmap.width
        val ih = bitmap.height
        val scale = min(INPUT_SIZE.toFloat() / iw, INPUT_SIZE.toFloat() / ih)
        val nw = (iw * scale).roundToInt()
        val nh = (ih * scale).roundToInt()
        val padX = (INPUT_SIZE - nw) / 2
        val padY = (INPUT_SIZE - nh) / 2

        val canvasBitmap = Bitmap.createBitmap(INPUT_SIZE, INPUT_SIZE, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(canvasBitmap)
        canvas.drawColor(Color.rgb(114, 114, 114))
        val paint = Paint(Paint.FILTER_BITMAP_FLAG)
        canvas.drawBitmap(bitmap, null, Rect(padX, padY, padX + nw, padY + nh), paint)

        val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
        canvasBitmap.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
        canvasBitmap.recycle()

        val planeSize = INPUT_SIZE * INPUT_SIZE
        val floatBuf = FloatBuffer.allocate(3 * planeSize)
        val arr = floatBuf.array()
        for (i in 0 until planeSize) {
            val px = pixels[i]
            arr[i] = ((px shr 16) and 0xFF) / 255f
            arr[planeSize + i] = ((px shr 8) and 0xFF) / 255f
            arr[2 * planeSize + i] = (px and 0xFF) / 255f
        }
        val tensor = OnnxTensor.createTensor(ortEnv, floatBuf, longArrayOf(1, 3, INPUT_SIZE.toLong(), INPUT_SIZE.toLong()))
        return LetterboxInput(tensor, scale, padX, padY)
    }

    override fun close() {
        synchronized(tracksLock) {
            prevGray?.release()
            prevGray = null
            activeTracks.clear()
        }
        runCatching { session.close() }
    }
}

private data class RawPersonPose(
    val score: Float,
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val kpts: Array<PoseKeypoint> // 7 upper-body keypoints: nose, lEye, rEye, lEar, rEar, lShoulder, rShoulder
)

/**
 * Pure-Kotlin YOLO11n-pose decoder + NMS + 360-degree head estimator (unit-testable on JVM).
 * Works whether the human is facing the camera, in side profile, looking down, or facing away!
 */
fun decodeHumanHeadsFromPoseOutput(
    output: Array<FloatArray>,
    scale: Float,
    padX: Int,
    padY: Int,
    imgW: Int,
    imgH: Int,
    confThreshold: Float = 0.32f,
    iouThreshold: Float = 0.45f
): List<DetectedHead> {
    if (output.size < 26) return emptyList() // 5 + 7*3 = 26 minimum
    val numAnchors = output[0].size
    val persons = ArrayList<RawPersonPose>(16)

    for (i in 0 until numAnchors) {
        val score = output[4][i]
        if (score < confThreshold) continue
        val cx = (output[0][i] - padX) / scale
        val cy = (output[1][i] - padY) / scale
        val bw = output[2][i] / scale
        val bh = output[3][i] / scale

        val kpts = Array(7) { k ->
            PoseKeypoint(
                x = (output[5 + 3 * k][i] - padX) / scale,
                y = (output[5 + 3 * k + 1][i] - padY) / scale,
                vis = output[5 + 3 * k + 2][i]
            )
        }
        persons.add(
            RawPersonPose(
                score = score,
                x1 = (cx - bw * 0.5f).coerceIn(0f, imgW.toFloat()),
                y1 = (cy - bh * 0.5f).coerceIn(0f, imgH.toFloat()),
                x2 = (cx + bw * 0.5f).coerceIn(0f, imgW.toFloat()),
                y2 = (cy + bh * 0.5f).coerceIn(0f, imgH.toFloat()),
                kpts = kpts
            )
        )
    }

    persons.sortByDescending { it.score }
    val kept = ArrayList<RawPersonPose>(persons.size)
    for (p in persons) {
        if (kept.none { boxIoU(p, it) > iouThreshold }) {
            kept.add(p)
        }
    }

    return kept.mapNotNull { extractHeadFromPose(it.x1, it.y1, it.x2, it.y2, it.kpts) }
}

/**
 * Estimates exact hat anchor (centerX, topY, width, height, rollDegrees) from COCO upper-body keypoints:
 * [0]=nose, [1]=leftEye, [2]=rightEye, [3]=leftEar, [4]=rightEar, [5]=leftShoulder, [6]=rightShoulder.
 */
fun extractHeadFromPose(
    x1: Float,
    y1: Float,
    x2: Float,
    y2: Float,
    kpts: Array<PoseKeypoint>
): DetectedHead? {
    val visThr = 0.28f
    val nose = kpts[0].takeIf { it.vis >= visThr }
    val lEye = kpts[1].takeIf { it.vis >= visThr }
    val rEye = kpts[2].takeIf { it.vis >= visThr }
    val lEar = kpts[3].takeIf { it.vis >= visThr }
    val rEar = kpts[4].takeIf { it.vis >= visThr }
    val lSh = kpts[5].takeIf { it.vis >= visThr }
    val rSh = kpts[6].takeIf { it.vis >= visThr }

    val boxW = max(20f, x2 - x1)
    val shoulderDist = if (lSh != null && rSh != null) {
        hypot((lSh.x - rSh.x).toDouble(), (lSh.y - rSh.y).toDouble()).toFloat()
    } else null

    // Need at least one head keypoint OR both shoulders (back-of-head) to place a hat
    val headKpts = listOfNotNull(nose, lEye, rEye, lEar, rEar)
    if (headKpts.isEmpty() && shoulderDist == null) return null

    // 1. Head width (works front, profile, and back-of-head)
    val rawWidth = when {
        lEar != null && rEar != null ->
            hypot((lEar.x - rEar.x).toDouble(), (lEar.y - rEar.y).toDouble()).toFloat() * 1.18f
        lEye != null && rEye != null ->
            hypot((lEye.x - rEye.x).toDouble(), (lEye.y - rEye.y).toDouble()).toFloat() * 2.35f
        (lEar != null || rEar != null) && (nose != null || lEye != null || rEye != null) -> {
            val ear = lEar ?: rEar!!
            val face = lEye ?: rEye ?: nose!!
            val d = hypot((ear.x - face.x).toDouble(), (ear.y - face.y).toDouble()).toFloat() * 2.05f
            if (shoulderDist != null) max(d, shoulderDist * 0.42f) else d
        }
        shoulderDist != null -> shoulderDist * 0.46f
        else -> boxW * 0.40f
    }
    val headWidth = rawWidth.coerceIn(max(36f, boxW * 0.16f), boxW * 0.85f)
    val headHeight = headWidth * 1.18f

    // 2. Horizontal center of cranium
    val centerX = when {
        lEar != null && rEar != null -> (lEar.x + rEar.x) * 0.5f
        lEye != null && rEye != null -> (lEye.x + rEye.x) * 0.5f
        (lEar != null || rEar != null) && (nose != null || lEye != null || rEye != null) -> {
            val ear = lEar ?: rEar!!
            val face = lEye ?: rEye ?: nose!!
            // Side profile: cranium center is closer to the ear than to the nose tip
            ear.x * 0.62f + face.x * 0.38f
        }
        headKpts.isNotEmpty() -> headKpts.map { it.x }.average().toFloat()
        lSh != null && rSh != null -> (lSh.x + rSh.x) * 0.5f
        else -> (x1 + x2) * 0.5f
    }

    // 3. Top of forehead / hat brim anchor
    val upperHeadPts = listOfNotNull(lEye, rEye, lEar, rEar)
    val topY = when {
        upperHeadPts.isNotEmpty() -> {
            val eyeEarY = upperHeadPts.map { it.y }.average().toFloat()
            (eyeEarY - headWidth * 0.34f).coerceIn(y1 - headWidth * 0.08f, y1 + headWidth * 0.55f)
        }
        nose != null -> (nose.y - headWidth * 0.52f).coerceIn(y1 - headWidth * 0.08f, y1 + headWidth * 0.55f)
        else -> y1 + headWidth * 0.18f // Back of head: sit cleanly on top of the person's head bbox
    }

    // 4. Head roll tilt (consistent with ArChessOverlay's rotate(-rollDegrees))
    val tiltPair: Pair<PoseKeypoint, PoseKeypoint>? = when {
        lEye != null && rEye != null -> lEye to rEye
        lEar != null && rEar != null -> lEar to rEar
        else -> null
    }
    val rollDegrees = if (tiltPair != null) {
        val (a, b) = tiltPair
        val leftOnScreen = if (a.x <= b.x) a else b
        val rightOnScreen = if (a.x <= b.x) b else a
        val dx = rightOnScreen.x - leftOnScreen.x
        val dy = rightOnScreen.y - leftOnScreen.y
        if (dx > 6f) {
            val screenTilt = (atan2(dy.toDouble(), dx.toDouble()) * 180.0 / PI).toFloat()
            (-screenTilt).coerceIn(-45f, 45f)
        } else 0f
    } else 0f

    return DetectedHead(
        centerX = centerX,
        topY = topY,
        width = headWidth,
        height = headHeight,
        rollDegrees = rollDegrees
    )
}

private fun boxIoU(a: RawPersonPose, b: RawPersonPose): Float {
    val ix1 = max(a.x1, b.x1)
    val iy1 = max(a.y1, b.y1)
    val ix2 = min(a.x2, b.x2)
    val iy2 = min(a.y2, b.y2)
    val inter = max(0f, ix2 - ix1) * max(0f, iy2 - iy1)
    if (inter <= 0f) return 0f
    val areaA = max(0f, a.x2 - a.x1) * max(0f, a.y2 - a.y1)
    val areaB = max(0f, b.x2 - b.x1) * max(0f, b.y2 - b.y1)
    return inter / max(1e-6f, areaA + areaB - inter)
}
