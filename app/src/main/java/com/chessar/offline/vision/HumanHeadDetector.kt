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
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfFloat
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Size
import org.opencv.core.TermCriteria
import org.opencv.video.Video
import java.nio.FloatBuffer
import java.util.concurrent.TimeUnit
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
 * Hybrid 360-degree offline multi-human head tracker combining:
 * 1. Bundled offline ML Kit Face Detection: ultra-reliable frontal & 3/4 face boxes + exact roll angle.
 * 2. Universal FP32 YOLO11n-pose ONNX (human_pose.onnx, 384x384): keeps tracking when the person turns
 *    into a side profile, looks down at the board, or turns completely around (back of head).
 * 3. 60 FPS OpenCV Lucas-Kanade optical flow per tracked head between AI keyframes + 1-Euro smoothing
 *    + 650 ms persistence grace period so hats stay glued smoothly with zero flicker.
 */
class HumanHeadDetector(
    context: Context,
    private val ortEnv: OrtEnvironment
) : AutoCloseable {

    private val faceDetector: FaceDetector = FaceDetection.getClient(
        FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setMinFaceSize(0.06f)
            .enableTracking()
            .build()
    )

    private val poseSession: OrtSession?
    private val poseInputName: String?

    private val tracksLock = Any()
    private val activeTracks = mutableListOf<HeadTrack>()
    private var nextTrackId = 1
    private var prevGray: Mat? = null

    companion object {
        const val MODEL_ASSET = "models/human_pose.onnx"
        const val INPUT_SIZE = 384
        private const val TRACK_GRACE_MS = 650L
    }

    private class HeadTrack(
        val id: Int,
        var head: DetectedHead,
        var lastAiSeenMs: Long
    ) {
        val fx = OneEuroFilter(minCutoff = 2.4f, beta = 0.045f)
        val fy = OneEuroFilter(minCutoff = 2.4f, beta = 0.045f)
        val fw = OneEuroFilter(minCutoff = 1.5f, beta = 0.02f)
        val fh = OneEuroFilter(minCutoff = 1.5f, beta = 0.02f)
        val fr = OneEuroFilter(minCutoff = 1.8f, beta = 0.02f)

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
        var sess: OrtSession? = null
        var inName: String? = null
        try {
            val modelBytes = context.assets.open(MODEL_ASSET).use { it.readBytes() }
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(2, 4))
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            sess = ortEnv.createSession(modelBytes, opts)
            inName = sess.inputNames.first()
        } catch (_: Exception) {
            // ML Kit Face Detection remains active even if pose session fails to initialize
        }
        poseSession = sess
        poseInputName = inName
    }

    /**
     * Runs BOTH ML Kit Face Detection AND YOLO11n-pose FP32, merges frontal + turned/profile/back heads,
     * and reconciles them with persistent smoothed tracks.
     */
    fun detectAndUpdateTracks(frameBitmap: Bitmap, nowMs: Long): List<DetectedHead> {
        val mlKitHeads = detectWithMlKit(frameBitmap)
        val poseHeads = detectWithPoseOnnx(frameBitmap)

        // Fuse: ML Kit faces take priority for frontal precision; add non-overlapping YOLO pose heads
        // for side profiles, looking down, and back-of-head!
        val merged = ArrayList<DetectedHead>(mlKitHeads.size + poseHeads.size)
        merged.addAll(mlKitHeads)
        for (ph in poseHeads) {
            val overlapsMlKit = mlKitHeads.any { mh ->
                val dist = hypot((ph.centerX - mh.centerX).toDouble(), (ph.topY - mh.topY).toDouble()).toFloat()
                dist < max(mh.width, ph.width) * 0.85f
            }
            if (!overlapsMlKit) {
                merged.add(ph)
            }
        }

        val timestampSec = nowMs / 1000.0
        synchronized(tracksLock) {
            val unmatchedTracks = activeTracks.indices.toMutableSet()
            val unmatchedDets = merged.indices.toMutableSet()

            while (unmatchedTracks.isNotEmpty() && unmatchedDets.isNotEmpty()) {
                var bestTi = -1
                var bestDi = -1
                var bestDist = Float.MAX_VALUE

                for (ti in unmatchedTracks) {
                    val tr = activeTracks[ti].head
                    val maxGate = max(tr.width * 1.7f, 120f)
                    for (di in unmatchedDets) {
                        val d = merged[di]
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
                val det = merged[bestDi]
                val mergedRoll = if (abs(det.rollDegrees) < 0.01f) track.head.rollDegrees * 0.85f else det.rollDegrees
                track.smoothUpdate(det.copy(rollDegrees = mergedRoll), timestampSec, nowMs, fromAi = true)
                unmatchedTracks.remove(bestTi)
                unmatchedDets.remove(bestDi)
            }

            for (di in unmatchedDets) {
                val det = merged[di]
                val track = HeadTrack(nextTrackId++, det, nowMs)
                track.smoothUpdate(det, timestampSec, nowMs, fromAi = true)
                activeTracks.add(track)
            }

            activeTracks.removeAll { nowMs - it.lastAiSeenMs > TRACK_GRACE_MS }
            return activeTracks.map { it.head }
        }
    }

    private fun detectWithMlKit(bitmap: Bitmap): List<DetectedHead> {
        return try {
            val image = InputImage.fromBitmap(bitmap, 0)
            val faces = Tasks.await(faceDetector.process(image), 120, TimeUnit.MILLISECONDS)
            faces.map { face ->
                val box = face.boundingBox
                DetectedHead(
                    centerX = box.exactCenterX(),
                    topY = box.top.toFloat(),
                    width = box.width().toFloat(),
                    height = box.height().toFloat(),
                    rollDegrees = face.headEulerAngleZ
                )
            }
        } catch (_: Exception) {
            emptyList()
        }
    }

    private fun detectWithPoseOnnx(bitmap: Bitmap): List<DetectedHead> {
        val sess = poseSession ?: return emptyList()
        val inName = poseInputName ?: return emptyList()
        return try {
            val (tensor, scale, padX, padY) = preprocessLetterbox(bitmap)
            val output = tensor.use { inputTensor ->
                sess.run(mapOf(inName to inputTensor)).use { results ->
                    @Suppress("UNCHECKED_CAST")
                    (results[0].value as Array<Array<FloatArray>>)[0] // [56, 3024]
                }
            }
            decodeHumanHeadsFromPoseOutput(
                output = output,
                scale = scale,
                padX = padX,
                padY = padY,
                imgW = bitmap.width,
                imgH = bitmap.height
            )
        } catch (_: Exception) {
            emptyList()
        }
    }

    /**
     * Ultra-fast (~3 ms) per-frame Lucas-Kanade optical flow update for all active heads.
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

    fun resetTracks() = synchronized(tracksLock) {
        activeTracks.clear()
        prevGray?.release()
        prevGray = null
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
        runCatching { faceDetector.close() }
        runCatching { poseSession?.close() }
    }
}

private data class RawPersonPose(
    val score: Float,
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val kpts: Array<PoseKeypoint>
)

fun decodeHumanHeadsFromPoseOutput(
    output: Array<FloatArray>,
    scale: Float,
    padX: Int,
    padY: Int,
    imgW: Int,
    imgH: Int,
    confThreshold: Float = 0.30f,
    iouThreshold: Float = 0.45f
): List<DetectedHead> {
    if (output.size < 26) return emptyList()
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

    val headKpts = listOfNotNull(nose, lEye, rEye, lEar, rEar)
    if (headKpts.isEmpty() && shoulderDist == null) return null

    // Reject neck-cropped torsos where no head keypoints exist and bbox top is right at shoulder level
    if (headKpts.isEmpty() && lSh != null && rSh != null && shoulderDist != null) {
        val shY = min(lSh.y, rSh.y)
        if (shY - y1 < shoulderDist * 0.22f) return null
    }

    val singleEar = if ((lEar != null) xor (rEar != null)) (lEar ?: rEar) else null
    val frontFacePt = nose ?: lEye ?: rEye
    val eyeSpan = if (lEye != null && rEye != null) {
        hypot((lEye.x - rEye.x).toDouble(), (lEye.y - rEye.y).toDouble()).toFloat()
    } else 0f
    val earToFaceDist = if (singleEar != null && frontFacePt != null) {
        hypot((singleEar.x - frontFacePt.x).toDouble(), (singleEar.y - frontFacePt.y).toDouble()).toFloat()
    } else 0f

    // Detect 3/4 or side-profile pose where eyes are foreshortened and only one ear is visible
    val isSideProfile = singleEar != null && frontFacePt != null &&
        (lEar == null || rEar == null) &&
        (lEye == null || rEye == null || eyeSpan < earToFaceDist * 0.95f)

    // 1. Cranium width (immune to foreshortened profile eye-pairs)
    val rawWidth = when {
        lEar != null && rEar != null ->
            hypot((lEar.x - rEar.x).toDouble(), (lEar.y - rEar.y).toDouble()).toFloat() * 1.16f
        isSideProfile -> {
            val profileDepth = earToFaceDist * 2.08f
            if (shoulderDist != null) max(profileDepth, shoulderDist * 0.41f) else profileDepth
        }
        lEye != null && rEye != null ->
            eyeSpan * 2.32f
        shoulderDist != null -> shoulderDist * 0.42f
        else -> boxW * 0.38f
    }
    val headWidth = rawWidth.coerceIn(max(36f, boxW * 0.16f), boxW * 0.80f)
    val headHeight = headWidth * 1.15f

    // 2. True 3D cranium horizontal center (shifts from nose tip toward ear/occiput in side profile!)
    val centerX = when {
        lEar != null && rEar != null -> (lEar.x + rEar.x) * 0.5f
        isSideProfile -> {
            (frontFacePt.x + (singleEar.x - frontFacePt.x) * 0.90f)
                .coerceIn(x1 + headWidth * 0.25f, x2 - headWidth * 0.25f)
        }
        lEye != null && rEye != null -> (lEye.x + rEye.x) * 0.5f
        headKpts.isNotEmpty() -> headKpts.map { it.x }.average().toFloat()
        lSh != null && rSh != null -> (lSh.x + rSh.x) * 0.5f
        else -> (x1 + x2) * 0.5f
    }

    // 3. Vertical crown/brim placement fusing person bbox top (y1 = hair crown) with eye/ear height
    val isBackOfHead = nose == null && lEye == null && rEye == null
    val eyePts = listOfNotNull(lEye, rEye)
    val earPts = listOfNotNull(lEar, rEar)
    val desiredBrimY = when {
        eyePts.isNotEmpty() -> {
            val eyeY = eyePts.map { it.y }.average().toFloat()
            // Blend skull-top-to-eyes ratio (48%) with anatomical offset above eyes
            val fromSkullTop = y1 + (eyeY - y1).coerceAtLeast(headWidth * 0.35f) * 0.50f
            val fromEyes = eyeY - headWidth * 0.34f
            (fromSkullTop * 0.55f + fromEyes * 0.45f).coerceAtMost(eyeY - headWidth * 0.20f)
        }
        isBackOfHead && earPts.isNotEmpty() -> {
            val earY = earPts.map { it.y }.average().toFloat()
            // Back of head: sit on upper cranium (~46% down from hair top to ears), well above ears!
            y1 + (earY - y1).coerceAtLeast(headWidth * 0.45f) * 0.46f
        }
        nose != null -> {
            nose.y - headWidth * 0.46f
        }
        else -> y1 + headWidth * 0.36f
    }
    // ArChessOverlay & ArPhotoCompositor place brim pivot at topY + headHeight * 0.11f
    val topY = (desiredBrimY - headHeight * 0.11f).coerceIn(y1 - headWidth * 0.10f, y2)

    // 4. Head roll angle (guarded by minimum frontal baseline so foreshortened profile eyes never twist the hat!)
    val rollDegrees = when {
        !isSideProfile && lEye != null && rEye != null -> {
            val leftOnScreen = if (lEye.x <= rEye.x) lEye else rEye
            val rightOnScreen = if (lEye.x <= rEye.x) rEye else lEye
            val dx = rightOnScreen.x - leftOnScreen.x
            val dy = rightOnScreen.y - leftOnScreen.y
            if (dx >= headWidth * 0.26f) {
                (-(atan2(dy.toDouble(), dx.toDouble()) * 180.0 / PI).toFloat()).coerceIn(-42f, 42f)
            } else 0f
        }
        lEar != null && rEar != null -> {
            val leftOnScreen = if (lEar.x <= rEar.x) lEar else rEar
            val rightOnScreen = if (lEar.x <= rEar.x) rEar else lEar
            val dx = rightOnScreen.x - leftOnScreen.x
            val dy = rightOnScreen.y - leftOnScreen.y
            if (dx >= headWidth * 0.35f) {
                (-(atan2(dy.toDouble(), dx.toDouble()) * 180.0 / PI).toFloat()).coerceIn(-42f, 42f)
            } else 0f
        }
        else -> 0f
    }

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
