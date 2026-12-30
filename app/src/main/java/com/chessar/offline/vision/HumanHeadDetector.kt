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
import java.util.concurrent.atomic.AtomicInteger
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

data class ScoredPersonHead(
    val score: Float,
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val head: DetectedHead
)

data class ScannedHeadRegion(
    val x0: Int,
    val y0: Int,
    val x1: Int,
    val y1: Int,
    val isFullFrame: Boolean
) {
    fun coversTrack(head: DetectedHead, frameW: Float): Boolean {
        if (isFullFrame) {
            // Unzoomed full-frame pass reliably covers near & mid-ground heads (>= 6.5% of frame width).
            // Small distant heads (< 6.5% of frame width) are only expected inside zoomed SAHI tiles!
            return head.width >= frameW * 0.065f
        }
        val padX = (x1 - x0) * 0.08f
        val padY = (y1 - y0) * 0.08f
        val inside = head.centerX in (x0 + padX)..(x1 - padX) &&
            head.topY in (y0 + padY)..(y1 - padY)
        val fitsInTile = head.width <= (x1 - x0) * 0.55f
        return inside && fitsInTile
    }
}

/**
 * Pure-Kotlin multi-human track state machine with:
 * - Post-inference completion timestamping (`doneMs`) so long inference latency NEVER pre-expires tracks.
 * - Region-aware missed-scan counting (`missedScans < 3`) so alternating full-frame / SAHI zoom tiles
 *   and brief 360°-turn motion blur never cause blinking or premature disappearance.
 */
class HumanHeadTrackManager(
    private val nearGraceMs: Long = 2800L,
    private val farGraceMs: Long = 4800L,
    private val minRemovalAgeMs: Long = 1100L,
    private val maxMissedScans: Int = 3
) {
    private class HeadTrack(
        val id: Int,
        var head: DetectedHead,
        var lastAiSeenMs: Long,
        var missedScans: Int = 0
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
            if (fromAi) {
                lastAiSeenMs = nowMs
                missedScans = 0
            }
            return smoothed
        }
    }

    private val activeTracks = mutableListOf<HeadTrack>()
    private var nextTrackId = 1

    fun currentHeads(): List<DetectedHead> = activeTracks.map { it.head }

    fun isEmpty(): Boolean = activeTracks.isEmpty()

    fun clear() {
        activeTracks.clear()
    }

    fun pruneExpired(nowMs: Long, frameW: Float, frameH: Float) {
        activeTracks.removeAll { tr ->
            val h = tr.head
            val offScreen = frameW > 16f && frameH > 16f && (
                h.centerX < -h.width * 0.65f ||
                    h.centerX > frameW + h.width * 0.65f ||
                    h.topY < -h.height * 1.1f ||
                    h.topY > frameH + h.height * 0.25f
                )
            val age = nowMs - tr.lastAiSeenMs
            val maxGrace = if (frameW > 16f && h.width < frameW * 0.065f) farGraceMs else nearGraceMs
            val missedOut = tr.missedScans >= maxMissedScans && age >= minRemovalAgeMs
            offScreen || missedOut || age > maxGrace
        }
    }

    fun applyOpticalFlowShifts(
        shifts: List<Pair<Float, Float>?>,
        nowMs: Long,
        frameW: Float,
        frameH: Float
    ): List<DetectedHead> {
        val timestampSec = nowMs / 1000.0
        for (i in activeTracks.indices) {
            val shift = shifts.getOrNull(i) ?: continue
            val cur = activeTracks[i].head
            val shifted = cur.copy(
                centerX = cur.centerX + shift.first,
                topY = cur.topY + shift.second
            )
            activeTracks[i].smoothUpdate(shifted, timestampSec, nowMs, fromAi = false)
        }
        pruneExpired(nowMs, frameW, frameH)
        return currentHeads()
    }

    fun reconcileDetections(
        detections: List<DetectedHead>,
        doneMs: Long,
        frameW: Float,
        frameH: Float,
        scannedRegions: List<ScannedHeadRegion>,
        exhaustive: Boolean
    ): List<DetectedHead> {
        val timestampSec = doneMs / 1000.0
        val unmatchedTracks = activeTracks.indices.toMutableSet()
        val unmatchedDets = detections.indices.toMutableSet()

        while (unmatchedTracks.isNotEmpty() && unmatchedDets.isNotEmpty()) {
            var bestTi = -1
            var bestDi = -1
            var bestDist = Float.MAX_VALUE

            for (ti in unmatchedTracks) {
                val tr = activeTracks[ti].head
                val maxGate = max(tr.width * 2.15f, 85f)
                for (di in unmatchedDets) {
                    val d = detections[di]
                    val sizeRatio = max(tr.width, d.width) / max(10f, min(tr.width, d.width))
                    if (sizeRatio > 2.8f) continue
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
            val mergedRoll = if (abs(det.rollDegrees) < 0.01f) track.head.rollDegrees * 0.85f else det.rollDegrees
            track.smoothUpdate(det.copy(rollDegrees = mergedRoll), timestampSec, doneMs, fromAi = true)
            unmatchedTracks.remove(bestTi)
            unmatchedDets.remove(bestDi)
        }

        // Increment missedScans ONLY on unmatched tracks that lay inside a region actually scanned on this pass
        for (ti in unmatchedTracks) {
            val tr = activeTracks[ti]
            if (exhaustive || scannedRegions.any { it.coversTrack(tr.head, frameW) }) {
                tr.missedScans++
            }
        }

        for (di in unmatchedDets) {
            val det = detections[di]
            val track = HeadTrack(nextTrackId++, det, doneMs, missedScans = 0)
            track.smoothUpdate(det, timestampSec, doneMs, fromAi = true)
            activeTracks.add(track)
        }

        pruneExpired(doneMs, frameW, frameH)

        if (exhaustive) {
            // For HD photo capture, return sharp detected positions + any active un-conflicting live tracks
            val photoHeads = ArrayList<DetectedHead>(detections.size + activeTracks.size)
            photoHeads.addAll(detections)
            for (tr in activeTracks) {
                val th = tr.head
                val covered = photoHeads.any { dh ->
                    val maxW = max(dh.width, th.width)
                    abs(dh.centerX - th.centerX) < maxW * 0.72f && abs(dh.topY - th.topY) < maxW * 0.95f
                }
                if (!covered) photoHeads.add(th)
            }
            return photoHeads
        }

        return currentHeads()
    }
}

/**
 * Multi-Scale 360-degree offline multi-human head tracker (AveChessAR v2.2.1):
 * - Alternates fast single-pass Full-Frame ticks and single-pass SAHI Zoom-Tile ticks in live AR
 *   (cutting per-tick CPU latency by 3x so tracks refresh rapidly with zero flicker).
 * - Forward-propagates async AI head detections from `keyframeGray` to the latest 60 FPS `prevGray`
 *   via Lucas-Kanade optical flow and stamps completion time `doneMs` AFTER inference finishes.
 * - Sweeps the full 2-stage SAHI tile pyramid synchronously on HD Photo Capture (`exhaustive = true`).
 */
class HumanHeadDetector(
    context: Context,
    private val ortEnv: OrtEnvironment
) : AutoCloseable {

    private val faceDetector: FaceDetector = FaceDetection.getClient(
        FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setMinFaceSize(0.03f)
            .enableTracking()
            .build()
    )

    private val poseSession: OrtSession?
    private val poseInputName: String?
    private val poseSessionLock = Any()
    private val liveTickCounter = AtomicInteger(0)
    private val zoomSectorCounter = AtomicInteger(0)
    @Volatile private var lastDistantClusterCenter: Pair<Float, Float>? = null

    private val tracksLock = Any()
    private val trackManager = HumanHeadTrackManager()
    private var prevGray: Mat? = null

    companion object {
        const val MODEL_ASSET = "models/human_pose.onnx"
        const val INPUT_SIZE = 480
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
     * Runs ML Kit Face Detection + YOLO11s-pose FP32, forward-warps detections from [keyframeGray] to the
     * latest 60 FPS camera frame, and updates persistent tracks using post-inference completion time.
     */
    fun detectAndUpdateTracks(
        frameBitmap: Bitmap,
        keyframeGray: Mat? = null,
        exhaustive: Boolean = false
    ): List<DetectedHead> {
        val mlKitHeads = detectWithMlKit(frameBitmap)
        val (poseHeads, scannedRegions) = detectWithMultiScalePoseOnnx(frameBitmap, exhaustive)

        // Fuse: ML Kit faces take priority for frontal precision; add non-overlapping YOLO pose heads
        val merged = ArrayList<DetectedHead>(mlKitHeads.size + poseHeads.size)
        merged.addAll(mlKitHeads)
        for (ph in poseHeads) {
            val overlapsMlKit = mlKitHeads.any { mh ->
                val dist = hypot((ph.centerX - mh.centerX).toDouble(), (ph.topY - mh.topY).toDouble()).toFloat()
                dist < max(mh.width, ph.width) * 0.78f
            }
            if (!overlapsMlKit) {
                merged.add(ph)
            }
        }

        val frameW = frameBitmap.width.toFloat()
        val frameH = frameBitmap.height.toFloat()
        val doneMs = System.currentTimeMillis()

        synchronized(tracksLock) {
            val latestGray = prevGray
            val alignedDetections = if (
                !exhaustive &&
                merged.isNotEmpty() &&
                keyframeGray != null &&
                latestGray != null &&
                keyframeGray.size() == latestGray.size()
            ) {
                warpHeadsBetweenFrames(merged, keyframeGray, latestGray)
            } else {
                merged
            }

            return trackManager.reconcileDetections(
                detections = alignedDetections,
                doneMs = doneMs,
                frameW = frameW,
                frameH = frameH,
                scannedRegions = scannedRegions,
                exhaustive = exhaustive
            )
        }
    }

    private fun detectWithMlKit(bitmap: Bitmap): List<DetectedHead> {
        return try {
            val image = InputImage.fromBitmap(bitmap, 0)
            val faces = Tasks.await(faceDetector.process(image), 250, TimeUnit.MILLISECONDS)
            faces.map { face ->
                val box = face.boundingBox
                DetectedHead(
                    centerX = box.exactCenterX(),
                    topY = box.top.toFloat(),
                    width = box.width().toFloat().coerceAtLeast(16f),
                    height = box.height().toFloat().coerceAtLeast(18f),
                    rollDegrees = face.headEulerAngleZ
                )
            }
        } catch (_: Exception) {
            emptyList()
        }
    }

    private fun detectWithMultiScalePoseOnnx(
        bitmap: Bitmap,
        exhaustive: Boolean
    ): Pair<List<DetectedHead>, List<ScannedHeadRegion>> {
        val sess = poseSession ?: return emptyList<DetectedHead>() to emptyList()
        val inName = poseInputName ?: return emptyList<DetectedHead>() to emptyList()
        val iw = bitmap.width
        val ih = bitmap.height
        if (iw < 32 || ih < 32) return emptyList<DetectedHead>() to emptyList()

        return try {
            val allCandidates = ArrayList<ScoredPersonHead>(24)
            val scanned = ArrayList<ScannedHeadRegion>(6)

            val yTop = (ih * 0.16f).roundToInt().coerceIn(0, ih - 16)
            val yBot = (ih * 0.60f).roundToInt().coerceIn(yTop + 16, ih)
            val horizonTiles = arrayOf(
                intArrayOf(0, yTop, (iw * 0.44f).roundToInt().coerceIn(16, iw), yBot),
                intArrayOf((iw * 0.28f).roundToInt().coerceIn(0, iw - 16), yTop, (iw * 0.72f).roundToInt().coerceIn(16, iw), yBot),
                intArrayOf((iw * 0.56f).roundToInt().coerceIn(0, iw - 16), yTop, iw, yBot)
            )

            if (exhaustive) {
                // HD Photo Capture: Exhaustive 2-stage SAHI sweep (Full + 3 Horizon Tiles + up to 2 Fine Cluster Tiles)
                allCandidates.addAll(runSinglePoseTile(sess, inName, bitmap, 0, 0, iw, ih, isFullFrame = true))
                scanned.add(ScannedHeadRegion(0, 0, iw, ih, isFullFrame = true))

                for (t in horizonTiles) {
                    if (t[2] - t[0] >= 32 && t[3] - t[1] >= 32) {
                        allCandidates.addAll(runSinglePoseTile(sess, inName, bitmap, t[0], t[1], t[2], t[3], isFullFrame = false))
                        scanned.add(ScannedHeadRegion(t[0], t[1], t[2], t[3], isFullFrame = false))
                    }
                }

                val clusterCenters = ArrayList<Pair<Float, Float>>(2)
                for (cand in allCandidates.sortedByDescending { it.score }) {
                    if ((cand.x2 - cand.x1) < iw * 0.12f) {
                        val cx = (cand.x1 + cand.x2) * 0.5f
                        val cy = (cand.y1 + cand.y2) * 0.5f
                        if (clusterCenters.all { (px, py) -> abs(cx - px) > iw * 0.16f || abs(cy - py) > ih * 0.16f }) {
                            clusterCenters.add(cx to cy)
                            if (clusterCenters.size >= 2) break
                        }
                    }
                }
                val zw = (iw * 0.24f).roundToInt().coerceAtLeast(64)
                val zh = (ih * 0.24f).roundToInt().coerceAtLeast(64)
                if (zw < iw && zh < ih) {
                    for ((cx, cy) in clusterCenters) {
                        val x0 = (cx - zw * 0.45f).roundToInt().coerceIn(0, iw - zw)
                        val y0 = (cy - zh * 0.48f).roundToInt().coerceIn(0, ih - zh)
                        allCandidates.addAll(runSinglePoseTile(sess, inName, bitmap, x0, y0, x0 + zw, y0 + zh, isFullFrame = false))
                        scanned.add(ScannedHeadRegion(x0, y0, x0 + zw, y0 + zh, isFullFrame = false))
                    }
                }
            } else {
                // Live 60 FPS AR: Run ONLY ONE fast ONNX pass per tick!
                // Even ticks (0, 2, 4...) -> Full-Frame pass (keeps foreground/midground locked at ~4-6 Hz)
                // Odd ticks  (1, 3, 5...) -> 1 Rotating SAHI Zoom Tile (discovers & refreshes distant crowd heads)
                val tick = liveTickCounter.getAndIncrement() and 0x7FFFFFFF
                if (tick % 2 == 0) {
                    val dets = runSinglePoseTile(sess, inName, bitmap, 0, 0, iw, ih, isFullFrame = true)
                    allCandidates.addAll(dets)
                    scanned.add(ScannedHeadRegion(0, 0, iw, ih, isFullFrame = true))
                    val small = dets.firstOrNull { (it.x2 - it.x1) < iw * 0.12f }
                    if (small != null) {
                        lastDistantClusterCenter = ((small.x1 + small.x2) * 0.5f) to ((small.y1 + small.y2) * 0.5f)
                    }
                } else {
                    val cluster = lastDistantClusterCenter
                    val totalSlots = if (cluster != null) horizonTiles.size + 1 else horizonTiles.size
                    val slot = (zoomSectorCounter.getAndIncrement() and 0x7FFFFFFF) % totalSlots
                    val rect = if (slot < horizonTiles.size) {
                        horizonTiles[slot]
                    } else {
                        val (cx, cy) = cluster!!
                        val zw = (iw * 0.24f).roundToInt().coerceIn(64, iw)
                        val zh = (ih * 0.24f).roundToInt().coerceIn(64, ih)
                        val x0 = (cx - zw * 0.45f).roundToInt().coerceIn(0, (iw - zw).coerceAtLeast(0))
                        val y0 = (cy - zh * 0.48f).roundToInt().coerceIn(0, (ih - zh).coerceAtLeast(0))
                        intArrayOf(x0, y0, (x0 + zw).coerceAtMost(iw), (y0 + zh).coerceAtMost(ih))
                    }
                    if (rect[2] - rect[0] >= 32 && rect[3] - rect[1] >= 32) {
                        val dets = runSinglePoseTile(sess, inName, bitmap, rect[0], rect[1], rect[2], rect[3], isFullFrame = false)
                        allCandidates.addAll(dets)
                        scanned.add(ScannedHeadRegion(rect[0], rect[1], rect[2], rect[3], isFullFrame = false))
                        val small = dets.firstOrNull { (it.x2 - it.x1) < iw * 0.12f }
                        if (small != null) {
                            lastDistantClusterCenter = ((small.x1 + small.x2) * 0.5f) to ((small.y1 + small.y2) * 0.5f)
                        }
                    }
                }
            }

            deduplicateMultiScalePersonHeads(allCandidates) to scanned
        } catch (_: Exception) {
            emptyList<DetectedHead>() to emptyList()
        }
    }

    private fun runSinglePoseTile(
        sess: OrtSession,
        inName: String,
        bitmap: Bitmap,
        x0: Int,
        y0: Int,
        x1: Int,
        y1: Int,
        isFullFrame: Boolean
    ): List<ScoredPersonHead> {
        val tileW = x1 - x0
        val tileH = y1 - y0
        if (tileW < 24 || tileH < 24) return emptyList()

        val (tensor, scale, padX, padY) = preprocessTileLetterbox(bitmap, x0, y0, x1, y1)
        val output = tensor.use { inputTensor ->
            synchronized(poseSessionLock) {
                sess.run(mapOf(inName to inputTensor)).use { results ->
                    @Suppress("UNCHECKED_CAST")
                    (results[0].value as Array<Array<FloatArray>>)[0] // [56, 4725]
                }
            }
        }
        return decodePoseTileCandidates(
            output = output,
            scale = scale,
            padX = padX,
            padY = padY,
            tileX0 = x0,
            tileY0 = y0,
            tileW = tileW,
            tileH = tileH,
            imgW = bitmap.width,
            imgH = bitmap.height,
            isFullFrame = isFullFrame
        )
    }

    /**
     * Ultra-fast (~2-3 ms) per-frame Lucas-Kanade optical flow update for all active heads.
     */
    fun trackHeadsWithOpticalFlow(currentGray: Mat, nowMs: Long): List<DetectedHead> {
        synchronized(tracksLock) {
            val imgW = currentGray.cols().toFloat()
            val imgH = currentGray.rows().toFloat()
            trackManager.pruneExpired(nowMs, imgW, imgH)
            val pGray = prevGray
            val currentTracks = trackManager.currentHeads()
            if (pGray == null || pGray.size() != currentGray.size() || currentTracks.isEmpty()) {
                updatePrevGrayLocked(currentGray)
                return currentTracks
            }

            val shifts = computeOpticalFlowHeadShifts(currentTracks, pGray, currentGray, maxDispFraction = 0.14f)
            updatePrevGrayLocked(currentGray)
            return trackManager.applyOpticalFlowShifts(shifts, nowMs, imgW, imgH)
        }
    }

    /**
     * Forward-warps detections from an async AI keyframe (`fromGray`) onto the latest 60 FPS frame (`toGray`)
     * so newly finished AI detections align with the person's current head position with zero backward jump.
     */
    private fun warpHeadsBetweenFrames(
        heads: List<DetectedHead>,
        fromGray: Mat,
        toGray: Mat
    ): List<DetectedHead> {
        val imgW = toGray.cols().toFloat()
        val imgH = toGray.rows().toFloat()
        val shifts = computeOpticalFlowHeadShifts(heads, fromGray, toGray, maxDispFraction = 0.30f)
        return heads.mapIndexed { idx, h ->
            val sh = shifts.getOrNull(idx) ?: return@mapIndexed h
            h.copy(
                centerX = (h.centerX + sh.first).coerceIn(0f, imgW),
                topY = (h.topY + sh.second).coerceIn(-h.height * 0.5f, imgH)
            )
        }
    }

    private fun computeOpticalFlowHeadShifts(
        heads: List<DetectedHead>,
        fromGray: Mat,
        toGray: Mat,
        maxDispFraction: Float
    ): List<Pair<Float, Float>?> {
        if (heads.isEmpty()) return emptyList()
        val imgW = toGray.cols().toFloat()
        val imgH = toGray.rows().toFloat()
        val allPts = ArrayList<Point>(heads.size * 9)
        val ranges = ArrayList<IntRange>(heads.size)

        for (h in heads) {
            val startIdx = allPts.size
            for (gy in 0..2) {
                for (gx in -1..1) {
                    val px = (h.centerX + gx * h.width * 0.28f).coerceIn(4f, (imgW - 5f).coerceAtLeast(4f))
                    val py = (h.topY + h.height * (0.18f + gy * 0.26f)).coerceIn(4f, (imgH - 5f).coerceAtLeast(4f))
                    allPts.add(Point(px.toDouble(), py.toDouble()))
                }
            }
            ranges.add(startIdx until allPts.size)
        }

        val prevPts = MatOfPoint2f(*allPts.toTypedArray())
        val nextPts = MatOfPoint2f()
        val status = MatOfByte()
        val err = MatOfFloat()

        return try {
            Video.calcOpticalFlowPyrLK(
                fromGray,
                toGray,
                prevPts,
                nextPts,
                status,
                err,
                Size(21.0, 21.0),
                3,
                TermCriteria(TermCriteria.COUNT + TermCriteria.EPS, 18, 0.04)
            )

            val st = status.toArray()
            val pArr = prevPts.toArray()
            val nArr = nextPts.toArray()

            ranges.map { range ->
                val dxs = ArrayList<Float>(9)
                val dys = ArrayList<Float>(9)
                for (i in range) {
                    if (i < st.size && st[i].toInt() == 1) {
                        val dx = (nArr[i].x - pArr[i].x).toFloat()
                        val dy = (nArr[i].y - pArr[i].y).toFloat()
                        if (abs(dx) < imgW * maxDispFraction && abs(dy) < imgH * maxDispFraction) {
                            dxs.add(dx)
                            dys.add(dy)
                        }
                    }
                }
                if (dxs.size >= 3) {
                    dxs.sort(); dys.sort()
                    dxs[dxs.size / 2] to dys[dys.size / 2]
                } else {
                    null
                }
            }
        } catch (_: Exception) {
            List(heads.size) { null }
        } finally {
            prevPts.release(); nextPts.release(); status.release(); err.release()
        }
    }

    fun resetTracks() = synchronized(tracksLock) {
        trackManager.clear()
        lastDistantClusterCenter = null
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

    private fun preprocessTileLetterbox(
        bitmap: Bitmap,
        x0: Int,
        y0: Int,
        x1: Int,
        y1: Int
    ): LetterboxInput {
        val cw = (x1 - x0).coerceAtLeast(1)
        val ch = (y1 - y0).coerceAtLeast(1)
        val scale = min(INPUT_SIZE.toFloat() / cw, INPUT_SIZE.toFloat() / ch)
        val nw = (cw * scale).roundToInt().coerceIn(1, INPUT_SIZE)
        val nh = (ch * scale).roundToInt().coerceIn(1, INPUT_SIZE)
        val padX = (INPUT_SIZE - nw) / 2
        val padY = (INPUT_SIZE - nh) / 2

        val canvasBitmap = Bitmap.createBitmap(INPUT_SIZE, INPUT_SIZE, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(canvasBitmap)
        canvas.drawColor(Color.rgb(114, 114, 114))
        val paint = Paint(Paint.FILTER_BITMAP_FLAG)
        canvas.drawBitmap(
            bitmap,
            Rect(x0, y0, x1, y1),
            Rect(padX, padY, padX + nw, padY + nh),
            paint
        )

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
            trackManager.clear()
        }
        runCatching { faceDetector.close() }
        synchronized(poseSessionLock) {
            runCatching { poseSession?.close() }
        }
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
    confThreshold: Float = 0.28f,
    iouThreshold: Float = 0.48f
): List<DetectedHead> {
    return decodePoseTileCandidates(
        output = output,
        scale = scale,
        padX = padX,
        padY = padY,
        tileX0 = 0,
        tileY0 = 0,
        tileW = imgW,
        tileH = imgH,
        imgW = imgW,
        imgH = imgH,
        isFullFrame = true,
        confThreshold = confThreshold,
        iouThreshold = iouThreshold
    ).map { it.head }
}

/**
 * Decodes a single full-frame or SAHI zoom-tile YOLO11s-pose output tensor into scored person+head candidates.
 * Recovers lower-body-occluded people (behind pillars, tables, or children) when upper-body & facial keypoints
 * are strongly visible, while rejecting blurry glass reflections and truncated leg slices.
 */
fun decodePoseTileCandidates(
    output: Array<FloatArray>,
    scale: Float,
    padX: Int,
    padY: Int,
    tileX0: Int,
    tileY0: Int,
    tileW: Int,
    tileH: Int,
    imgW: Int,
    imgH: Int,
    isFullFrame: Boolean,
    confThreshold: Float = 0.28f,
    iouThreshold: Float = 0.48f
): List<ScoredPersonHead> {
    if (output.size < 26) return emptyList()
    val numAnchors = output[0].size
    val persons = ArrayList<RawPersonPose>(24)
    val minRawScore = min(0.16f, confThreshold)

    for (i in 0 until numAnchors) {
        val rawScore = output[4][i]
        if (rawScore < minRawScore) continue

        val kpts = Array(7) { k ->
            PoseKeypoint(
                x = (output[5 + 3 * k][i] - padX) / scale + tileX0,
                y = (output[5 + 3 * k + 1][i] - padY) / scale + tileY0,
                vis = output[5 + 3 * k + 2][i]
            )
        }

        val faceVis = max(kpts[0].vis, max(kpts[1].vis, kpts[2].vis))
        val maxHeadVis = max(faceVis, max(kpts[3].vis, kpts[4].vis))
        val upperSorted = FloatArray(7) { k -> kpts[k].vis }.apply { sortDescending() }

        val effectiveScore = if (rawScore >= confThreshold) {
            rawScore
        } else {
            if (faceVis < 0.48f || upperSorted[2] < 0.60f) continue
            val top3Mean = (upperSorted[0] + upperSorted[1] + upperSorted[2]) / 3f
            max(rawScore, 0.40f * rawScore + 0.60f * top3Mean)
        }

        val cx = (output[0][i] - padX) / scale + tileX0
        val cy = (output[1][i] - padY) / scale + tileY0
        val bw = output[2][i] / scale
        val bh = output[3][i] / scale

        val bx1 = (cx - bw * 0.5f).coerceIn(0f, imgW.toFloat())
        val by1 = (cy - bh * 0.5f).coerceIn(0f, imgH.toFloat())
        val bx2 = (cx + bw * 0.5f).coerceIn(0f, imgW.toFloat())
        val by2 = (cy + bh * 0.5f).coerceIn(0f, imgH.toFloat())

        if (!isFullFrame) {
            if (tileY0 > 4 && by1 <= tileY0 + 4f && maxHeadVis < 0.60f) continue
            if ((bx2 - bx1) > tileW * 0.82f && (by2 - by1) > tileH * 0.82f) continue
        }

        persons.add(
            RawPersonPose(
                score = effectiveScore,
                x1 = bx1,
                y1 = by1,
                x2 = bx2,
                y2 = by2,
                kpts = kpts
            )
        )
    }

    persons.sortByDescending { it.score }
    val kept = ArrayList<ScoredPersonHead>(persons.size)
    for (p in persons) {
        if (kept.any { rectIoU(p.x1, p.y1, p.x2, p.y2, it.x1, it.y1, it.x2, it.y2) > iouThreshold }) {
            continue
        }
        val head = extractHeadFromPose(p.x1, p.y1, p.x2, p.y2, p.kpts) ?: continue
        kept.add(ScoredPersonHead(p.score, p.x1, p.y1, p.x2, p.y2, head))
    }
    return kept
}

fun deduplicateMultiScalePersonHeads(candidates: List<ScoredPersonHead>): List<DetectedHead> {
    if (candidates.isEmpty()) return emptyList()
    val sorted = candidates.sortedByDescending { it.score }
    val kept = ArrayList<ScoredPersonHead>(sorted.size)

    for (c in sorted) {
        val cx = c.head.centerX
        val cy = c.head.topY + c.head.height * 0.35f
        val duplicate = kept.any { k ->
            if (rectIoU(c.x1, c.y1, c.x2, c.y2, k.x1, k.y1, k.x2, k.y2) > 0.46f) {
                true
            } else {
                val kcx = k.head.centerX
                val kcy = k.head.topY + k.head.height * 0.35f
                val maxW = max(c.head.width, k.head.width)
                abs(cx - kcx) < maxW * 0.65f && abs(cy - kcy) < maxW * 0.95f
            }
        }
        if (!duplicate) {
            kept.add(c)
        }
    }
    return kept.map { it.head }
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

    val boxW = max(12f, x2 - x1)
    val boxH = max(16f, y2 - y1)
    val shoulderDist = if (lSh != null && rSh != null) {
        hypot((lSh.x - rSh.x).toDouble(), (lSh.y - rSh.y).toDouble()).toFloat()
    } else null

    val headKpts = listOfNotNull(nose, lEye, rEye, lEar, rEar)
    if (headKpts.isEmpty() && shoulderDist == null) return null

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

    val isSideProfile = singleEar != null && frontFacePt != null &&
        (lEar == null || rEar == null) &&
        (lEye == null || rEye == null || eyeSpan < earToFaceDist * 0.95f)

    val anatomicalFloor = min(boxW * 0.52f, max(boxW * 0.32f, boxH * 0.132f))

    val rawWidth = when {
        lEar != null && rEar != null ->
            max(anatomicalFloor * 0.85f, hypot((lEar.x - rEar.x).toDouble(), (lEar.y - rEar.y).toDouble()).toFloat() * 1.16f)
        isSideProfile -> {
            val profileDepth = earToFaceDist * 2.08f
            val shRef = if (shoulderDist != null) shoulderDist * 0.41f else 0f
            max(max(profileDepth, shRef), anatomicalFloor)
        }
        lEye != null && rEye != null ->
            max(anatomicalFloor * 0.85f, eyeSpan * 2.32f)
        shoulderDist != null -> max(shoulderDist * 0.42f, anatomicalFloor)
        else -> max(boxW * 0.38f, anatomicalFloor)
    }
    val minHeadW = max(16f, boxW * 0.24f)
    val maxHeadW = max(minHeadW, boxW * 0.82f)
    val headWidth = rawWidth.coerceIn(minHeadW, maxHeadW)
    val headHeight = headWidth * 1.15f

    val centerX = when {
        lEar != null && rEar != null -> (lEar.x + rEar.x) * 0.5f
        isSideProfile -> {
            val boxMidX = (x1 + x2) * 0.5f
            val lo = min(x1 + headWidth * 0.18f, boxMidX)
            val hi = max(x2 - headWidth * 0.18f, boxMidX)
            (frontFacePt.x + (singleEar.x - frontFacePt.x) * 0.90f).coerceIn(lo, hi)
        }
        lEye != null && rEye != null -> (lEye.x + rEye.x) * 0.5f
        headKpts.isNotEmpty() -> headKpts.map { it.x }.average().toFloat()
        lSh != null && rSh != null -> (lSh.x + rSh.x) * 0.5f
        else -> (x1 + x2) * 0.5f
    }

    val isBackOfHead = nose == null && lEye == null && rEye == null
    val eyePts = listOfNotNull(lEye, rEye)
    val earPts = listOfNotNull(lEar, rEar)
    val desiredBrimY = when {
        eyePts.isNotEmpty() -> {
            val eyeY = eyePts.map { it.y }.average().toFloat()
            val fromSkullTop = y1 + (eyeY - y1).coerceAtLeast(headWidth * 0.35f) * 0.50f
            val fromEyes = eyeY - headWidth * 0.34f
            (fromSkullTop * 0.55f + fromEyes * 0.45f).coerceAtMost(eyeY - headWidth * 0.20f)
        }
        isBackOfHead && earPts.isNotEmpty() -> {
            val earY = earPts.map { it.y }.average().toFloat()
            y1 + (earY - y1).coerceAtLeast(headWidth * 0.45f) * 0.46f
        }
        nose != null -> {
            nose.y - headWidth * 0.46f
        }
        else -> y1 + headWidth * 0.36f
    }
    val minTopY = min(y1 - headWidth * 0.20f, y2)
    val maxTopY = max(minTopY, y2)
    val topY = (desiredBrimY - headHeight * 0.11f).coerceIn(minTopY, maxTopY)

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

private fun FloatArray.sortDescending() {
    sort()
    var l = 0
    var r = size - 1
    while (l < r) {
        val tmp = this[l]
        this[l] = this[r]
        this[r] = tmp
        l++
        r--
    }
}

private fun rectIoU(
    ax1: Float, ay1: Float, ax2: Float, ay2: Float,
    bx1: Float, by1: Float, bx2: Float, by2: Float
): Float {
    val ix1 = max(ax1, bx1)
    val iy1 = max(ay1, by1)
    val ix2 = min(ax2, bx2)
    val iy2 = min(ay2, by2)
    val inter = max(0f, ix2 - ix1) * max(0f, iy2 - iy1)
    if (inter <= 0f) return 0f
    val areaA = max(0f, ax2 - ax1) * max(0f, ay2 - ay1)
    val areaB = max(0f, bx2 - bx1) * max(0f, by2 - by1)
    return inter / max(1e-6f, areaA + areaB - inter)
}
