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
import org.opencv.calib3d.Calib3d
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfFloat
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Size
import org.opencv.core.TermCriteria
import org.opencv.imgproc.Imgproc
import org.opencv.video.Video
import java.nio.FloatBuffer
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.roundToInt

data class PoseDetectionResult(
    val corners: BoardCorners,
    val confidence: Float,
    val fromOpticalFlow: Boolean,
    val fromEmptyBoardFallback: Boolean = false
)

/**
 * Thread-safe, zero-drift 60 FPS chessboard corner tracker combining:
 * 1. YOLO11s-pose FP16 ONNX model (chessboard_pose.onnx) running lock-free on a worker thread,
 *    followed by **forward optical-flow propagation** (`keyframeGray -> latestGray`) so async AI
 *    results fuse seamlessly into 60 FPS tracking with ZERO backward snap or native Mat race!
 * 2. OpenCV `findChessboardCornersSB` sub-pixel fallback for completely empty chessboards.
 * 3. OpenCV Lucas-Kanade pyramidal optical flow + RANSAC homography + 1-Euro jitter filter.
 */
class BoardPoseTracker(
    context: Context,
    private val ortEnv: OrtEnvironment
) : AutoCloseable {

    private val session: OrtSession
    private val inputName: String

    private val poseLock = Any()
    private val smoother = CornersSmoother()
    private var prevGray: Mat? = null
    private var prevCorners: BoardCorners? = null
    private var pendingJumpCorners: BoardCorners? = null
    private var lastConfidence: Float = 0f

    companion object {
        const val MODEL_ASSET = "models/chessboard_pose.onnx"
        const val INPUT_SIZE = 640
    }

    init {
        val modelBytes = context.assets.open(MODEL_ASSET).use { it.readBytes() }
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(2, 4))
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = ortEnv.createSession(modelBytes, opts)
        inputName = session.inputNames.first()
    }

    /**
     * Runs YOLO11s-pose (or OpenCV empty-board fallback) WITHOUT holding [poseLock] during heavy
     * inference, then forward-warps the detected corners from [keyframeGray] to the latest camera
     * frame under [poseLock] so there is zero lag jump and zero native Mat concurrency hazard.
     */
    fun detectCornersWithAi(
        frameBitmap: Bitmap,
        keyframeGray: Mat,
        timestampSec: Double
    ): PoseDetectionResult? {
        val (tensor, scale, padX, padY) = preprocessLetterbox(frameBitmap)
        val output = tensor.use { inputTensor ->
            session.run(mapOf(inputName to inputTensor)).use { results ->
                @Suppress("UNCHECKED_CAST")
                (results[0].value as Array<Array<FloatArray>>)[0] // [17, 8400]
            }
        }

        val scores = output[4]
        var bestIdx = -1
        var bestScore = 0.35f
        for (i in scores.indices) {
            if (scores[i] > bestScore) {
                bestScore = scores[i]
                bestIdx = i
            }
        }

        var detectedCorners: BoardCorners? = null
        var detectedConf = 0f
        var fromEmptyFallback = false

        if (bestIdx >= 0) {
            var allVisible = true
            fun extractKpt(k: Int): Point2D {
                val kx = (output[5 + 3 * k][bestIdx] - padX) / scale
                val ky = (output[5 + 3 * k + 1][bestIdx] - padY) / scale
                val kv = output[5 + 3 * k + 2][bestIdx]
                if (kv < 0.25f) allVisible = false
                return Point2D(kx, ky)
            }

            // surawut/yolo11s_pose_chessboard keypoint order: 0=a1, 1=h1, 2=a8, 3=h8
            val rawCorners = BoardCorners(
                a1 = extractKpt(0),
                h1 = extractKpt(1),
                a8 = extractKpt(2),
                h8 = extractKpt(3)
            )
            if (allVisible && isValidBoardQuad(rawCorners, frameBitmap.width, frameBitmap.height)) {
                detectedCorners = rawCorners
                detectedConf = bestScore
            }
        }

        if (detectedCorners == null) {
            val emptyBoard = detectEmptyBoardWithOpenCv(keyframeGray)
            if (emptyBoard != null && isValidBoardQuad(emptyBoard, frameBitmap.width, frameBitmap.height)) {
                detectedCorners = fixParityOrientation(emptyBoard, keyframeGray)
                detectedConf = 0.90f
                fromEmptyFallback = true
            }
        }

        val baseCorners = detectedCorners ?: return null

        // Thread-safe fusion: forward-propagate baseCorners from keyframeGray to latest prevGray!
        synchronized(poseLock) {
            val latestGray = prevGray
            val compensated = if (latestGray != null && latestGray.size() == keyframeGray.size()) {
                warpCornersBetweenFrames(baseCorners, keyframeGray, latestGray) ?: baseCorners
            } else {
                updatePrevGrayLocked(keyframeGray)
                baseCorners
            }

            if (!isValidBoardQuad(compensated, frameBitmap.width, frameBitmap.height)) return null
            val accepted = applyOutlierGuardLocked(compensated) ?: return null
            val nowSec = System.currentTimeMillis() / 1000.0
            val smoothed = smoother.smooth(accepted, maxOf(timestampSec, nowSec))
            prevCorners = smoothed
            lastConfidence = detectedConf
            return PoseDetectionResult(
                corners = smoothed,
                confidence = detectedConf,
                fromOpticalFlow = false,
                fromEmptyBoardFallback = fromEmptyFallback
            )
        }
    }

    /**
     * Thread-safe 60 FPS optical flow update from [prevGray] to [currentGray].
     */
    fun trackWithOpticalFlow(currentGray: Mat, timestampSec: Double): PoseDetectionResult? {
        synchronized(poseLock) {
            val pGray = prevGray
            val pCorners = prevCorners
            if (pGray == null || pCorners == null || pGray.size() != currentGray.size()) {
                updatePrevGrayLocked(currentGray)
                return null
            }

            val updated = warpCornersBetweenFrames(pCorners, pGray, currentGray)
            updatePrevGrayLocked(currentGray)

            if (updated == null || !isValidBoardQuad(updated, currentGray.cols(), currentGray.rows())) {
                return null
            }

            val smoothed = smoother.smooth(updated, timestampSec)
            prevCorners = smoothed
            return PoseDetectionResult(smoothed, lastConfidence, fromOpticalFlow = true)
        }
    }

    /**
     * Computes Lucas-Kanade optical flow on a 5x5 interior board grid from [fromGray] to [toGray]
     * and warps [corners] through the resulting RANSAC homography.
     */
    private fun warpCornersBetweenFrames(
        corners: BoardCorners,
        fromGray: Mat,
        toGray: Mat
    ): BoardCorners? {
        val proj = BoardProjection.fromCorners(corners, fromGray.cols(), fromGray.rows()) ?: return null

        val gridPoints = ArrayList<Point>(25)
        for (gy in 0..4) {
            for (gx in 0..4) {
                val p = proj.projectFlat(0.5f + gx * 1.75f, 0.5f + gy * 1.75f)
                gridPoints.add(Point(p.x.toDouble(), p.y.toDouble()))
            }
        }

        val prevPts = MatOfPoint2f(*gridPoints.toTypedArray())
        val nextPts = MatOfPoint2f()
        val status = MatOfByte()
        val err = MatOfFloat()

        Video.calcOpticalFlowPyrLK(
            fromGray,
            toGray,
            prevPts,
            nextPts,
            status,
            err,
            Size(21.0, 21.0),
            3,
            TermCriteria(TermCriteria.COUNT + TermCriteria.EPS, 20, 0.03)
        )

        val statusArr = status.toArray()
        val prevArr = prevPts.toArray()
        val nextArr = nextPts.toArray()
        val goodPrev = ArrayList<Point>()
        val goodNext = ArrayList<Point>()
        for (i in statusArr.indices) {
            if (statusArr[i].toInt() == 1) {
                goodPrev.add(prevArr[i])
                goodNext.add(nextArr[i])
            }
        }

        prevPts.release(); nextPts.release(); status.release(); err.release()
        if (goodPrev.size < 8) return null

        val srcMat = MatOfPoint2f(*goodPrev.toTypedArray())
        val dstMat = MatOfPoint2f(*goodNext.toTypedArray())
        val deltaH = Calib3d.findHomography(srcMat, dstMat, Calib3d.RANSAC, 4.0)
        srcMat.release(); dstMat.release()

        if (deltaH.empty() || deltaH.rows() != 3 || deltaH.cols() != 3) {
            deltaH.release()
            return null
        }

        val hArr = DoubleArray(9)
        deltaH.get(0, 0, hArr)
        deltaH.release()

        fun warpPt(p: Point2D): Point2D {
            val x = hArr[0] * p.x + hArr[1] * p.y + hArr[2]
            val y = hArr[3] * p.x + hArr[4] * p.y + hArr[5]
            val w = hArr[6] * p.x + hArr[7] * p.y + hArr[8]
            return if (kotlin.math.abs(w) > 1e-6) Point2D((x / w).toFloat(), (y / w).toFloat()) else p
        }

        return BoardCorners(
            a8 = warpPt(corners.a8),
            h8 = warpPt(corners.h8),
            h1 = warpPt(corners.h1),
            a1 = warpPt(corners.a1)
        )
    }

    private fun detectEmptyBoardWithOpenCv(gray: Mat): BoardCorners? {
        val maxDim = 480.0
        val scale = min(1.0, maxDim / maxOf(gray.cols(), gray.rows()).toDouble())
        val small = if (scale < 0.99) {
            Mat().also {
                Imgproc.resize(gray, it, Size(gray.cols() * scale, gray.rows() * scale), 0.0, 0.0, Imgproc.INTER_AREA)
            }
        } else {
            gray
        }

        val corners7x7 = MatOfPoint2f()
        val found = try {
            Calib3d.findChessboardCornersSB(
                small,
                Size(7.0, 7.0),
                corners7x7,
                Calib3d.CALIB_CB_NORMALIZE_IMAGE or Calib3d.CALIB_CB_ACCURACY
            )
        } catch (_: Exception) {
            false
        }

        if (small !== gray) small.release()
        if (!found) {
            corners7x7.release()
            return null
        }

        val pts = corners7x7.toArray()
        corners7x7.release()
        if (pts.size != 49) return null

        val invScale = (1.0 / scale).toFloat()
        fun pt(row: Int, col: Int): Point2D {
            val p = pts[row * 7 + col]
            return Point2D((p.x * invScale).toFloat(), (p.y * invScale).toFloat())
        }

        fun extrap(outer: Point2D, inner: Point2D): Point2D =
            Point2D(2f * outer.x - inner.x, 2f * outer.y - inner.y)

        return BoardCorners.fromUnorderedQuad(
            listOf(
                extrap(pt(0, 0), pt(1, 1)),
                extrap(pt(0, 6), pt(1, 5)),
                extrap(pt(6, 6), pt(5, 5)),
                extrap(pt(6, 0), pt(5, 1))
            )
        )
    }

    private fun fixParityOrientation(corners: BoardCorners, gray: Mat): BoardCorners {
        val proj = BoardProjection.fromCorners(corners, gray.cols(), gray.rows()) ?: return corners
        var lightSum = 0.0
        var darkSum = 0.0
        var lightCnt = 0
        var darkCnt = 0

        for (rank in 0..7) {
            for (file in 0..7) {
                val p = proj.projectFlat(file + 0.5f, (7 - rank) + 0.5f)
                val ix = p.x.roundToInt()
                val iy = p.y.roundToInt()
                if (ix in 2 until gray.cols() - 2 && iy in 2 until gray.rows() - 2) {
                    val v = gray.get(iy, ix)?.firstOrNull() ?: continue
                    if ((file + rank) % 2 != 0) {
                        lightSum += v; lightCnt++
                    } else {
                        darkSum += v; darkCnt++
                    }
                }
            }
        }
        if (lightCnt == 0 || darkCnt == 0) return corners
        val lightMean = lightSum / lightCnt
        val darkMean = darkSum / darkCnt
        return if (darkMean - lightMean > 15.0) corners.rotated(1) else corners
    }

    private fun applyOutlierGuardLocked(candidate: BoardCorners): BoardCorners? {
        val prev = prevCorners ?: run {
            pendingJumpCorners = null
            return candidate
        }
        val diag = hypot((prev.h1.x - prev.a8.x).toDouble(), (prev.h1.y - prev.a8.y).toDouble()).toFloat()
            .coerceAtLeast(100f)
        // Compare against camera-upright normalized corners so a 90/180 label flip doesn't look like a jump
        val prevUp = prev.toCameraUpright().first
        val candUp = candidate.toCameraUpright().first
        val maxShift = maxOf(
            hypot((candUp.a8.x - prevUp.a8.x).toDouble(), (candUp.a8.y - prevUp.a8.y).toDouble()).toFloat(),
            hypot((candUp.h8.x - prevUp.h8.x).toDouble(), (candUp.h8.y - prevUp.h8.y).toDouble()).toFloat(),
            hypot((candUp.h1.x - prevUp.h1.x).toDouble(), (candUp.h1.y - prevUp.h1.y).toDouble()).toFloat(),
            hypot((candUp.a1.x - prevUp.a1.x).toDouble(), (candUp.a1.y - prevUp.a1.y).toDouble()).toFloat()
        )
        if (maxShift <= diag * 0.20f) {
            pendingJumpCorners = null
            return candidate
        }
        val pending = pendingJumpCorners
        if (pending != null) {
            val pendUp = pending.toCameraUpright().first
            val diffPending = hypot((candUp.a8.x - pendUp.a8.x).toDouble(), (candUp.a8.y - pendUp.a8.y).toDouble()).toFloat()
            if (diffPending <= diag * 0.14f) {
                pendingJumpCorners = null
                smoother.reset()
                return candidate
            }
        }
        pendingJumpCorners = candidate
        return null
    }

    private fun isValidBoardQuad(corners: BoardCorners, imgW: Int, imgH: Int): Boolean {
        if (!corners.isConvexQuad()) return false
        val minArea = imgW * imgH * 0.025f
        if (corners.area() < minArea) return false
        val pts = corners.asOrderedList()
        for (i in 0 until 4) {
            val a = pts[i]
            val b = pts[(i + 1) % 4]
            if (hypot((b.x - a.x).toDouble(), (b.y - a.y).toDouble()) < 32.0) return false
        }
        return true
    }

    fun setManualCorners(corners: BoardCorners, currentGray: Mat?) = synchronized(poseLock) {
        smoother.reset()
        prevCorners = corners
        pendingJumpCorners = null
        lastConfidence = 1.0f
        if (currentGray != null) updatePrevGrayLocked(currentGray)
    }

    fun updatePrevGray(gray: Mat) = synchronized(poseLock) {
        updatePrevGrayLocked(gray)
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
        synchronized(poseLock) {
            prevGray?.release()
            prevGray = null
        }
        session.close()
    }

    fun bitmapToGrayMat(bitmap: Bitmap): Mat {
        val w = bitmap.width
        val h = bitmap.height
        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
        val grayBytes = ByteArray(w * h)
        for (i in pixels.indices) {
            val px = pixels[i]
            val r = (px shr 16) and 0xFF
            val g = (px shr 8) and 0xFF
            val b = px and 0xFF
            grayBytes[i] = ((r * 77 + g * 150 + b * 29) shr 8).toByte()
        }
        val mat = Mat(h, w, CvType.CV_8UC1)
        mat.put(0, 0, grayBytes)
        return mat
    }
}
