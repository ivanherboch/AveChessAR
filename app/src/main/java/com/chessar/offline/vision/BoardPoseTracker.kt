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
import kotlin.math.min
import kotlin.math.roundToInt

data class PoseDetectionResult(
    val corners: BoardCorners,
    val confidence: Float,
    val fromOpticalFlow: Boolean
)

/**
 * Tracks the 4 chessboard corners (a8, h8, h1, a1) at 60 FPS using:
 * 1. YOLO11s-pose ONNX model (chessboard_pose.onnx) on keyframes for semantic corner localization.
 * 2. OpenCV Lucas-Kanade pyramidal optical flow + RANSAC homography between keyframes for smooth AR tracking.
 * 3. 1-Euro temporal smoothing to eliminate jitter while keeping latency minimal.
 */
class BoardPoseTracker(
    context: Context,
    private val ortEnv: OrtEnvironment
) : AutoCloseable {

    private val session: OrtSession
    private val inputName: String
    private val smoother = CornersSmoother()

    private var prevGray: Mat? = null
    private var prevCorners: BoardCorners? = null
    private var lastConfidence: Float = 0f

    companion object {
        const val MODEL_ASSET = "models/chessboard_pose.onnx"
        const val INPUT_SIZE = 640
    }

    init {
        val modelBytes = context.assets.open(MODEL_ASSET).use { it.readBytes() }
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(2)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = ortEnv.createSession(modelBytes, opts)
        inputName = session.inputNames.first()
    }

    /**
     * Runs YOLO11s-pose on [frameBitmap] to detect the 4 semantic chessboard corners (a1, h1, a8, h8).
     */
    fun detectCornersWithAi(frameBitmap: Bitmap, timestampSec: Double): PoseDetectionResult? {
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
        if (bestIdx < 0) return null

        // Keypoint order in surawut/yolo11s_pose_chessboard: 0=a1, 1=h1, 2=a8, 3=h8
        fun extractKpt(k: Int): Point2D {
            val kx = (output[5 + 3 * k][bestIdx] - padX) / scale
            val ky = (output[5 + 3 * k + 1][bestIdx] - padY) / scale
            return Point2D(kx, ky)
        }

        val rawCorners = BoardCorners(
            a1 = extractKpt(0),
            h1 = extractKpt(1),
            a8 = extractKpt(2),
            h8 = extractKpt(3)
        )

        val minArea = frameBitmap.width * frameBitmap.height * 0.03f
        if (!rawCorners.isConvexQuad() || rawCorners.area() < minArea) return null

        val smoothed = smoother.smooth(rawCorners, timestampSec)
        prevCorners = smoothed
        lastConfidence = bestScore
        return PoseDetectionResult(smoothed, bestScore, fromOpticalFlow = false)
    }

    /**
     * Updates the tracked corners from the previous frame to [currentGray] using Lucas-Kanade
     * pyramidal optical flow on a 5x5 grid of points inside the board + RANSAC homography.
     */
    fun trackWithOpticalFlow(currentGray: Mat, timestampSec: Double): PoseDetectionResult? {
        val pGray = prevGray
        val pCorners = prevCorners
        if (pGray == null || pCorners == null || pGray.size() != currentGray.size()) {
            updatePrevGray(currentGray)
            return null
        }

        val proj = BoardProjection.fromCorners(pCorners, currentGray.cols(), currentGray.rows())
        if (proj == null) {
            updatePrevGray(currentGray)
            return null
        }

        // Sample 5x5 interior grid points on the board for robust optical flow
        val gridPoints = ArrayList<Point>(25)
        for (gy in 0..4) {
            for (gx in 0..4) {
                val bx = 0.5f + gx * 1.75f
                val by = 0.5f + gy * 1.75f
                val p = proj.projectFlat(bx, by)
                gridPoints.add(Point(p.x.toDouble(), p.y.toDouble()))
            }
        }

        val prevPts = MatOfPoint2f(*gridPoints.toTypedArray())
        val nextPts = MatOfPoint2f()
        val status = MatOfByte()
        val err = MatOfFloat()

        Video.calcOpticalFlowPyrLK(
            pGray,
            currentGray,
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
        updatePrevGray(currentGray)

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

        val updated = BoardCorners(
            a8 = warpPt(pCorners.a8),
            h8 = warpPt(pCorners.h8),
            h1 = warpPt(pCorners.h1),
            a1 = warpPt(pCorners.a1)
        )

        val minArea = currentGray.cols() * currentGray.rows() * 0.03f
        if (!updated.isConvexQuad() || updated.area() < minArea) return null

        val smoothed = smoother.smooth(updated, timestampSec)
        prevCorners = smoothed
        return PoseDetectionResult(smoothed, lastConfidence, fromOpticalFlow = true)
    }

    /** Sets manually calibrated corners and resets temporal smoothing. */
    fun setManualCorners(corners: BoardCorners, currentGray: Mat?) {
        smoother.reset()
        prevCorners = corners
        lastConfidence = 1.0f
        if (currentGray != null) updatePrevGray(currentGray)
    }

    fun updatePrevGray(gray: Mat) {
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
        prevGray?.release()
        prevGray = null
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
