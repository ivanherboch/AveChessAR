package com.chessar.offline.vision

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import com.chessar.offline.chess.Piece
import com.chessar.offline.chess.PieceColor
import com.chessar.offline.chess.PieceType
import com.chessar.offline.chess.SquareCandidate
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min

data class RawPieceDetection(
    val classId: Int,
    val confidence: Float,
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val secondClassId: Int = -1,
    val secondConfidence: Float = 0f
)

data class PieceRecognitionFrame(
    val squareCandidates: List<List<SquareCandidate>>, // 64 squares (rank * 8 + file)
    val handDetected: Boolean,
    val totalPiecesDetected: Int,
    val isBoardEmpty: Boolean
)

/**
 * High-accuracy 3D chess piece recognizer using FP16 YOLO11m (chess_pieces.onnx):
 * - Adaptive CLAHE lighting normalization on dim / low-contrast warped boards.
 * - Top-2 class preservation per detection so FenSanitizer has real runner-up probabilities
 *   (crucial for recovering Kings misclassified as Queens or resolving duplicate Kings).
 * - Piece-height-aware 3D base anchoring (taller pieces anchor lower inside their box).
 * - Exponential temporal voting + clean empty-board detection for virtual AR mode.
 */
class PieceRecognizer(
    context: Context,
    private val ortEnv: OrtEnvironment
) : AutoCloseable {

    private val session: OrtSession
    private val inputName: String

    // Exponential moving average of per-square piece votes (64 x 12 classes)
    private val temporalVotes = Array(64) { FloatArray(12) }
    private var stableFrameCount = 0

    companion object {
        const val MODEL_ASSET = "models/chess_pieces.onnx"
        const val BOARD_SIZE = 640
        const val CLASS_HAND = 0

        // Exact class mapping from surawut/yolo11m_pieces.pt:
        // {0: 'Hand', 1: 'bB', 2: 'bK', 3: 'bN', 4: 'bP', 5: 'bQ', 6: 'bR',
        //  7: 'wB', 8: 'wK', 9: 'wN', 10: 'wP', 11: 'wQ', 12: 'wR'}
        val PIECE_CLASSES: Array<Piece> = arrayOf(
            Piece(PieceColor.BLACK, PieceType.BISHOP), // 1 -> idx 0
            Piece(PieceColor.BLACK, PieceType.KING),   // 2 -> idx 1
            Piece(PieceColor.BLACK, PieceType.KNIGHT), // 3 -> idx 2
            Piece(PieceColor.BLACK, PieceType.PAWN),   // 4 -> idx 3
            Piece(PieceColor.BLACK, PieceType.QUEEN),  // 5 -> idx 4
            Piece(PieceColor.BLACK, PieceType.ROOK),   // 6 -> idx 5
            Piece(PieceColor.WHITE, PieceType.BISHOP), // 7 -> idx 6
            Piece(PieceColor.WHITE, PieceType.KING),   // 8 -> idx 7
            Piece(PieceColor.WHITE, PieceType.KNIGHT), // 9 -> idx 8
            Piece(PieceColor.WHITE, PieceType.PAWN),   // 10 -> idx 9
            Piece(PieceColor.WHITE, PieceType.QUEEN),  // 11 -> idx 10
            Piece(PieceColor.WHITE, PieceType.ROOK)    // 12 -> idx 11
        )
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

    fun resetTemporalVotes() {
        for (sq in 0 until 64) temporalVotes[sq].fill(0f)
        stableFrameCount = 0
    }

    fun recognize(frameBitmap: Bitmap, corners: BoardCorners): PieceRecognitionFrame {
        val warped = warpBoardToTopDown(frameBitmap, corners)
        val detections = runInferenceOnWarped(warped)
        warped.recycle()

        val handDetected = detections.any { it.classId == CLASS_HAND && it.confidence >= 0.40f }
        if (handDetected) {
            return PieceRecognitionFrame(
                squareCandidates = buildCandidatesFromVotes(),
                handDetected = true,
                totalPiecesDetected = detections.count { it.classId != CLASS_HAND },
                isBoardEmpty = false
            )
        }

        // Decay previous temporal votes and accumulate current frame
        val decay = if (stableFrameCount == 0) 0f else 0.50f
        val weight = 1f - decay
        for (sq in 0 until 64) {
            for (c in 0 until 12) temporalVotes[sq][c] *= decay
        }

        val cellSize = BOARD_SIZE / 8f
        var pieceCount = 0
        var strongPieceCount = 0

        for (det in detections) {
            if (det.classId !in 1..12) continue
            pieceCount++
            if (det.confidence >= 0.45f) strongPieceCount++

            val piece = PIECE_CLASSES[det.classId - 1]
            // Piece-height-aware 3D base anchor: tall pieces (King/Queen/Bishop) anchor lower
            val verticalRatio = when (piece.type) {
                PieceType.KING, PieceType.QUEEN, PieceType.BISHOP -> 0.62f
                PieceType.ROOK, PieceType.KNIGHT -> 0.58f
                PieceType.PAWN -> 0.54f
            }

            val anchorX = (det.x1 + det.x2) * 0.5f
            val anchorY = det.y1 + (det.y2 - det.y1) * verticalRatio
            val file = (anchorX / cellSize).toInt().coerceIn(0, 7)
            val topRow = (anchorY / cellSize).toInt().coerceIn(0, 7)
            val rank = 7 - topRow
            val sqIdx = rank * 8 + file

            val primaryIdx = det.classId - 1
            temporalVotes[sqIdx][primaryIdx] = min(1f, temporalVotes[sqIdx][primaryIdx] + det.confidence * weight)

            // Also record runner-up class probability so FenSanitizer can resolve King/Queen ambiguity
            if (det.secondClassId in 1..12 && det.secondConfidence >= 0.12f) {
                val secIdx = det.secondClassId - 1
                temporalVotes[sqIdx][secIdx] = min(1f, temporalVotes[sqIdx][secIdx] + det.secondConfidence * weight * 0.85f)
            }
        }
        stableFrameCount++

        return PieceRecognitionFrame(
            squareCandidates = buildCandidatesFromVotes(),
            handDetected = false,
            totalPiecesDetected = pieceCount,
            isBoardEmpty = (strongPieceCount == 0 && pieceCount <= 1)
        )
    }

    private fun buildCandidatesFromVotes(): List<List<SquareCandidate>> {
        return List(64) { sqIdx ->
            val votes = temporalVotes[sqIdx]
            val list = ArrayList<SquareCandidate>(3)
            for (c in 0 until 12) {
                if (votes[c] >= 0.10f) {
                    list.add(SquareCandidate(PIECE_CLASSES[c], votes[c].coerceAtMost(1f)))
                }
            }
            list.sortByDescending { it.confidence }
            list
        }
    }

    private fun warpBoardToTopDown(src: Bitmap, corners: BoardCorners): Bitmap {
        val dst = Bitmap.createBitmap(BOARD_SIZE, BOARD_SIZE, Bitmap.Config.ARGB_8888)
        val matrix = Matrix()
        val srcPts = floatArrayOf(
            corners.a8.x, corners.a8.y,
            corners.h8.x, corners.h8.y,
            corners.h1.x, corners.h1.y,
            corners.a1.x, corners.a1.y
        )
        val dstPts = floatArrayOf(
            0f, 0f,
            BOARD_SIZE.toFloat(), 0f,
            BOARD_SIZE.toFloat(), BOARD_SIZE.toFloat(),
            0f, BOARD_SIZE.toFloat()
        )
        matrix.setPolyToPoly(srcPts, 0, dstPts, 0, 4)
        val canvas = Canvas(dst)
        val paint = Paint(Paint.FILTER_BITMAP_FLAG)
        canvas.drawBitmap(src, matrix, paint)
        return dst
    }

    /**
     * Converts the 640x640 warped board to an NCHW float tensor, applying adaptive CLAHE
     * lighting normalization automatically if the scene is dim or low-contrast.
     */
    private fun runInferenceOnWarped(warped: Bitmap): List<RawPieceDetection> {
        val pixels = IntArray(BOARD_SIZE * BOARD_SIZE)
        warped.getPixels(pixels, 0, BOARD_SIZE, 0, 0, BOARD_SIZE, BOARD_SIZE)

        val rgbBytes = ByteArray(BOARD_SIZE * BOARD_SIZE * 3)
        var j = 0
        for (i in pixels.indices) {
            val px = pixels[i]
            rgbBytes[j++] = ((px shr 16) and 0xFF).toByte()
            rgbBytes[j++] = ((px shr 8) and 0xFF).toByte()
            rgbBytes[j++] = (px and 0xFF).toByte()
        }

        val enhancedRgb = enhanceLightingIfNeeded(rgbBytes)
        val planeSize = BOARD_SIZE * BOARD_SIZE
        val floatBuf = FloatBuffer.allocate(3 * planeSize)
        val arr = floatBuf.array()
        var idx = 0
        for (i in 0 until planeSize) {
            arr[i] = (enhancedRgb[idx++].toInt() and 0xFF) / 255f
            arr[planeSize + i] = (enhancedRgb[idx++].toInt() and 0xFF) / 255f
            arr[2 * planeSize + i] = (enhancedRgb[idx++].toInt() and 0xFF) / 255f
        }

        val output = OnnxTensor.createTensor(
            ortEnv,
            floatBuf,
            longArrayOf(1, 3, BOARD_SIZE.toLong(), BOARD_SIZE.toLong())
        ).use { tensor ->
            session.run(mapOf(inputName to tensor)).use { results ->
                @Suppress("UNCHECKED_CAST")
                (results[0].value as Array<Array<FloatArray>>)[0] // [17, 8400]
            }
        }

        return decodeYoloDetections(output, confThreshold = 0.28f, iouThreshold = 0.45f)
    }

    private fun enhanceLightingIfNeeded(rgbBytes: ByteArray): ByteArray {
        return try {
            val rgbMat = Mat(BOARD_SIZE, BOARD_SIZE, CvType.CV_8UC3)
            rgbMat.put(0, 0, rgbBytes)
            val lab = Mat()
            Imgproc.cvtColor(rgbMat, lab, Imgproc.COLOR_RGB2Lab)
            val channels = ArrayList<Mat>(3)
            Core.split(lab, channels)
            val lChan = channels[0]

            val mean = MatOfDouble()
            val std = MatOfDouble()
            Core.meanStdDev(lChan, mean, std)
            val meanL = mean.toArray().firstOrNull() ?: 128.0
            val stdL = std.toArray().firstOrNull() ?: 60.0
            mean.release(); std.release()

            val result = if (meanL < 95.0 || stdL < 42.0) {
                val clahe = Imgproc.createCLAHE(1.6, Size(8.0, 8.0))
                val lEq = Mat()
                clahe.apply(lChan, lEq)
                channels[0].release()
                channels[0] = lEq
                Core.merge(channels, lab)
                val outRgb = Mat()
                Imgproc.cvtColor(lab, outRgb, Imgproc.COLOR_Lab2RGB)
                val outBytes = ByteArray(rgbBytes.size)
                outRgb.get(0, 0, outBytes)
                outRgb.release()
                outBytes
            } else {
                rgbBytes
            }

            channels.forEach { it.release() }
            lab.release()
            rgbMat.release()
            result
        } catch (_: Exception) {
            rgbBytes
        }
    }

    override fun close() {
        session.close()
    }
}

/**
 * Pure-Kotlin YOLOv8/YOLO11 detection decoder preserving Top-2 class probabilities + class-agnostic NMS.
 */
fun decodeYoloDetections(
    output: Array<FloatArray>,
    confThreshold: Float = 0.28f,
    iouThreshold: Float = 0.45f
): List<RawPieceDetection> {
    if (output.size < 5) return emptyList()
    val numAnchors = output[0].size
    val numClasses = output.size - 4
    val candidates = ArrayList<RawPieceDetection>(64)

    for (i in 0 until numAnchors) {
        var bestCls = -1
        var bestScore = confThreshold
        var secCls = -1
        var secScore = 0f

        for (c in 0 until numClasses) {
            val s = output[4 + c][i]
            if (s > bestScore) {
                secCls = bestCls
                secScore = bestScore
                bestScore = s
                bestCls = c
            } else if (s > secScore && c != bestCls) {
                secScore = s
                secCls = c
            }
        }
        if (bestCls >= 0) {
            val cx = output[0][i]
            val cy = output[1][i]
            val bw = output[2][i]
            val bh = output[3][i]
            candidates.add(
                RawPieceDetection(
                    classId = bestCls,
                    confidence = bestScore,
                    x1 = cx - bw * 0.5f,
                    y1 = cy - bh * 0.5f,
                    x2 = cx + bw * 0.5f,
                    y2 = cy + bh * 0.5f,
                    secondClassId = secCls,
                    secondConfidence = secScore
                )
            )
        }
    }

    candidates.sortByDescending { it.confidence }
    val kept = ArrayList<RawPieceDetection>(candidates.size)
    for (cand in candidates) {
        var suppressed = false
        for (k in kept) {
            if ((cand.classId == PieceRecognizer.CLASS_HAND) != (k.classId == PieceRecognizer.CLASS_HAND)) continue
            if (computeIoU(cand, k) > iouThreshold) {
                suppressed = true
                break
            }
        }
        if (!suppressed) kept.add(cand)
    }
    return kept
}

private fun computeIoU(a: RawPieceDetection, b: RawPieceDetection): Float {
    val ix1 = max(a.x1, b.x1)
    val iy1 = max(a.y1, b.y1)
    val ix2 = min(a.x2, b.x2)
    val iy2 = min(a.y2, b.y2)
    val iw = max(0f, ix2 - ix1)
    val ih = max(0f, iy2 - iy1)
    val inter = iw * ih
    if (inter <= 0f) return 0f
    val areaA = max(0f, a.x2 - a.x1) * max(0f, a.y2 - a.y1)
    val areaB = max(0f, b.x2 - b.x1) * max(0f, b.y2 - b.y1)
    return inter / max(1e-6f, areaA + areaB - inter)
}
