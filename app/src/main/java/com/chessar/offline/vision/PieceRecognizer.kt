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
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min

data class RawPieceDetection(
    val classId: Int,
    val confidence: Float,
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float
)

data class PieceRecognitionFrame(
    val squareCandidates: List<List<SquareCandidate>>, // 64 squares (rank * 8 + file)
    val handDetected: Boolean,
    val totalPiecesDetected: Int
)

/**
 * Recognizes the 12 physical 3D chess piece classes + Hand occlusion using YOLO11m (chess_pieces.onnx).
 * - Perspective-warps the board quad into a canonical 640x640 top-down image.
 * - Uses 3D base-anchored square projection to prevent tall pieces (King/Queen) from bleeding into adjacent ranks.
 * - Aggregates detections over a temporal voting window for flicker-free FEN reconstruction.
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

        // Exact class mapping verified from surawut/yolo11m_pieces.pt:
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
            setIntraOpNumThreads(2)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = ortEnv.createSession(modelBytes, opts)
        inputName = session.inputNames.first()
    }

    fun resetTemporalVotes() {
        for (sq in 0 until 64) temporalVotes[sq].fill(0f)
        stableFrameCount = 0
    }

    /**
     * Warps [frameBitmap] using [corners] (a8, h8, h1, a1) into a 640x640 top-down board and runs inference.
     */
    fun recognize(frameBitmap: Bitmap, corners: BoardCorners): PieceRecognitionFrame {
        val warped = warpBoardToTopDown(frameBitmap, corners)
        val detections = runInferenceOnWarped(warped)
        warped.recycle()

        val handDetected = detections.any { it.classId == CLASS_HAND && it.confidence >= 0.40f }
        if (handDetected) {
            return PieceRecognitionFrame(
                squareCandidates = buildCandidatesFromVotes(),
                handDetected = true,
                totalPiecesDetected = detections.count { it.classId != CLASS_HAND }
            )
        }

        // Decay previous temporal votes and accumulate current frame
        val decay = if (stableFrameCount == 0) 0f else 0.55f
        val weight = 1f - decay
        for (sq in 0 until 64) {
            for (c in 0 until 12) temporalVotes[sq][c] *= decay
        }

        val cellSize = BOARD_SIZE / 8f
        var pieceCount = 0
        for (det in detections) {
            if (det.classId !in 1..12) continue
            pieceCount++
            // 3D base anchor: horizontal center, slightly below vertical center (58% down from top)
            // so tall pieces leaning backward in perspective stay mapped to their true base square.
            val anchorX = (det.x1 + det.x2) * 0.5f
            val anchorY = det.y1 + (det.y2 - det.y1) * 0.58f
            val file = (anchorX / cellSize).toInt().coerceIn(0, 7)
            val topRow = (anchorY / cellSize).toInt().coerceIn(0, 7)
            val rank = 7 - topRow
            val sqIdx = rank * 8 + file
            val pieceClsIdx = det.classId - 1
            temporalVotes[sqIdx][pieceClsIdx] = max(
                temporalVotes[sqIdx][pieceClsIdx],
                temporalVotes[sqIdx][pieceClsIdx] + det.confidence * weight
            )
        }
        stableFrameCount++

        return PieceRecognitionFrame(
            squareCandidates = buildCandidatesFromVotes(),
            handDetected = false,
            totalPiecesDetected = pieceCount
        )
    }

    private fun buildCandidatesFromVotes(): List<List<SquareCandidate>> {
        return List(64) { sqIdx ->
            val votes = temporalVotes[sqIdx]
            val list = ArrayList<SquareCandidate>(3)
            for (c in 0 until 12) {
                if (votes[c] >= 0.12f) {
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

    private fun runInferenceOnWarped(warped: Bitmap): List<RawPieceDetection> {
        val pixels = IntArray(BOARD_SIZE * BOARD_SIZE)
        warped.getPixels(pixels, 0, BOARD_SIZE, 0, 0, BOARD_SIZE, BOARD_SIZE)

        val planeSize = BOARD_SIZE * BOARD_SIZE
        val floatBuf = FloatBuffer.allocate(3 * planeSize)
        val arr = floatBuf.array()
        for (i in 0 until planeSize) {
            val px = pixels[i]
            arr[i] = ((px shr 16) and 0xFF) / 255f
            arr[planeSize + i] = ((px shr 8) and 0xFF) / 255f
            arr[2 * planeSize + i] = (px and 0xFF) / 255f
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

        return decodeYoloDetections(output, confThreshold = 0.30f, iouThreshold = 0.45f)
    }

    override fun close() {
        session.close()
    }
}

/**
 * Pure-Kotlin YOLOv8/YOLO11 detection decoder + class-agnostic NMS (unit-testable on JVM).
 */
fun decodeYoloDetections(
    output: Array<FloatArray>,
    confThreshold: Float = 0.30f,
    iouThreshold: Float = 0.45f
): List<RawPieceDetection> {
    if (output.size < 5) return emptyList()
    val numAnchors = output[0].size
    val numClasses = output.size - 4
    val candidates = ArrayList<RawPieceDetection>(64)

    for (i in 0 until numAnchors) {
        var bestCls = -1
        var bestScore = confThreshold
        for (c in 0 until numClasses) {
            val s = output[4 + c][i]
            if (s > bestScore) {
                bestScore = s
                bestCls = c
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
                    y2 = cy + bh * 0.5f
                )
            )
        }
    }

    candidates.sortByDescending { it.confidence }
    val kept = ArrayList<RawPieceDetection>(candidates.size)
    for (cand in candidates) {
        var suppressed = false
        for (k in kept) {
            // Allow Hand box to overlap pieces, suppress overlapping piece boxes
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
