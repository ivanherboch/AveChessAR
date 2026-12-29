package com.chessar.offline.vision

import ai.onnxruntime.OrtEnvironment
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import androidx.camera.core.ImageProxy
import com.chessar.offline.chess.BoardState
import com.chessar.offline.chess.ChessRules
import com.chessar.offline.chess.EngineAnalysis
import com.chessar.offline.chess.FenSanitizer
import com.chessar.offline.chess.Piece
import com.chessar.offline.chess.PieceColor
import com.chessar.offline.chess.Square
import com.chessar.offline.engine.StockfishUciEngine
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import org.opencv.android.OpenCVLoader
import java.util.concurrent.atomic.AtomicBoolean

data class ChessArUiState(
    val isReady: Boolean = false,
    val statusMessage: String = "Initialisation hors-ligne (Stockfish + IA)…",
    val frameWidth: Int = 1,
    val frameHeight: Int = 1,
    val boardCorners: BoardCorners? = null,
    val boardConfidence: Float = 0f,
    val rotationQuarterTurns: Int = 0,
    val sideToMove: PieceColor = PieceColor.WHITE,
    val isPositionLocked: Boolean = false,
    val isManualCalibrationMode: Boolean = false,
    val showSecondaryMove: Boolean = true,
    val showGridOverlay: Boolean = true,
    val handDetected: Boolean = false,
    val detectedBoard: BoardState? = null,
    val isBoardValid: Boolean = false,
    val warnings: List<String> = emptyList(),
    val manualOverrides: Map<Int, Piece?> = emptyMap(),
    val analysis: EngineAnalysis? = null,
    val isAnalyzing: Boolean = false,
    val lastDetectedMoveUci: String? = null
)

/**
 * Coordinates the 100% offline real-time pipeline:
 * CameraX frame -> BoardPoseTracker (60 FPS optical flow + YOLO11s-pose)
 *               -> PieceRecognizer (YOLO11m + temporal voting + Hand occlusion guard)
 *               -> FenSanitizer + ChessRules (auto-turn transition on physical move)
 *               -> Stockfish 17 native NDK (MultiPV=2)
 */
class ChessArController(private val context: Context) {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val _uiState = MutableStateFlow(ChessArUiState())
    val uiState: StateFlow<ChessArUiState> = _uiState.asStateFlow()

    private var ortEnv: OrtEnvironment? = null
    private var poseTracker: BoardPoseTracker? = null
    private var pieceRecognizer: PieceRecognizer? = null
    private val stockfish = StockfishUciEngine()

    private val frameBusy = AtomicBoolean(false)
    private var lastPoseAiMs = 0L
    private var lastPieceAiMs = 0L
    private var lastAnalyzedFen: String? = null
    private var analysisJob: Job? = null
    private var lastValidBoard: BoardState? = null

    fun initialize() {
        scope.launch(Dispatchers.IO) {
            try {
                OpenCVLoader.initLocal()
                _uiState.update { it.copy(statusMessage = "Chargement des réseaux IA hors-ligne…") }
                val env = OrtEnvironment.getEnvironment()
                ortEnv = env
                poseTracker = BoardPoseTracker(context, env)
                pieceRecognizer = PieceRecognizer(context, env)

                _uiState.update { it.copy(statusMessage = "Démarrage de Stockfish 17 (NNUE)…") }
                val (bigNet, smallNet) = StockfishUciEngine.extractNnueFiles(context)
                val ok = stockfish.initialize(
                    bigNetPath = bigNet.absolutePath,
                    smallNetPath = smallNet.absolutePath,
                    threads = 2,
                    hashMb = 32,
                    multiPv = 2
                )

                _uiState.update {
                    it.copy(
                        isReady = ok,
                        statusMessage = if (ok) {
                            "Filmez l'échiquier pour détecter la position"
                        } else {
                            "Erreur d'initialisation de Stockfish"
                        }
                    )
                }
            } catch (e: Exception) {
                _uiState.update {
                    it.copy(isReady = false, statusMessage = "Erreur init : ${e.message}")
                }
            }
        }
    }

    fun processCameraFrame(imageProxy: ImageProxy) {
        if (!_uiState.value.isReady || !frameBusy.compareAndSet(false, true)) {
            imageProxy.close()
            return
        }

        try {
            val bitmap = imageProxyToUprightBitmap(imageProxy)
            val nowMs = System.currentTimeMillis()
            val nowSec = nowMs / 1000.0
            val tracker = poseTracker ?: return
            val recognizer = pieceRecognizer ?: return
            val state = _uiState.value

            val grayMat = tracker.bitmapToGrayMat(bitmap)

            // 1. Track board corners: AI keyframe every 450ms (unless manual calibration), optical flow in between
            var poseResult: PoseDetectionResult? = null
            if (state.isManualCalibrationMode) {
                poseResult = state.boardCorners?.let { PoseDetectionResult(it, 1f, fromOpticalFlow = false) }
                tracker.updatePrevGray(grayMat)
            } else {
                val shouldRunPoseAi = state.boardCorners == null || (nowMs - lastPoseAiMs >= 450L)
                if (shouldRunPoseAi) {
                    poseResult = tracker.detectCornersWithAi(bitmap, nowSec)
                    if (poseResult != null) {
                        lastPoseAiMs = nowMs
                        tracker.updatePrevGray(grayMat)
                    } else {
                        poseResult = tracker.trackWithOpticalFlow(grayMat, nowSec)
                    }
                } else {
                    poseResult = tracker.trackWithOpticalFlow(grayMat, nowSec)
                }
            }
            grayMat.release()

            val effectiveCorners = poseResult?.corners?.rotated(state.rotationQuarterTurns)
            _uiState.update {
                it.copy(
                    frameWidth = bitmap.width,
                    frameHeight = bitmap.height,
                    boardCorners = effectiveCorners ?: it.boardCorners,
                    boardConfidence = poseResult?.confidence ?: it.boardConfidence
                )
            }

            // 2. Recognize pieces every 280ms when corners are available and position is not locked
            if (effectiveCorners != null && !state.isPositionLocked && !state.isManualCalibrationMode &&
                (nowMs - lastPieceAiMs >= 280L)
            ) {
                lastPieceAiMs = nowMs
                val rec = recognizer.recognize(bitmap, effectiveCorners)
                if (rec.handDetected) {
                    _uiState.update {
                        it.copy(
                            handDetected = true,
                            statusMessage = "Main détectée — pause de l'analyse"
                        )
                    }
                } else {
                    val sanitized = FenSanitizer.sanitize(
                        squareCandidates = rec.squareCandidates,
                        preferredSideToMove = state.sideToMove,
                        manualOverrides = state.manualOverrides
                    )

                    var finalBoard = sanitized.board
                    var nextSide = sanitized.board.sideToMove
                    var detectedMoveUci: String? = state.lastDetectedMoveUci

                    // Auto-detect if a single legal move was just played on the physical board
                    val prevValid = lastValidBoard
                    if (sanitized.isValid && prevValid != null && prevValid.squares != finalBoard.squares) {
                        val played = ChessRules.detectPlayedMove(prevValid, finalBoard.squares)
                        if (played != null) {
                            nextSide = prevValid.sideToMove.opposite()
                            finalBoard = finalBoard.copy(sideToMove = nextSide)
                            detectedMoveUci = played.uci
                        }
                    }

                    val isValidNow = ChessRules.isPositionValidForEngine(finalBoard)
                    if (isValidNow) lastValidBoard = finalBoard

                    val statusMsg = when {
                        isValidNow -> "Position reconnue (${rec.totalPiecesDetected} pièces)"
                        sanitized.warnings.isNotEmpty() -> sanitized.warnings.first()
                        else -> "Ajustez l'angle pour voir tout l'échiquier"
                    }

                    _uiState.update {
                        it.copy(
                            handDetected = false,
                            detectedBoard = finalBoard,
                            isBoardValid = isValidNow,
                            sideToMove = nextSide,
                            warnings = sanitized.warnings,
                            lastDetectedMoveUci = detectedMoveUci,
                            statusMessage = statusMsg
                        )
                    }

                    if (isValidNow) {
                        triggerStockfishAnalysis(finalBoard)
                    }
                }
            }

            bitmap.recycle()
        } catch (_: Exception) {
            // Keep camera pipeline resilient on transient frame errors
        } finally {
            imageProxy.close()
            frameBusy.set(false)
        }
    }

    fun setSideToMove(color: PieceColor) {
        _uiState.update { current ->
            val updatedBoard = current.detectedBoard?.copy(sideToMove = color)
            current.copy(sideToMove = color, detectedBoard = updatedBoard)
        }
        val board = _uiState.value.detectedBoard
        if (board != null && ChessRules.isPositionValidForEngine(board)) {
            lastValidBoard = board
            lastAnalyzedFen = null
            triggerStockfishAnalysis(board)
        }
    }

    fun rotateBoardClockwise() {
        pieceRecognizer?.resetTemporalVotes()
        lastAnalyzedFen = null
        _uiState.update {
            it.copy(
                rotationQuarterTurns = (it.rotationQuarterTurns + 1) % 4,
                manualOverrides = emptyMap()
            )
        }
    }

    fun flipBoard180() {
        pieceRecognizer?.resetTemporalVotes()
        lastAnalyzedFen = null
        _uiState.update {
            it.copy(
                rotationQuarterTurns = (it.rotationQuarterTurns + 2) % 4,
                manualOverrides = emptyMap()
            )
        }
    }

    fun toggleLockPosition() {
        _uiState.update { it.copy(isPositionLocked = !it.isPositionLocked) }
    }

    fun toggleSecondaryMove() {
        _uiState.update { it.copy(showSecondaryMove = !it.showSecondaryMove) }
    }

    fun toggleGridOverlay() {
        _uiState.update { it.copy(showGridOverlay = !it.showGridOverlay) }
    }

    fun toggleManualCalibration() {
        _uiState.update { current ->
            val entering = !current.isManualCalibrationMode
            val defaultCorners = current.boardCorners ?: BoardCorners(
                a8 = Point2D(current.frameWidth * 0.15f, current.frameHeight * 0.25f),
                h8 = Point2D(current.frameWidth * 0.85f, current.frameHeight * 0.25f),
                h1 = Point2D(current.frameWidth * 0.85f, current.frameHeight * 0.75f),
                a1 = Point2D(current.frameWidth * 0.15f, current.frameHeight * 0.75f)
            )
            if (!entering) {
                poseTracker?.setManualCorners(defaultCorners, null)
                pieceRecognizer?.resetTemporalVotes()
            }
            current.copy(
                isManualCalibrationMode = entering,
                boardCorners = defaultCorners,
                rotationQuarterTurns = if (entering) 0 else current.rotationQuarterTurns,
                statusMessage = if (entering) "Glissez les 4 coins sur a8, h8, h1, a1" else "Calibration appliquée"
            )
        }
    }

    fun updateManualCorner(cornerIndex: Int, newPoint: Point2D) {
        _uiState.update { current ->
            val c = current.boardCorners ?: return@update current
            val updated = when (cornerIndex) {
                0 -> c.copy(a8 = newPoint)
                1 -> c.copy(h8 = newPoint)
                2 -> c.copy(h1 = newPoint)
                3 -> c.copy(a1 = newPoint)
                else -> c
            }
            current.copy(boardCorners = updated)
        }
    }

    fun setManualSquarePiece(square: Square, piece: Piece?) {
        _uiState.update { current ->
            val overrides = current.manualOverrides.toMutableMap()
            overrides[square.index] = piece
            val baseBoard = current.detectedBoard ?: BoardState(List(64) { null }, current.sideToMove)
            val edited = baseBoard.withPiece(square, piece)
            val valid = ChessRules.isPositionValidForEngine(edited)
            current.copy(
                manualOverrides = overrides,
                detectedBoard = edited,
                isBoardValid = valid
            )
        }
        val board = _uiState.value.detectedBoard
        if (board != null && ChessRules.isPositionValidForEngine(board)) {
            lastValidBoard = board
            lastAnalyzedFen = null
            triggerStockfishAnalysis(board)
        }
    }

    fun clearManualOverrides() {
        pieceRecognizer?.resetTemporalVotes()
        lastAnalyzedFen = null
        _uiState.update { it.copy(manualOverrides = emptyMap()) }
    }

    private fun triggerStockfishAnalysis(board: BoardState) {
        val fen = board.toFen()
        if (fen == lastAnalyzedFen) return
        lastAnalyzedFen = fen
        analysisJob?.cancel()
        analysisJob = scope.launch {
            _uiState.update { it.copy(isAnalyzing = true) }
            val result = stockfish.analyzePosition(board, moveTimeMs = 350)
            if (result != null) {
                _uiState.update {
                    it.copy(
                        analysis = result,
                        isAnalyzing = false
                    )
                }
            } else {
                _uiState.update { it.copy(isAnalyzing = false) }
            }
        }
    }

    private fun imageProxyToUprightBitmap(imageProxy: ImageProxy): Bitmap {
        val raw = imageProxy.toBitmap()
        val rotation = imageProxy.imageInfo.rotationDegrees
        if (rotation == 0) return raw
        val m = Matrix().apply { postRotate(rotation.toFloat()) }
        val rotated = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, m, true)
        raw.recycle()
        return rotated
    }

    fun release() {
        scope.cancel()
        poseTracker?.close()
        pieceRecognizer?.close()
        stockfish.close()
        ortEnv?.close()
    }
}
