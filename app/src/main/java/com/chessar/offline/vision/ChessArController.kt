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
import java.util.concurrent.atomic.AtomicLong

data class ChessArUiState(
    val isReady: Boolean = false,
    val statusMessage: String = "Démarrage hors-ligne…",
    val frameWidth: Int = 1,
    val frameHeight: Int = 1,
    val boardCorners: BoardCorners? = null,
    val boardConfidence: Float = 0f,
    val rotationQuarterTurns: Int = 0,
    val sideToMove: PieceColor = PieceColor.WHITE,
    val isPositionLocked: Boolean = false,
    val isManualCalibrationMode: Boolean = false,
    val showMiniBoard: Boolean = false,
    val handDetected: Boolean = false,
    val detectedBoard: BoardState? = null,
    val isBoardValid: Boolean = false,
    val warnings: List<String> = emptyList(),
    val manualOverrides: Map<Int, Piece?> = emptyMap(),
    val analysis: EngineAnalysis? = null,
    val isAnalyzing: Boolean = false
)

/**
 * Coordinates the 100% offline real-time pipeline with race-free White/Black turn switching.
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
    private val turnVersion = AtomicLong(0L)
    private var lastPoseAiMs = 0L
    private var lastPieceAiMs = 0L
    private var lastAnalyzedFen: String? = null
    private var analysisJob: Job? = null
    private var lastValidBoard: BoardState? = null
    private var pendingPlayedMoveUci: String? = null

    fun initialize() {
        scope.launch(Dispatchers.IO) {
            try {
                OpenCVLoader.initLocal()
                _uiState.update { it.copy(statusMessage = "Chargement de l'IA…") }
                val env = OrtEnvironment.getEnvironment()
                ortEnv = env
                poseTracker = BoardPoseTracker(context, env)
                pieceRecognizer = PieceRecognizer(context, env)

                _uiState.update { it.copy(statusMessage = "Démarrage de Stockfish…") }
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
                            "Filmez tout l'échiquier"
                        } else {
                            "Erreur de démarrage Stockfish"
                        }
                    )
                }
            } catch (e: Exception) {
                _uiState.update {
                    it.copy(isReady = false, statusMessage = "Erreur : ${e.message}")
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
            val startState = _uiState.value

            val grayMat = tracker.bitmapToGrayMat(bitmap)

            // 1. Track board corners (AI keyframes + 60 FPS Lucas-Kanade optical flow)
            var poseResult: PoseDetectionResult? = null
            if (startState.isManualCalibrationMode) {
                poseResult = startState.boardCorners?.let { PoseDetectionResult(it, 1f, fromOpticalFlow = false) }
                tracker.updatePrevGray(grayMat)
            } else {
                val shouldRunPoseAi = startState.boardCorners == null || (nowMs - lastPoseAiMs >= 450L)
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

            val currentRotation = _uiState.value.rotationQuarterTurns
            val effectiveCorners = poseResult?.corners?.rotated(currentRotation)
            _uiState.update {
                it.copy(
                    frameWidth = bitmap.width,
                    frameHeight = bitmap.height,
                    boardCorners = effectiveCorners ?: it.boardCorners,
                    boardConfidence = poseResult?.confidence ?: it.boardConfidence
                )
            }

            // 2. Recognize pieces every 280ms when unlocked
            val latestState = _uiState.value
            if (effectiveCorners != null && !latestState.isPositionLocked && !latestState.isManualCalibrationMode &&
                (nowMs - lastPieceAiMs >= 280L)
            ) {
                lastPieceAiMs = nowMs
                val versionBeforeRec = turnVersion.get()
                val rec = recognizer.recognize(bitmap, effectiveCorners)

                if (rec.handDetected) {
                    _uiState.update {
                        it.copy(
                            handDetected = true,
                            statusMessage = "Main détectée…"
                        )
                    }
                } else {
                    // Always read the freshest sideToMove so a tap during inference is NEVER overwritten
                    val freshState = _uiState.value
                    val activeSide = freshState.sideToMove

                    val sanitized = FenSanitizer.sanitize(
                        squareCandidates = rec.squareCandidates,
                        preferredSideToMove = activeSide,
                        manualOverrides = freshState.manualOverrides,
                        allowAutoTurnSwitch = false
                    )

                    var finalBoard = sanitized.board
                    var nextSide = activeSide

                    // Auto-flip turn only if the same legal physical move is confirmed on 2 consecutive frames
                    val prevValid = lastValidBoard
                    if (sanitized.isValid && prevValid != null &&
                        prevValid.sideToMove == activeSide &&
                        prevValid.squares != finalBoard.squares &&
                        versionBeforeRec == turnVersion.get()
                    ) {
                        val played = ChessRules.detectPlayedMove(prevValid, finalBoard.squares)
                        if (played != null) {
                            if (pendingPlayedMoveUci == played.uci) {
                                nextSide = activeSide.opposite()
                                finalBoard = finalBoard.copy(sideToMove = nextSide)
                                pendingPlayedMoveUci = null
                            } else {
                                pendingPlayedMoveUci = played.uci
                            }
                        } else {
                            pendingPlayedMoveUci = null
                        }
                    } else {
                        pendingPlayedMoveUci = null
                    }

                    val isValidNow = ChessRules.isPositionValidForEngine(finalBoard)
                    if (isValidNow) lastValidBoard = finalBoard

                    val sideLabel = if (nextSide == PieceColor.WHITE) "Blancs" else "Noirs"
                    val statusMsg = when {
                        isValidNow -> "Coup conseillé pour les $sideLabel"
                        sanitized.warnings.isNotEmpty() -> sanitized.warnings.first()
                        else -> "Filmez tout l'échiquier"
                    }

                    // Only commit sideToMove change if user didn't tap the turn switcher concurrently
                    if (versionBeforeRec == turnVersion.get()) {
                        _uiState.update {
                            it.copy(
                                handDetected = false,
                                detectedBoard = finalBoard,
                                isBoardValid = isValidNow,
                                sideToMove = nextSide,
                                warnings = sanitized.warnings,
                                statusMessage = statusMsg
                            )
                        }
                        if (isValidNow) {
                            triggerStockfishAnalysis(finalBoard, versionBeforeRec)
                        }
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
        val newVersion = turnVersion.incrementAndGet()
        pendingPlayedMoveUci = null
        lastAnalyzedFen = null
        analysisJob?.cancel()
        stockfish.requestStop()

        val sideLabel = if (color == PieceColor.WHITE) "Blancs" else "Noirs"
        var boardToAnalyze: BoardState? = null

        _uiState.update { current ->
            val updatedBoard = current.detectedBoard?.copy(sideToMove = color)
            val validForNewSide = updatedBoard != null && ChessRules.isPositionValidForEngine(updatedBoard)
            if (validForNewSide) {
                boardToAnalyze = updatedBoard
            }
            val msg = when {
                updatedBoard == null -> "Trait aux $sideLabel — filmez l'échiquier"
                validForNewSide -> "Calcul pour les $sideLabel…"
                ChessRules.isInCheck(updatedBoard, color.opposite()) -> {
                    val opp = if (color == PieceColor.WHITE) "noir" else "blanc"
                    "Impossible : le Roi $opp est en échec"
                }
                else -> "Position incomplète — filmez tout l'échiquier"
            }
            current.copy(
                sideToMove = color,
                detectedBoard = updatedBoard,
                isBoardValid = validForNewSide,
                analysis = null,
                isAnalyzing = validForNewSide,
                statusMessage = msg
            )
        }

        val validBoard = boardToAnalyze
        if (validBoard != null) {
            lastValidBoard = validBoard
            triggerStockfishAnalysis(validBoard, newVersion)
        }
    }

    fun rotateBoardClockwise() {
        pieceRecognizer?.resetTemporalVotes()
        lastAnalyzedFen = null
        lastValidBoard = null
        _uiState.update {
            it.copy(
                rotationQuarterTurns = (it.rotationQuarterTurns + 1) % 4,
                manualOverrides = emptyMap(),
                analysis = null
            )
        }
    }

    fun toggleMiniBoard() {
        _uiState.update { it.copy(showMiniBoard = !it.showMiniBoard) }
    }

    fun toggleLockPosition() {
        _uiState.update { it.copy(isPositionLocked = !it.isPositionLocked) }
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
                lastAnalyzedFen = null
            }
            current.copy(
                isManualCalibrationMode = entering,
                boardCorners = defaultCorners,
                rotationQuarterTurns = if (entering) 0 else current.rotationQuarterTurns,
                statusMessage = if (entering) "Placez les 4 coins sur l'échiquier" else "Coins validés"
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
        val currentVersion = turnVersion.get()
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
            triggerStockfishAnalysis(board, currentVersion)
        }
    }

    fun clearManualOverrides() {
        pieceRecognizer?.resetTemporalVotes()
        lastAnalyzedFen = null
        _uiState.update { it.copy(manualOverrides = emptyMap(), analysis = null) }
    }

    private fun triggerStockfishAnalysis(board: BoardState, expectedTurnVersion: Long) {
        val fen = board.toFen()
        if (fen == lastAnalyzedFen) return
        lastAnalyzedFen = fen
        analysisJob?.cancel()
        stockfish.requestStop()
        analysisJob = scope.launch {
            _uiState.update { it.copy(isAnalyzing = true) }
            val result = stockfish.analyzePosition(board, moveTimeMs = 350)
            // Guard against stale results if the user switched White <-> Black while Stockfish was running
            if (expectedTurnVersion != turnVersion.get()) return@launch
            val sideLabel = if (board.sideToMove == PieceColor.WHITE) "Blancs" else "Noirs"
            if (result != null && result.sideToMove == _uiState.value.sideToMove) {
                _uiState.update {
                    it.copy(
                        analysis = result,
                        isAnalyzing = false,
                        statusMessage = "Coup conseillé pour les $sideLabel"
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
