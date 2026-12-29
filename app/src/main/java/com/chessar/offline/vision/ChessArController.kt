package com.chessar.offline.vision

import ai.onnxruntime.OrtEnvironment
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import androidx.camera.core.ImageProxy
import com.chessar.offline.chess.BoardState
import com.chessar.offline.chess.ChessMove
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
    val isSimulatedBoard: Boolean = false,
    val simulatedBoard: BoardState = BoardState.startingPosition(),
    val lastSimulatedMove: ChessMove? = null,
    val detectedBoard: BoardState? = null,
    val isBoardValid: Boolean = false,
    val warnings: List<String> = emptyList(),
    val manualOverrides: Map<Int, Piece?> = emptyMap(),
    val analysis: EngineAnalysis? = null,
    val isAnalyzing: Boolean = false,
    val detectedHeads: List<DetectedHead> = emptyList(),
    val useFrontCamera: Boolean = false,
    val photoFeedback: String? = null,
    val photoFlashCounter: Int = 0
)

/**
 * Coordinates the 100% offline real-time pipeline with decoupled async workers:
 * - Fast path (every camera frame, 30-60 FPS): OpenCV Lucas-Kanade optical flow for BOTH board & all human heads.
 * - Head AI worker (parallel coroutine, ~20 Hz): Hybrid ML Kit Face + YOLO11n-pose FP32 for 360-degree head tracking.
 * - Chess AI worker (parallel coroutine, ~3-4 Hz): FP16 YOLO11-pose board + YOLO11m pieces + empty-board AR simulation.
 * - Stockfish 17 native NDK worker: race-free White <-> Black move computation.
 * - Instant AR Photo Capture with red hats saved directly to the Gallery.
 */
class ChessArController(private val context: Context) {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val _uiState = MutableStateFlow(ChessArUiState())
    val uiState: StateFlow<ChessArUiState> = _uiState.asStateFlow()

    private var ortEnv: OrtEnvironment? = null
    private var poseTracker: BoardPoseTracker? = null
    private var pieceRecognizer: PieceRecognizer? = null
    private var headDetector: HumanHeadDetector? = null
    private val stockfish = StockfishUciEngine()

    private val frameBusy = AtomicBoolean(false)
    private val headAiBusy = AtomicBoolean(false)
    private val chessAiBusy = AtomicBoolean(false)
    private val photoCaptureRequested = AtomicBoolean(false)
    private val turnVersion = AtomicLong(0L)

    @Volatile private var lastPoseAiMs = 0L
    @Volatile private var lastPieceAiMs = 0L
    @Volatile private var lastHeadAiMs = 0L
    private var lastAnalyzedFen: String? = null
    private var analysisJob: Job? = null
    private var lastValidBoard: BoardState? = null
    private var pendingPlayedMoveUci: String? = null
    private var emptyBoardStreak = 0

    fun initialize() {
        scope.launch(Dispatchers.IO) {
            try {
                OpenCVLoader.initLocal()
                _uiState.update { it.copy(statusMessage = "Chargement de l'IA…") }
                val env = OrtEnvironment.getEnvironment()
                ortEnv = env
                poseTracker = BoardPoseTracker(context, env)
                pieceRecognizer = PieceRecognizer(context, env)
                headDetector = HumanHeadDetector(context, env)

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

    /**
     * Ultra-fast camera frame handler (stays at 30-60 FPS!):
     * Runs only lightweight optical flow synchronously; dispatches heavy ONNX models to parallel coroutines.
     */
    fun processCameraFrame(imageProxy: ImageProxy) {
        if (!_uiState.value.isReady || !frameBusy.compareAndSet(false, true)) {
            imageProxy.close()
            return
        }

        try {
            val isFront = _uiState.value.useFrontCamera
            val bitmap = imageProxyToUprightBitmap(imageProxy, mirrorHorizontal = isFront)
            val nowMs = System.currentTimeMillis()
            val nowSec = nowMs / 1000.0
            val tracker = poseTracker
            val heads = headDetector

            if (tracker == null || heads == null) {
                bitmap.recycle()
                return
            }

            val grayMat = tracker.bitmapToGrayMat(bitmap)

            // 1. Fast 60 FPS optical flow for ALL human heads (never blocked by chess AI!)
            val flowHeads = heads.trackHeadsWithOpticalFlow(grayMat, nowMs)

            // 1b. If user tapped the Photo button, composite this exact frame + all red hats & save to Gallery!
            if (photoCaptureRequested.compareAndSet(true, false)) {
                val photoBmp = bitmap.copy(Bitmap.Config.ARGB_8888, false)
                val snapshotHeads = flowHeads.ifEmpty { _uiState.value.detectedHeads }
                _uiState.update { it.copy(photoFlashCounter = it.photoFlashCounter + 1) }
                scope.launch(Dispatchers.IO) {
                    val savedName = ArPhotoCompositor.savePhotoWithHats(context, photoBmp, snapshotHeads)
                    photoBmp.recycle()
                    val msg = if (savedName != null) {
                        "📸 Photo enregistrée dans la galerie !"
                    } else {
                        "Impossible d'enregistrer la photo"
                    }
                    _uiState.update { it.copy(photoFeedback = msg) }
                    kotlinx.coroutines.delay(2400L)
                    _uiState.update { if (it.photoFeedback == msg) it.copy(photoFeedback = null) else it }
                }
            }

            // 2. Fast 60 FPS optical flow for chessboard corners (unless in manual calibration)
            val stateSnap = _uiState.value
            val flowBoard = if (!stateSnap.isManualCalibrationMode) {
                tracker.trackWithOpticalFlow(grayMat, nowSec)
            } else {
                tracker.updatePrevGray(grayMat)
                null
            }

            val effectiveFlowCorners = flowBoard?.corners?.rotated(stateSnap.rotationQuarterTurns)
            _uiState.update {
                it.copy(
                    frameWidth = bitmap.width,
                    frameHeight = bitmap.height,
                    boardCorners = effectiveFlowCorners ?: it.boardCorners,
                    boardConfidence = flowBoard?.confidence ?: it.boardConfidence,
                    detectedHeads = flowHeads
                )
            }

            // 3. Dispatch 360-degree Human Pose AI (~18-25 Hz) in parallel without blocking camera loop
            if (nowMs - lastHeadAiMs >= 45L && headAiBusy.compareAndSet(false, true)) {
                lastHeadAiMs = nowMs
                val headBmp = bitmap.copy(Bitmap.Config.ARGB_8888, false)
                scope.launch(Dispatchers.Default) {
                    try {
                        val updatedHeads = heads.detectAndUpdateTracks(headBmp, System.currentTimeMillis())
                        _uiState.update { it.copy(detectedHeads = updatedHeads) }
                    } catch (_: Exception) {
                    } finally {
                        headBmp.recycle()
                        headAiBusy.set(false)
                    }
                }
            }

            // 4. Dispatch Chess Board + Piece AI asynchronously (~3-4 Hz) without blocking hats!
            val needBoardAi = !stateSnap.isManualCalibrationMode &&
                (stateSnap.boardCorners == null || nowMs - lastPoseAiMs >= 450L)
            val needPieceAi = !stateSnap.isPositionLocked && !stateSnap.isManualCalibrationMode &&
                (stateSnap.boardCorners != null) && (nowMs - lastPieceAiMs >= 280L)

            if ((needBoardAi || needPieceAi) && chessAiBusy.compareAndSet(false, true)) {
                val chessBmp = bitmap.copy(Bitmap.Config.ARGB_8888, false)
                val chessGray = grayMat.clone()
                scope.launch(Dispatchers.Default) {
                    try {
                        runChessAiPass(chessBmp, chessGray, needBoardAi, needPieceAi)
                    } catch (_: Exception) {
                    } finally {
                        chessBmp.recycle()
                        chessGray.release()
                        chessAiBusy.set(false)
                    }
                }
            }

            grayMat.release()
            bitmap.recycle()
        } catch (_: Exception) {
        } finally {
            imageProxy.close()
            frameBusy.set(false)
        }
    }

    private fun runChessAiPass(
        bitmap: Bitmap,
        grayMat: org.opencv.core.Mat,
        runBoardAi: Boolean,
        runPieceAi: Boolean
    ) {
        val tracker = poseTracker ?: return
        val recognizer = pieceRecognizer ?: return
        val nowMs = System.currentTimeMillis()
        val nowSec = nowMs / 1000.0

        var effectiveCorners = _uiState.value.boardCorners
        if (runBoardAi) {
            lastPoseAiMs = nowMs
            val poseResult = tracker.detectCornersWithAi(bitmap, grayMat, nowSec)
            if (poseResult != null) {
                tracker.updatePrevGray(grayMat)
                effectiveCorners = poseResult.corners.rotated(_uiState.value.rotationQuarterTurns)
                _uiState.update {
                    it.copy(
                        boardCorners = effectiveCorners,
                        boardConfidence = poseResult.confidence
                    )
                }
            }
        }

        val latestState = _uiState.value
        if (runPieceAi && effectiveCorners != null && !latestState.isPositionLocked && !latestState.isManualCalibrationMode) {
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
            } else if (rec.isBoardEmpty && latestState.manualOverrides.isEmpty()) {
                emptyBoardStreak++
                if (emptyBoardStreak >= 2 && versionBeforeRec == turnVersion.get()) {
                    val fresh = _uiState.value
                    val simBoard = fresh.simulatedBoard.copy(sideToMove = fresh.sideToMove)
                    _uiState.update {
                        it.copy(
                            handDetected = false,
                            isSimulatedBoard = true,
                            simulatedBoard = simBoard,
                            detectedBoard = simBoard,
                            isBoardValid = true,
                            warnings = emptyList(),
                            statusMessage = "Échiquier vide — Pièces AR simulées"
                        )
                    }
                    triggerStockfishAnalysis(simBoard, versionBeforeRec)
                }
            } else {
                emptyBoardStreak = 0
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

                val prevValid = lastValidBoard
                if (!freshState.isSimulatedBoard && sanitized.isValid && prevValid != null &&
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

                if (versionBeforeRec == turnVersion.get()) {
                    _uiState.update {
                        it.copy(
                            handDetected = false,
                            isSimulatedBoard = false,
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
    }

    fun playSimulatedBestMove() {
        val current = _uiState.value
        val move = current.analysis?.bestMove?.move ?: return
        if (!current.isSimulatedBoard) return

        val newVersion = turnVersion.incrementAndGet()
        lastAnalyzedFen = null
        analysisJob?.cancel()
        stockfish.requestStop()

        val nextBoard = ChessRules.applyMove(current.simulatedBoard, move)
        _uiState.update {
            it.copy(
                simulatedBoard = nextBoard,
                detectedBoard = nextBoard,
                sideToMove = nextBoard.sideToMove,
                lastSimulatedMove = move,
                analysis = null,
                isAnalyzing = true,
                statusMessage = "Coup ${move.readableArrow} joué en AR !"
            )
        }
        triggerStockfishAnalysis(nextBoard, newVersion)
    }

    fun resetSimulatedBoard() {
        val newVersion = turnVersion.incrementAndGet()
        lastAnalyzedFen = null
        analysisJob?.cancel()
        stockfish.requestStop()

        val start = BoardState.startingPosition()
        _uiState.update {
            it.copy(
                simulatedBoard = start,
                detectedBoard = start,
                sideToMove = PieceColor.WHITE,
                lastSimulatedMove = null,
                analysis = null,
                isAnalyzing = true,
                statusMessage = "Nouvelle partie AR simulée"
            )
        }
        triggerStockfishAnalysis(start, newVersion)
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
            val baseBoard = if (current.isSimulatedBoard) current.simulatedBoard else current.detectedBoard
            val updatedBoard = baseBoard?.copy(sideToMove = color)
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
                simulatedBoard = if (current.isSimulatedBoard && updatedBoard != null) updatedBoard else current.simulatedBoard,
                detectedBoard = updatedBoard,
                isBoardValid = validForNewSide,
                analysis = null,
                isAnalyzing = validForNewSide,
                statusMessage = msg
            )
        }

        val validBoard = boardToAnalyze
        if (validBoard != null) {
            if (!_uiState.value.isSimulatedBoard) lastValidBoard = validBoard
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
                isSimulatedBoard = false,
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
        emptyBoardStreak = 0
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
            if (expectedTurnVersion != turnVersion.get()) return@launch
            val sideLabel = if (board.sideToMove == PieceColor.WHITE) "Blancs" else "Noirs"
            if (result != null && result.sideToMove == _uiState.value.sideToMove) {
                _uiState.update {
                    it.copy(
                        analysis = result,
                        isAnalyzing = false,
                        statusMessage = if (it.isSimulatedBoard) {
                            "Échiquier vide — Pièces AR simulées"
                        } else {
                            "Coup conseillé pour les $sideLabel"
                        }
                    )
                }
            } else {
                _uiState.update { it.copy(isAnalyzing = false) }
            }
        }
    }

    fun capturePhoto() {
        photoCaptureRequested.set(true)
    }

    fun toggleCameraLens() {
        headDetector?.resetTracks()
        _uiState.update {
            it.copy(
                useFrontCamera = !it.useFrontCamera,
                detectedHeads = emptyList()
            )
        }
    }

    private fun imageProxyToUprightBitmap(imageProxy: ImageProxy, mirrorHorizontal: Boolean): Bitmap {
        val raw = imageProxy.toBitmap()
        val rotation = imageProxy.imageInfo.rotationDegrees
        if (rotation == 0 && !mirrorHorizontal) return raw
        val m = Matrix()
        if (rotation != 0) m.postRotate(rotation.toFloat())
        if (mirrorHorizontal) m.postScale(-1f, 1f)
        val transformed = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, m, true)
        raw.recycle()
        return transformed
    }

    fun release() {
        scope.cancel()
        poseTracker?.close()
        pieceRecognizer?.close()
        headDetector?.close()
        stockfish.close()
        ortEnv?.close()
    }
}
