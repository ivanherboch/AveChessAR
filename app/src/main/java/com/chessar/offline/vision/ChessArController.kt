package com.chessar.offline.vision

import ai.onnxruntime.OrtEnvironment
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.net.Uri
import androidx.camera.core.ImageProxy
import com.chessar.offline.chess.BoardState
import com.chessar.offline.chess.ChessMove
import com.chessar.offline.chess.ChessRules
import com.chessar.offline.chess.EngineAnalysis
import com.chessar.offline.chess.FenSanitizer
import com.chessar.offline.chess.Piece
import com.chessar.offline.chess.PieceColor
import com.chessar.offline.chess.PieceType
import com.chessar.offline.chess.Square
import com.chessar.offline.engine.StockfishUciEngine
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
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
    val quarterTurnsFromUpright: Int = 0,
    val isAutoOrientation: Boolean = true,
    val sideToMove: PieceColor = PieceColor.WHITE,
    val isPositionLocked: Boolean = false,
    val isManualCalibrationMode: Boolean = false,
    val showMiniBoard: Boolean = false,
    val showAlternativeMove: Boolean = false,
    val handDetected: Boolean = false,
    val isSimulatedBoard: Boolean = false,
    val simulatedBoard: BoardState = BoardState.startingPosition(),
    val simulatedHistory: List<BoardState> = emptyList(),
    val lastSimulatedMove: ChessMove? = null,
    val selectedVirtualSquare: Square? = null,
    val legalTargetsForSelected: List<Square> = emptyList(),
    val detectedBoard: BoardState? = null,
    val isBoardValid: Boolean = false,
    val warnings: List<String> = emptyList(),
    val manualOverrides: Map<Int, Piece?> = emptyMap(),
    val analysis: EngineAnalysis? = null,
    val isAnalyzing: Boolean = false,
    val detectedHeads: List<DetectedHead> = emptyList(),
    val useFrontCamera: Boolean = false,
    val photoFeedback: String? = null,
    val lastSavedPhotoUri: Uri? = null,
    val photoFlashCounter: Int = 0
)

/**
 * Coordinates the 100% offline real-time pipeline (AveChessAR v2.0):
 * - Thread-safe 60 FPS optical flow + forward-propagated async YOLO11s-pose board tracker
 * - Camera-upright 3D piece recognition + spatial bipartite square assignment + auto-orientation
 * - Playable touch-to-move 3D virtual AR chess on empty physical chessboards
 * - 3D cranium-aware 360° human head tracking + full-scene HD AR photo capture & share
 * - Stockfish 17 native NDK with French SAN notation, continuation preview, and 2nd-best move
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

    @Volatile private var rawTrackedCorners: BoardCorners? = null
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

                _uiState.update { it.copy(statusMessage = "Démarrage de Stockfish 17…") }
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

            // 1. Fast 60 FPS optical flow for ALL human heads
            val flowHeads = heads.trackHeadsWithOpticalFlow(grayMat, nowMs)

            // 2. Fast 60 FPS optical flow for chessboard corners (unless in manual calibration or front selfie cam)
            val stateSnap = _uiState.value
            val flowBoard = if (!stateSnap.isManualCalibrationMode && !isFront) {
                tracker.trackWithOpticalFlow(grayMat, nowSec)
            } else {
                tracker.updatePrevGray(grayMat)
                null
            }

            if (flowBoard != null) {
                rawTrackedCorners = flowBoard.corners
            }
            val orientedFlowCorners = flowBoard?.corners?.let { raw ->
                raw.toCameraUpright().first.rotated(_uiState.value.quarterTurnsFromUpright)
            }

            _uiState.update {
                it.copy(
                    frameWidth = bitmap.width,
                    frameHeight = bitmap.height,
                    boardCorners = if (it.isManualCalibrationMode) it.boardCorners else (orientedFlowCorners ?: it.boardCorners),
                    boardConfidence = flowBoard?.confidence ?: it.boardConfidence,
                    detectedHeads = flowHeads
                )
            }

            // 2b. Full-scene HD AR Photo Capture (runs exhaustive multi-scale SAHI head sweep + 3D chess AR!)
            if (photoCaptureRequested.compareAndSet(true, false)) {
                val photoBmp = bitmap.copy(Bitmap.Config.ARGB_8888, false)
                val snap = _uiState.value
                _uiState.update { it.copy(photoFlashCounter = it.photoFlashCounter + 1) }
                scope.launch(Dispatchers.IO) {
                    val exhaustiveHeads = runCatching {
                        heads.detectAndUpdateTracks(photoBmp, keyframeGray = null, exhaustive = true)
                    }.getOrDefault(emptyList()).ifEmpty { flowHeads.ifEmpty { snap.detectedHeads } }
                    _uiState.update { it.copy(detectedHeads = exhaustiveHeads) }

                    val saved = ArPhotoCompositor.saveFullArPhoto(
                        context = context,
                        cameraBitmap = photoBmp,
                        heads = exhaustiveHeads,
                        boardCorners = if (snap.useFrontCamera) null else snap.boardCorners,
                        analysis = snap.analysis,
                        isSimulatedBoard = snap.isSimulatedBoard,
                        simulatedBoard = snap.simulatedBoard,
                        showAlternativeMove = snap.showAlternativeMove
                    )
                    photoBmp.recycle()
                    val msg = if (saved != null) {
                        "📸 Photo HD enregistrée !"
                    } else {
                        "Impossible d'enregistrer la photo"
                    }
                    _uiState.update {
                        it.copy(
                            photoFeedback = msg,
                            lastSavedPhotoUri = saved?.uri
                        )
                    }
                    delay(4200L)
                    _uiState.update {
                        if (it.photoFeedback == msg) it.copy(photoFeedback = null) else it
                    }
                }
            }

            // 3. Dispatch 360-degree Human Pose + ML Kit Face AI in parallel with forward optical-flow alignment
            if (nowMs - lastHeadAiMs >= 45L && headAiBusy.compareAndSet(false, true)) {
                lastHeadAiMs = nowMs
                val headBmp = bitmap.copy(Bitmap.Config.ARGB_8888, false)
                val headGray = grayMat.clone()
                scope.launch(Dispatchers.Default) {
                    try {
                        val updatedHeads = heads.detectAndUpdateTracks(headBmp, keyframeGray = headGray, exhaustive = false)
                        _uiState.update { it.copy(detectedHeads = updatedHeads) }
                    } catch (_: Exception) {
                    } finally {
                        headBmp.recycle()
                        headGray.release()
                        headAiBusy.set(false)
                    }
                }
            }

            // 4. Dispatch Chess Board + Piece AI asynchronously (~3-4 Hz) on back camera
            if (!isFront) {
                val needBoardAi = !stateSnap.isManualCalibrationMode &&
                    (rawTrackedCorners == null || nowMs - lastPoseAiMs >= 450L)
                val needPieceAi = !stateSnap.isPositionLocked && !stateSnap.isManualCalibrationMode &&
                    (rawTrackedCorners != null || stateSnap.boardCorners != null) &&
                    (nowMs - lastPieceAiMs >= 280L)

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

        var currentRaw = rawTrackedCorners
        if (runBoardAi) {
            lastPoseAiMs = nowMs
            val poseResult = tracker.detectCornersWithAi(bitmap, grayMat, nowSec)
            if (poseResult != null) {
                currentRaw = poseResult.corners
                rawTrackedCorners = currentRaw
                val stateNow = _uiState.value
                // Initialize default orientation from pose model until piece auto-orientation refines it
                val (_, poseTurns) = currentRaw.toCameraUpright()
                val turns = if (stateNow.isAutoOrientation && stateNow.detectedBoard == null) {
                    poseTurns
                } else {
                    stateNow.quarterTurnsFromUpright
                }
                val oriented = currentRaw.toCameraUpright().first.rotated(turns)
                _uiState.update {
                    it.copy(
                        quarterTurnsFromUpright = turns,
                        boardCorners = oriented,
                        boardConfidence = poseResult.confidence
                    )
                }
            }
        }

        val latestState = _uiState.value
        val rawForRec = currentRaw ?: latestState.boardCorners
        if (runPieceAi && rawForRec != null && !latestState.isPositionLocked && !latestState.isManualCalibrationMode) {
            lastPieceAiMs = nowMs
            val versionBeforeRec = turnVersion.get()
            val manualTurns = if (latestState.isAutoOrientation) null else latestState.quarterTurnsFromUpright
            val rec = recognizer.recognize(bitmap, rawForRec, manualQuarterTurnsOverride = manualTurns)

            val resolvedTurns = rec.autoQuarterTurnsFromUpright
            val orientedCorners = rawForRec.toCameraUpright().first.rotated(resolvedTurns)

            if (rec.handDetected) {
                _uiState.update {
                    it.copy(
                        quarterTurnsFromUpright = resolvedTurns,
                        boardCorners = orientedCorners,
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
                            quarterTurnsFromUpright = resolvedTurns,
                            boardCorners = orientedCorners,
                            handDetected = false,
                            isSimulatedBoard = true,
                            simulatedBoard = simBoard,
                            detectedBoard = simBoard,
                            isBoardValid = true,
                            warnings = emptyList(),
                            statusMessage = "Touchez une pièce en AR pour jouer"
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
                            quarterTurnsFromUpright = resolvedTurns,
                            boardCorners = orientedCorners,
                            handDetected = false,
                            isSimulatedBoard = false,
                            selectedVirtualSquare = null,
                            legalTargetsForSelected = emptyList(),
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

    /**
     * Interactive Touch-to-Play on the live 3D AR empty chessboard:
     * - Tap one of your virtual pieces -> highlights it + shows all its legal target squares in AR.
     * - Tap a highlighted legal target square -> plays your move in 3D AR and asks Stockfish for the reply!
     */
    fun onVirtualSquareTap(tappedSquare: Square) {
        val current = _uiState.value
        if (!current.isSimulatedBoard || current.isManualCalibrationMode) return
        val board = current.simulatedBoard
        val legalMoves = ChessRules.generateLegalMoves(board)

        val selected = current.selectedVirtualSquare
        if (selected != null) {
            // Check if tappedSquare is a legal destination for the selected piece
            val matchingMove = legalMoves.firstOrNull { move ->
                move.from == selected && move.to == tappedSquare &&
                    (move.promotion == null || move.promotion == PieceType.QUEEN)
            }
            if (matchingMove != null) {
                applySimulatedMove(matchingMove)
                return
            }
        }

        // Otherwise check if user tapped one of the active side's pieces
        val pieceAtTap = board[tappedSquare]
        if (pieceAtTap != null && pieceAtTap.color == board.sideToMove) {
            val targets = legalMoves.filter { it.from == tappedSquare }.map { it.to }.distinct()
            _uiState.update {
                it.copy(
                    selectedVirtualSquare = tappedSquare,
                    legalTargetsForSelected = targets,
                    statusMessage = "${pieceAtTap.unicodeSymbol} ${tappedSquare.algebraic.uppercase()} sélectionné (${targets.size} coups)"
                )
            }
        } else {
            _uiState.update {
                it.copy(
                    selectedVirtualSquare = null,
                    legalTargetsForSelected = emptyList()
                )
            }
        }
    }

    /** Plays Stockfish's recommended move on the virtual AR board. */
    fun playSimulatedBestMove() {
        val current = _uiState.value
        val move = current.analysis?.bestMove?.move ?: return
        if (!current.isSimulatedBoard) return
        applySimulatedMove(move)
    }

    private fun applySimulatedMove(move: ChessMove) {
        val current = _uiState.value
        val newVersion = turnVersion.incrementAndGet()
        lastAnalyzedFen = null
        analysisJob?.cancel()
        stockfish.requestStop()

        val san = ChessRules.formatFrenchSan(current.simulatedBoard, move)
        val nextBoard = ChessRules.applyMove(current.simulatedBoard, move)
        val updatedHistory = (current.simulatedHistory + current.simulatedBoard).takeLast(30)

        _uiState.update {
            it.copy(
                simulatedBoard = nextBoard,
                simulatedHistory = updatedHistory,
                detectedBoard = nextBoard,
                sideToMove = nextBoard.sideToMove,
                lastSimulatedMove = move,
                selectedVirtualSquare = null,
                legalTargetsForSelected = emptyList(),
                analysis = null,
                isAnalyzing = true,
                statusMessage = "Coup $san joué en AR !"
            )
        }
        triggerStockfishAnalysis(nextBoard, newVersion)
    }

    fun undoSimulatedMove() {
        val current = _uiState.value
        if (!current.isSimulatedBoard || current.simulatedHistory.isEmpty()) return

        val newVersion = turnVersion.incrementAndGet()
        lastAnalyzedFen = null
        analysisJob?.cancel()
        stockfish.requestStop()

        val prevBoard = current.simulatedHistory.last()
        val remaining = current.simulatedHistory.dropLast(1)
        _uiState.update {
            it.copy(
                simulatedBoard = prevBoard,
                simulatedHistory = remaining,
                detectedBoard = prevBoard,
                sideToMove = prevBoard.sideToMove,
                lastSimulatedMove = null,
                selectedVirtualSquare = null,
                legalTargetsForSelected = emptyList(),
                analysis = null,
                isAnalyzing = true,
                statusMessage = "Coup annulé"
            )
        }
        triggerStockfishAnalysis(prevBoard, newVersion)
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
                simulatedHistory = emptyList(),
                detectedBoard = start,
                sideToMove = PieceColor.WHITE,
                lastSimulatedMove = null,
                selectedVirtualSquare = null,
                legalTargetsForSelected = emptyList(),
                analysis = null,
                isAnalyzing = true,
                statusMessage = "Nouvelle partie AR — touchez une pièce !"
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
                selectedVirtualSquare = null,
                legalTargetsForSelected = emptyList(),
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
        lastAnalyzedFen = null
        lastValidBoard = null
        _uiState.update { current ->
            val nextTurns = (current.quarterTurnsFromUpright + 1) % 4
            val baseRaw = rawTrackedCorners ?: current.boardCorners
            val rotatedCorners = baseRaw?.toCameraUpright()?.first?.rotated(nextTurns) ?: current.boardCorners
            current.copy(
                quarterTurnsFromUpright = nextTurns,
                isAutoOrientation = false,
                boardCorners = rotatedCorners,
                manualOverrides = emptyMap(),
                selectedVirtualSquare = null,
                legalTargetsForSelected = emptyList(),
                analysis = null,
                statusMessage = "Plateau pivoté (${nextTurns * 90}°)"
            )
        }
    }

    fun toggleAlternativeMove() {
        _uiState.update { it.copy(showAlternativeMove = !it.showAlternativeMove) }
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
                rawTrackedCorners = defaultCorners
                val (_, manualTurns) = defaultCorners.toCameraUpright()
                poseTracker?.setManualCorners(defaultCorners, null)
                pieceRecognizer?.resetTemporalVotes(clearOrientationLock = true)
                lastAnalyzedFen = null
                current.copy(
                    isManualCalibrationMode = false,
                    boardCorners = defaultCorners,
                    quarterTurnsFromUpright = manualTurns,
                    isAutoOrientation = false,
                    statusMessage = "Coins validés"
                )
            } else {
                current.copy(
                    isManualCalibrationMode = true,
                    boardCorners = defaultCorners,
                    selectedVirtualSquare = null,
                    legalTargetsForSelected = emptyList(),
                    statusMessage = "Placez les 4 coins (a8, h8, h1, a1)"
                )
            }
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
        pieceRecognizer?.resetTemporalVotes(clearOrientationLock = true)
        lastAnalyzedFen = null
        emptyBoardStreak = 0
        _uiState.update {
            it.copy(
                manualOverrides = emptyMap(),
                isAutoOrientation = true,
                analysis = null,
                statusMessage = "Orientation auto réactivée"
            )
        }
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
                            "Touchez une pièce en AR pour jouer"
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
