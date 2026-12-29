package com.chessar.offline

import com.chessar.offline.chess.BoardState
import com.chessar.offline.chess.ChessMove
import com.chessar.offline.chess.ChessRules
import com.chessar.offline.chess.FenSanitizer
import com.chessar.offline.chess.Piece
import com.chessar.offline.chess.PieceColor
import com.chessar.offline.chess.PieceType
import com.chessar.offline.chess.Square
import com.chessar.offline.chess.SquareCandidate
import com.chessar.offline.engine.ProcessUciTransport
import com.chessar.offline.engine.StockfishUciEngine
import com.chessar.offline.vision.BoardCorners
import com.chessar.offline.vision.BoardProjection
import com.chessar.offline.vision.Point2D
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs

class ChessArPipelineTest {

    @Test
    fun startingPositionHas20LegalMovesAndDetectsE2E4() {
        val start = BoardState.startingPosition()
        assertTrue(ChessRules.isPositionValidForEngine(start))
        val legal = ChessRules.generateLegalMoves(start)
        assertEquals(20, legal.size)

        val e2e4 = ChessMove.fromUci("e2e4")!!
        val after = ChessRules.applyMove(start, e2e4)
        val detected = ChessRules.detectPlayedMove(start, after.squares)
        assertEquals("e2e4", detected?.uci)
    }

    @Test
    fun fenSanitizerRepairsDuplicateKingAndRank8PawnAndPreservesUserBlackTurn() {
        val cands = MutableList<List<SquareCandidate>>(64) { emptyList() }
        // White King on e1 (0.95) and duplicate White King on d1 (0.60, 2nd choice Queen 0.55)
        cands[Square.fromAlgebraic("e1")!!.index] = listOf(
            SquareCandidate(Piece(PieceColor.WHITE, PieceType.KING), 0.95f)
        )
        cands[Square.fromAlgebraic("d1")!!.index] = listOf(
            SquareCandidate(Piece(PieceColor.WHITE, PieceType.KING), 0.60f),
            SquareCandidate(Piece(PieceColor.WHITE, PieceType.QUEEN), 0.55f)
        )
        // Black King on e8 (0.92), no checks
        cands[Square.fromAlgebraic("e8")!!.index] = listOf(
            SquareCandidate(Piece(PieceColor.BLACK, PieceType.KING), 0.92f)
        )
        // Illegal White Pawn on a8 (rank 8) -> should be reclassified to non-pawn
        cands[Square.fromAlgebraic("a8")!!.index] = listOf(
            SquareCandidate(Piece(PieceColor.WHITE, PieceType.PAWN), 0.70f),
            SquareCandidate(Piece(PieceColor.WHITE, PieceType.ROOK), 0.45f)
        )

        val result = FenSanitizer.sanitize(
            cands,
            preferredSideToMove = PieceColor.BLACK,
            allowAutoTurnSwitch = false
        )
        assertTrue("Sanitized board should be valid for Stockfish with Black to move", result.isValid)
        assertEquals(PieceColor.BLACK, result.board.sideToMove)
        assertTrue("FEN must specify ' b ' for Black to move", result.board.toFen().contains(" b "))
        assertEquals(Piece(PieceColor.WHITE, PieceType.QUEEN), result.board[Square.fromAlgebraic("d1")!!])
        assertEquals(Piece(PieceColor.WHITE, PieceType.ROOK), result.board[Square.fromAlgebraic("a8")!!])
    }

    @Test
    fun fenSanitizerDoesNotSilentlyRevertBlackSelectionWhenWhiteKingInCheck() {
        val cands = MutableList<List<SquareCandidate>>(64) { emptyList() }
        cands[Square.fromAlgebraic("e1")!!.index] = listOf(
            SquareCandidate(Piece(PieceColor.WHITE, PieceType.KING), 0.95f)
        )
        cands[Square.fromAlgebraic("e8")!!.index] = listOf(
            SquareCandidate(Piece(PieceColor.BLACK, PieceType.KING), 0.95f)
        )
        // Black Rook attacking White King on e1 -> White King is in check
        cands[Square.fromAlgebraic("e4")!!.index] = listOf(
            SquareCandidate(Piece(PieceColor.BLACK, PieceType.ROOK), 0.90f)
        )

        val result = FenSanitizer.sanitize(
            cands,
            preferredSideToMove = PieceColor.BLACK,
            allowAutoTurnSwitch = false
        )
        assertEquals(PieceColor.BLACK, result.board.sideToMove)
        assertFalse("Position cannot be analyzed as Black-to-move while White King is in check", result.isValid)
        assertTrue(result.warnings.any { it.contains("Roi blanc en échec") })
    }

    @Test
    fun boardProjectionMapsCornersAccuratelyAndLifts3DArrowUpward() {
        val corners = BoardCorners(
            a8 = Point2D(220f, 300f),
            h8 = Point2D(860f, 300f),
            h1 = Point2D(980f, 920f),
            a1 = Point2D(100f, 920f)
        )
        val proj = BoardProjection.fromCorners(corners, 1080, 1920)
        assertNotNull(proj)
        proj!!

        val pA8 = proj.projectFlat(0f, 0f)
        val pH1 = proj.projectFlat(8f, 8f)
        assertTrue(abs(pA8.x - 220f) < 0.5f && abs(pA8.y - 300f) < 0.5f)
        assertTrue(abs(pH1.x - 980f) < 0.5f && abs(pH1.y - 920f) < 0.5f)

        val flatCenter = proj.projectFlat(4f, 4f)
        val elevatedCenter = proj.project3D(4f, 4f, 1.5f)
        assertTrue(
            "3D elevated point should project higher on screen (smaller Y) than flat board center",
            elevatedCenter.y < flatCenter.y - 10f
        )
    }

    @Test
    fun stockfishSolvesWhiteAndBlackToMovePositionsCorrectly() = runBlocking {
        val hostStockfish = File("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/eb483ca3-f63b-42f3-a234-1a8127dbdff9/scratch/Stockfish/src/stockfish")
        if (!hostStockfish.exists()) return@runBlocking

        val engine = StockfishUciEngine(ProcessUciTransport(hostStockfish.absolutePath, hostStockfish.parentFile))
        assertTrue(engine.initialize(threads = 1, hashMb = 16, multiPv = 2))
        try {
            // 1. White-to-move mate in 1
            val whiteMate = BoardState.fromFen("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1")!!
            val wRes = engine.analyzePosition(whiteMate, moveTimeMs = 250)
            assertNotNull(wRes)
            assertEquals(PieceColor.WHITE, wRes!!.sideToMove)
            assertEquals("e1e8", wRes.bestMove?.move?.uci)
            assertEquals(Piece(PieceColor.WHITE, PieceType.ROOK), wRes.movingPiece)
            assertEquals("Mat en 1 (Blancs)", wRes.bestMove?.formatFrenchAdvantage(PieceColor.WHITE))

            // 2. Black-to-move mate in 1
            val blackMate = BoardState.fromFen("4r1k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1")!!
            val bRes = engine.analyzePosition(blackMate, moveTimeMs = 250)
            assertNotNull(bRes)
            assertEquals(PieceColor.BLACK, bRes!!.sideToMove)
            assertEquals("e8e1", bRes.bestMove?.move?.uci)
            assertEquals(Piece(PieceColor.BLACK, PieceType.ROOK), bRes.movingPiece)
            assertEquals(1, bRes.bestMove?.mateIn)
            assertTrue(bRes.isCheck)
            assertEquals("Mat en 1 (Noirs)", bRes.bestMove?.formatFrenchAdvantage(PieceColor.BLACK))

            // 3. Same mid-game position switched between White-to-move and Black-to-move
            val midgameWhite = BoardState.fromFen("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 1")!!
            val midgameBlack = midgameWhite.copy(sideToMove = PieceColor.BLACK)

            val resW = engine.analyzePosition(midgameWhite, moveTimeMs = 200)!!
            val resB = engine.analyzePosition(midgameBlack, moveTimeMs = 200)!!
            assertEquals(PieceColor.WHITE, resW.movingPiece?.color)
            assertEquals(PieceColor.BLACK, resB.movingPiece?.color)
            assertTrue("White move should be legal", ChessRules.generateLegalMoves(midgameWhite).contains(resW.bestMove!!.move))
            assertTrue("Black move should be legal", ChessRules.generateLegalMoves(midgameBlack).contains(resB.bestMove!!.move))
        } finally {
            engine.close()
        }
    }

    @Test
    fun yoloDecoderPreservesRunnerUpClassForKingQueenRecovery() {
        // 17 rows: 4 box coords + 13 classes (0=Hand, 1..12 pieces), 2 anchors
        val output = Array(17) { FloatArray(2) }
        // Anchor 0: cx=320, cy=320, bw=60, bh=80; top-1 = wQ (cls 11, 0.58), top-2 = wK (cls 8, 0.41)
        output[0][0] = 320f; output[1][0] = 320f; output[2][0] = 60f; output[3][0] = 80f
        output[4 + 11][0] = 0.58f
        output[4 + 8][0] = 0.41f

        val dets = com.chessar.offline.vision.decodeYoloDetections(output, confThreshold = 0.28f)
        assertEquals(1, dets.size)
        assertEquals(11, dets[0].classId)
        assertEquals(0.58f, dets[0].confidence, 1e-4f)
        assertEquals(8, dets[0].secondClassId)
        assertEquals(0.41f, dets[0].secondConfidence, 1e-4f)
    }

    @Test
    fun humanPoseExtractsHeadFromFrontSideProfileAndBackOfHead() {
        // 1. Frontal face with tilted eyes (rightEye on left of screen, leftEye on right)
        val frontKpts = arrayOf(
            com.chessar.offline.vision.PoseKeypoint(500f, 320f, 0.95f), // nose
            com.chessar.offline.vision.PoseKeypoint(540f, 290f, 0.95f), // leftEye
            com.chessar.offline.vision.PoseKeypoint(460f, 270f, 0.95f), // rightEye
            com.chessar.offline.vision.PoseKeypoint(580f, 305f, 0.90f), // leftEar
            com.chessar.offline.vision.PoseKeypoint(420f, 285f, 0.90f), // rightEar
            com.chessar.offline.vision.PoseKeypoint(640f, 480f, 0.90f), // leftShoulder
            com.chessar.offline.vision.PoseKeypoint(360f, 480f, 0.90f)  // rightShoulder
        )
        val frontHead = com.chessar.offline.vision.extractHeadFromPose(320f, 200f, 680f, 900f, frontKpts)
        assertNotNull(frontHead)
        assertEquals(500f, frontHead!!.centerX, 2f)
        assertTrue("Tilted eyes should produce non-zero roll", abs(frontHead.rollDegrees) > 5f)

        // 2. Side profile (only 1 ear + nose visible, other eye/ear occluded!)
        val profileKpts = arrayOf(
            com.chessar.offline.vision.PoseKeypoint(560f, 310f, 0.85f), // nose
            com.chessar.offline.vision.PoseKeypoint(0f, 0f, 0.05f),     // occluded
            com.chessar.offline.vision.PoseKeypoint(540f, 285f, 0.80f), // visible eye
            com.chessar.offline.vision.PoseKeypoint(0f, 0f, 0.02f),     // occluded ear
            com.chessar.offline.vision.PoseKeypoint(470f, 295f, 0.90f), // visible ear
            com.chessar.offline.vision.PoseKeypoint(510f, 470f, 0.85f), // shoulder
            com.chessar.offline.vision.PoseKeypoint(490f, 470f, 0.85f)  // shoulder
        )
        val profileHead = com.chessar.offline.vision.extractHeadFromPose(420f, 210f, 600f, 900f, profileKpts)
        assertNotNull("Side profile must still produce a head for the red hat", profileHead)
        assertTrue(profileHead!!.centerX in 470f..540f)

        // 3. Back of head (face completely turned away — only shoulders + bbox top visible!)
        val backKpts = arrayOf(
            com.chessar.offline.vision.PoseKeypoint(0f, 0f, 0.01f),
            com.chessar.offline.vision.PoseKeypoint(0f, 0f, 0.01f),
            com.chessar.offline.vision.PoseKeypoint(0f, 0f, 0.01f),
            com.chessar.offline.vision.PoseKeypoint(0f, 0f, 0.05f),
            com.chessar.offline.vision.PoseKeypoint(0f, 0f, 0.05f),
            com.chessar.offline.vision.PoseKeypoint(380f, 460f, 0.92f),
            com.chessar.offline.vision.PoseKeypoint(620f, 460f, 0.92f)
        )
        val backHead = com.chessar.offline.vision.extractHeadFromPose(340f, 220f, 660f, 920f, backKpts)
        assertNotNull("Back of head must still keep the red hat!", backHead)
        assertEquals(500f, backHead!!.centerX, 2f)
        assertTrue(backHead.topY in 220f..280f)
    }
}
