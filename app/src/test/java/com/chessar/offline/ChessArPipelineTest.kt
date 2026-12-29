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
    fun fenSanitizerRepairsDuplicateKingAndRank8PawnAndCheckTurn() {
        val cands = MutableList<List<SquareCandidate>>(64) { emptyList() }
        // White King on e1 (0.95) and duplicate White King on d1 (0.60, 2nd choice Queen 0.55)
        cands[Square.fromAlgebraic("e1")!!.index] = listOf(
            SquareCandidate(Piece(PieceColor.WHITE, PieceType.KING), 0.95f)
        )
        cands[Square.fromAlgebraic("d1")!!.index] = listOf(
            SquareCandidate(Piece(PieceColor.WHITE, PieceType.KING), 0.60f),
            SquareCandidate(Piece(PieceColor.WHITE, PieceType.QUEEN), 0.55f)
        )
        // Black King on e8 (0.92), attacked by a White Rook on e4 -> Black is in check!
        cands[Square.fromAlgebraic("e8")!!.index] = listOf(
            SquareCandidate(Piece(PieceColor.BLACK, PieceType.KING), 0.92f)
        )
        cands[Square.fromAlgebraic("e4")!!.index] = listOf(
            SquareCandidate(Piece(PieceColor.WHITE, PieceType.ROOK), 0.90f)
        )
        // Illegal White Pawn on a8 (rank 8) -> should be reclassified to non-pawn
        cands[Square.fromAlgebraic("a8")!!.index] = listOf(
            SquareCandidate(Piece(PieceColor.WHITE, PieceType.PAWN), 0.70f),
            SquareCandidate(Piece(PieceColor.WHITE, PieceType.ROOK), 0.45f)
        )

        val result = FenSanitizer.sanitize(cands, preferredSideToMove = PieceColor.WHITE)
        assertTrue("Sanitized board should be valid for Stockfish", result.isValid)
        assertEquals(Piece(PieceColor.WHITE, PieceType.QUEEN), result.board[Square.fromAlgebraic("d1")!!])
        assertEquals(Piece(PieceColor.WHITE, PieceType.ROOK), result.board[Square.fromAlgebraic("a8")!!])
        assertEquals(
            "Black King is in check so sideToMove must auto-switch to BLACK",
            PieceColor.BLACK,
            result.board.sideToMove
        )
        assertTrue(result.autoCorrectedTurn)
    }

    @Test
    fun boardProjectionMapsCornersAccuratelyAndLifts3DArrowUpward() {
        // Angled trapezoid mimicking a camera viewing the board from White's side at ~45 deg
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
    fun stockfishSolvesMidGameBackRankMateInOne() = runBlocking {
        val hostStockfish = File("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/eb483ca3-f63b-42f3-a234-1a8127dbdff9/scratch/Stockfish/src/stockfish")
        if (!hostStockfish.exists()) return@runBlocking

        val engine = StockfishUciEngine(ProcessUciTransport(hostStockfish.absolutePath, hostStockfish.parentFile))
        assertTrue(engine.initialize(threads = 1, hashMb = 16, multiPv = 2))
        try {
            val midgameMate = BoardState.fromFen("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1")!!
            val analysis = engine.analyzePosition(midgameMate, moveTimeMs = 250)
            assertNotNull(analysis)
            assertEquals("e1e8", analysis!!.bestMove?.move?.uci)
            assertEquals(1, analysis.bestMove?.mateIn)
            assertTrue(analysis.isCheck)
            assertFalse(analysis.isCapture)
        } finally {
            engine.close()
        }
    }
}
