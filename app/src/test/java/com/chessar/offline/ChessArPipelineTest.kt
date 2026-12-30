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
        assertTrue(backHead.topY in 210f..285f)

        // 4. Real-world toddler 3/4-profile pose (both eyes dimly/foreshortened 7.6px apart + 1 ear at x=233.8)
        val toddlerProfileKpts = arrayOf(
            com.chessar.offline.vision.PoseKeypoint(202.5f, 278.4f, 0.96f), // nose
            com.chessar.offline.vision.PoseKeypoint(209.9f, 272.7f, 0.97f), // leftEye (7.6px from rightEye!)
            com.chessar.offline.vision.PoseKeypoint(202.3f, 271.5f, 0.48f), // rightEye (foreshortened)
            com.chessar.offline.vision.PoseKeypoint(233.8f, 274.0f, 0.88f), // leftEar
            com.chessar.offline.vision.PoseKeypoint(0f, 0f, 0.04f),         // rightEar occluded
            com.chessar.offline.vision.PoseKeypoint(244.0f, 322.0f, 0.91f), // leftShoulder
            com.chessar.offline.vision.PoseKeypoint(212.0f, 320.0f, 0.84f)  // rightShoulder
        )
        val toddlerHead = com.chessar.offline.vision.extractHeadFromPose(185f, 228f, 278f, 470f, toddlerProfileKpts)
        assertNotNull(toddlerHead)
        assertTrue(
            "Cranium center (${toddlerHead!!.centerX}) must shift from nose (202.5) toward ear/skull (~231), not sit on nose",
            toddlerHead.centerX in 224f..238f
        )
        assertEquals("Foreshortened profile eyes must not induce spurious roll", 0f, toddlerHead.rollDegrees, 0.01f)
    }

    @Test
    fun inverseHomographyMapsAll64SquaresAndPreservesCameraUprightRotationDuality() {
        val blackSideCorners = BoardCorners(
            a8 = Point2D(940f, 910f),
            h8 = Point2D(140f, 920f),
            h1 = Point2D(240f, 290f),
            a1 = Point2D(840f, 285f)
        )
        val (upright, turns) = blackSideCorners.toCameraUpright()
        assertEquals("Filming from Black's side is 2 clockwise quarter-turns from camera-upright", 2, turns)
        assertEquals(blackSideCorners, upright.rotated(turns))

        val proj = BoardProjection.fromCorners(blackSideCorners, 1080, 1440)!!
        for (idx in 0 until 64) {
            val sq = Square.fromIndex(idx)
            val (bx, by) = proj.squareCenterBoard(sq)
            val px = proj.projectFlat(bx, by)
            val picked = proj.imageToSquare(px.x, px.y)
            assertEquals("Inverse homography must round-trip square ${sq.algebraic}", sq, picked)
        }
    }

    @Test
    fun bipartitePieceAssignmentPreventsTallQueenFromOverwritingSecondRankPawn() {
        // 640x640 warped board -> 80x80 px per square.
        // d2 is file=3, topRow=6 (y in [480..560]); d1 is file=3, topRow=7 (y in [560..640]).
        // Simulate a tall White Queen (classId=11) on d1 whose tall box [445..588] has anchor at y ~ 536.5 (slightly inside d2!)
        // AND a White Pawn (classId=10) clearly centered on d2 [485..548] (anchor at y ~ 519).
        val queenDet = com.chessar.offline.vision.RawPieceDetection(
            classId = 11, // wQ
            confidence = 0.88f,
            x1 = 250f, y1 = 445f, x2 = 310f, y2 = 595f
        )
        val pawnDet = com.chessar.offline.vision.RawPieceDetection(
            classId = 10, // wP
            confidence = 0.91f,
            x1 = 254f, y1 = 486f, x2 = 306f, y2 = 548f
        )

        val assigned = com.chessar.offline.vision.assignDetectionsToUniqueSquares(
            detections = listOf(queenDet, pawnDet),
            cameraBoardPos = Triple(4f, 11f, 8f)
        )
        assertEquals(2, assigned.size)
        val bySquare = assigned.associateBy { it.squareIndex }
        val d2Idx = Square.fromAlgebraic("d2")!!.index
        val d1Idx = Square.fromAlgebraic("d1")!!.index
        assertEquals("Pawn must keep d2", 10, bySquare[d2Idx]?.detection?.classId)
        assertEquals("Tall Queen must resolve onto d1 without colliding with d2", 11, bySquare[d1Idx]?.detection?.classId)
    }

    @Test
    fun boardOrientationResolverInfersWhiteSideBlackSideAndSidewaysFromCampsAndLuminance() {
        // Build standard White-at-bottom midgame candidates in upright coordinates
        val whiteBottom = MutableList<List<SquareCandidate>>(64) { emptyList() }
        whiteBottom[Square.fromAlgebraic("e1")!!.index] = listOf(SquareCandidate(Piece(PieceColor.WHITE, PieceType.KING), 0.95f))
        whiteBottom[Square.fromAlgebraic("d2")!!.index] = listOf(SquareCandidate(Piece(PieceColor.WHITE, PieceType.PAWN), 0.90f))
        whiteBottom[Square.fromAlgebraic("e2")!!.index] = listOf(SquareCandidate(Piece(PieceColor.WHITE, PieceType.PAWN), 0.90f))
        whiteBottom[Square.fromAlgebraic("e8")!!.index] = listOf(SquareCandidate(Piece(PieceColor.BLACK, PieceType.KING), 0.95f))
        whiteBottom[Square.fromAlgebraic("d7")!!.index] = listOf(SquareCandidate(Piece(PieceColor.BLACK, PieceType.PAWN), 0.90f))
        whiteBottom[Square.fromAlgebraic("e7")!!.index] = listOf(SquareCandidate(Piece(PieceColor.BLACK, PieceType.PAWN), 0.90f))

        // Standard chessboard luminance: (file + rank) % 2 == 1 is light (210), == 0 is dark (60)
        val standardLum = FloatArray(64) { idx ->
            val sq = Square.fromIndex(idx)
            if ((sq.file + sq.rank) % 2 != 0) 210f else 60f
        }
        assertEquals(
            0,
            com.chessar.offline.vision.BoardOrientationResolver.inferBestQuarterTurns(whiteBottom, standardLum, poseHintTurns = 0)
        )

        // Now simulate filming from Black's side (upright image has Black pieces on rank 1..2 and White on rank 7..8!)
        val blackBottomUpright = com.chessar.offline.vision.BoardOrientationResolver.rotateSquareCandidates(whiteBottom, 2)
        assertEquals(
            "Filming from Black's side must automatically infer 2 clockwise quarter-turns",
            2,
            com.chessar.offline.vision.BoardOrientationResolver.inferBestQuarterTurns(blackBottomUpright, standardLum, poseHintTurns = 0)
        )
    }

    @Test
    fun frenchSanFormatsMovesAndFenSanitizerRepairsMisclassifiedSliderIllegalCheck() {
        // 1. French SAN: Scholar's mate check & castling & capture
        val pos = BoardState.fromFen("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/8/PPPP1PPP/RNBQK1NR w KQkq - 2 3")!!
        val dh5 = ChessMove.fromUci("d1h5")!!
        assertEquals("Dh5", ChessRules.formatFrenchSan(pos, dh5))

        val matePos = BoardState.fromFen("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")!!
        val dxf7Mate = ChessMove.fromUci("h5f7")!!
        assertEquals("Dxf7#", ChessRules.formatFrenchSan(matePos, dxf7Mate))

        val castlePos = BoardState.fromFen("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")!!
        assertEquals("O-O", ChessRules.formatFrenchSan(castlePos, ChessMove.fromUci("e1g1")!!))
        assertEquals(
            "Cf6 → d3",
            ChessRules.formatFrenchPv(
                BoardState.fromFen("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 2 3")!!,
                listOf("e1g1", "g8f6", "d2d3")
            )
        )

        // 2. FenSanitizer illegal-check repair: Black to move, noisy medium-conf Black Rook (0.52) on e4
        // checking White King on e1, with runner-up Black Knight (0.39). Should repair e4 -> Black Knight!
        val cands = MutableList<List<SquareCandidate>>(64) { emptyList() }
        cands[Square.fromAlgebraic("e1")!!.index] = listOf(SquareCandidate(Piece(PieceColor.WHITE, PieceType.KING), 0.96f))
        cands[Square.fromAlgebraic("e8")!!.index] = listOf(SquareCandidate(Piece(PieceColor.BLACK, PieceType.KING), 0.96f))
        cands[Square.fromAlgebraic("e4")!!.index] = listOf(
            SquareCandidate(Piece(PieceColor.BLACK, PieceType.ROOK), 0.52f),
            SquareCandidate(Piece(PieceColor.BLACK, PieceType.KNIGHT), 0.39f)
        )

        val repaired = FenSanitizer.sanitize(cands, preferredSideToMove = PieceColor.BLACK, allowAutoTurnSwitch = false)
        assertTrue("Sanitizer should auto-repair medium-confidence impossible check via runner-up Knight", repaired.isValid)
        assertEquals(Piece(PieceColor.BLACK, PieceType.KNIGHT), repaired.board[Square.fromAlgebraic("e4")!!])
    }

    @Test
    fun multiScalePoseRecoversDistantChildAndPillarOccludedPersonWhileRejectingReflectionAndDuplicates() {
        // 1. Distant small child (boxW = 39.4 px < 45 px!) must never throw IllegalArgumentException and scales proportionally
        val childKpts = arrayOf(
            com.chessar.offline.vision.PoseKeypoint(221.1f, 472.8f, 0.71f),
            com.chessar.offline.vision.PoseKeypoint(219.7f, 470.8f, 0.21f),
            com.chessar.offline.vision.PoseKeypoint(218.9f, 471.2f, 0.80f),
            com.chessar.offline.vision.PoseKeypoint(213.3f, 472.9f, 0.08f),
            com.chessar.offline.vision.PoseKeypoint(211.9f, 473.7f, 0.89f),
            com.chessar.offline.vision.PoseKeypoint(213.2f, 482.1f, 0.91f),
            com.chessar.offline.vision.PoseKeypoint(212.7f, 484.8f, 0.99f)
        )
        val childHead = com.chessar.offline.vision.extractHeadFromPose(200.8f, 459.2f, 240.2f, 565.0f, childKpts)
        assertNotNull("Distant child must produce a valid head without coerceIn crash", childHead)
        assertTrue("Child head width (${childHead!!.width}) must scale naturally (16..22 px)", childHead.width in 16f..22f)

        // 2. Pillar-occluded person (rawScore = 0.21 < 0.28, strong face + shoulder kpts) vs blurry glass reflection (low face kpts)
        val output = Array(26) { FloatArray(2) }
        // Anchor 0: Woman behind pillar (rawScore = 0.21, nose=0.92, eyes=0.78/0.90, ear=0.72, shoulders=0.89/0.96)
        output[0][0] = 500f; output[1][0] = 432f; output[2][0] = 50f; output[3][0] = 96f; output[4][0] = 0.21f
        val pillarKpts = floatArrayOf(
            498.4f, 402.3f, 0.92f,
            500.2f, 399.3f, 0.78f,
            495.0f, 400.0f, 0.90f,
            503.0f, 400.4f, 0.36f,
            490.3f, 402.3f, 0.72f,
            510.3f, 418.4f, 0.89f,
            488.3f, 418.7f, 0.96f
        )
        for (i in pillarKpts.indices) output[5 + i][0] = pillarKpts[i]

        // Anchor 1: Blurry glass wall reflection (rawScore = 0.21, nose/eyes < 0.20, shoulders = 0.72)
        output[0][1] = 135f; output[1][1] = 428f; output[2][1] = 38f; output[3][1] = 70f; output[4][1] = 0.21f
        val reflKpts = floatArrayOf(
            135f, 402f, 0.12f,
            134f, 400f, 0.08f,
            136f, 400f, 0.15f,
            128f, 402f, 0.35f,
            142f, 402f, 0.40f,
            124f, 418f, 0.72f,
            146f, 418f, 0.74f
        )
        for (i in reflKpts.indices) output[5 + i][1] = reflKpts[i]

        val decoded = com.chessar.offline.vision.decodePoseTileCandidates(
            output = output, scale = 1f, padX = 0, padY = 0,
            tileX0 = 0, tileY0 = 0, tileW = 1080, tileH = 1440, imgW = 1080, imgH = 1440, isFullFrame = false
        )
        assertEquals("Only the pillar-occluded human (not the blurry reflection) must be recovered", 1, decoded.size)
        assertEquals(495f, decoded[0].head.centerX, 6f)

        // 3. Multi-scale deduplication merges cross-tile duplicates while preserving adjacent crowd members
        val dupFromFull = com.chessar.offline.vision.ScoredPersonHead(
            score = 0.31f, x1 = 158f, y1 = 367f, x2 = 231f, y2 = 570f,
            head = com.chessar.offline.vision.DetectedHead(188.7f, 378.9f, 20f, 23f, 0f)
        )
        val sharpFromZoom = com.chessar.offline.vision.ScoredPersonHead(
            score = 0.81f, x1 = 164f, y1 = 394f, x2 = 215f, y2 = 552f,
            head = com.chessar.offline.vision.DetectedHead(189.7f, 394.9f, 20.7f, 23.8f, 0f)
        )
        val neighborChild = com.chessar.offline.vision.ScoredPersonHead(
            score = 0.73f, x1 = 201f, y1 = 459f, x2 = 240f, y2 = 565f,
            head = childHead
        )
        val merged = com.chessar.offline.vision.deduplicateMultiScalePersonHeads(listOf(dupFromFull, sharpFromZoom, neighborChild))
        assertEquals("Cross-tile duplicate must merge while adjacent child remains distinct", 2, merged.size)
    }

    @Test
    fun headTrackManagerNeverFlickersAcrossSlowInferenceAlternatingTilesOrBriefMotionBlur() {
        val mgr = com.chessar.offline.vision.HumanHeadTrackManager()
        val frameW = 1080f
        val frameH = 1440f
        val fullRegion = listOf(com.chessar.offline.vision.ScannedHeadRegion(0, 0, 1080, 1440, isFullFrame = true))
        val rightZoomTile = listOf(com.chessar.offline.vision.ScannedHeadRegion(600, 230, 1080, 860, isFullFrame = false))

        // 1. AI pass finishes at doneMs = 1950 ms (even if frame capture began 950 ms earlier at t = 1000 ms)
        val personLeft = com.chessar.offline.vision.DetectedHead(220f, 340f, 120f, 138f, 0f)
        val afterAi = mgr.reconcileDetections(listOf(personLeft), doneMs = 1950L, frameW, frameH, fullRegion, exhaustive = false)
        assertEquals(1, afterAi.size)

        // 2. Next 60 FPS camera frames arrive 16 ms, 400 ms, and 900 ms later -> hat MUST remain visible!
        assertEquals(1, mgr.applyOpticalFlowShifts(listOf(2f to -1f), nowMs = 1966L, frameW, frameH).size)
        assertEquals(1, mgr.applyOpticalFlowShifts(listOf(3f to 0f), nowMs = 2350L, frameW, frameH).size)

        // 3. Odd live tick scans ONLY the right-side zoom tile (empty there) -> left person MUST NOT be penalized or dropped!
        val afterUnrelatedTile = mgr.reconcileDetections(emptyList(), doneMs = 2500L, frameW, frameH, rightZoomTile, exhaustive = false)
        assertEquals("Scanning right zoom tile must never drop tracked person on the left", 1, afterUnrelatedTile.size)

        // 4. Two blurry full-frame passes during fast 360-degree head turn -> hat STILL persists smoothly without blinking!
        assertEquals(1, mgr.reconcileDetections(emptyList(), doneMs = 2750L, frameW, frameH, fullRegion, exhaustive = false).size)
        assertEquals(1, mgr.reconcileDetections(emptyList(), doneMs = 3000L, frameW, frameH, fullRegion, exhaustive = false).size)

        // 5. Re-detected on 3rd pass -> resets missed counter and stays rock-solid
        val turnedBackHead = com.chessar.offline.vision.DetectedHead(232f, 338f, 118f, 136f, 0f)
        assertEquals(1, mgr.reconcileDetections(listOf(turnedBackHead), doneMs = 3250L, frameW, frameH, fullRegion, exhaustive = false).size)

        // 6. Person genuinely leaves the scene -> after 3 empty full-frame scans over >1.1s, hat cleanly disappears
        mgr.reconcileDetections(emptyList(), doneMs = 3650L, frameW, frameH, fullRegion, exhaustive = false)
        mgr.reconcileDetections(emptyList(), doneMs = 4050L, frameW, frameH, fullRegion, exhaustive = false)
        val afterGone = mgr.reconcileDetections(emptyList(), doneMs = 4500L, frameW, frameH, fullRegion, exhaustive = false)
        assertEquals("Hat should disappear cleanly once person leaves for 3+ full scans", 0, afterGone.size)
    }
}
