package com.chessar.offline.chess

import kotlin.math.abs

/**
 * Per-square candidate detections sorted by confidence descending.
 */
data class SquareCandidate(
    val piece: Piece,
    val confidence: Float
)

data class SanitizedBoardResult(
    val board: BoardState,
    val isValid: Boolean,
    val warnings: List<String> = emptyList(),
    val autoCorrectedTurn: Boolean = false
)

/**
 * Probabilistic FEN sanitizer that turns noisy 3D visual detections into a legal chess position
 * accepted by Stockfish:
 * 1. Enforces no pawns on rank 1 or rank 8 (demotes/reclassifies to best non-pawn candidate).
 * 2. Enforces at most 1 White King and 1 Black King (reclassifies duplicate lower-confidence kings
 *    to their 2nd best candidate, defaulting to Queen).
 * 3. Recovers a missing King from the highest-scoring King candidate on the board.
 * 4. Respects the user's explicit side-to-move when [allowAutoTurnSwitch] is false; if the
 *    opponent's King is in check, reports a clear warning instead of silently reverting the toggle.
 */
object FenSanitizer {

    fun sanitize(
        squareCandidates: List<List<SquareCandidate>>, // 64 squares
        preferredSideToMove: PieceColor,
        manualOverrides: Map<Int, Piece?> = emptyMap(),
        minConfidence: Float = 0.25f,
        allowAutoTurnSwitch: Boolean = false
    ): SanitizedBoardResult {
        require(squareCandidates.size == 64) { "Expected 64 squares" }
        val warnings = mutableListOf<String>()
        val squares = MutableList<Piece?>(64) { null }
        val confidences = FloatArray(64) { 0f }

        // 1. Initial greedy assignment + rank 1/8 pawn guard
        for (idx in 0 until 64) {
            if (manualOverrides.containsKey(idx)) {
                squares[idx] = manualOverrides[idx]
                confidences[idx] = 1.0f
                continue
            }
            val cands = squareCandidates[idx].filter { it.confidence >= minConfidence }
            if (cands.isEmpty()) continue
            val rank = idx / 8
            val chosen = if (rank == 0 || rank == 7) {
                cands.firstOrNull { it.piece.type != PieceType.PAWN }
                    ?: SquareCandidate(Piece(cands.first().piece.color, PieceType.ROOK), cands.first().confidence * 0.7f)
            } else {
                cands.first()
            }
            squares[idx] = chosen.piece
            confidences[idx] = chosen.confidence
        }

        // 2. Enforce exactly 1 King per color
        for (color in PieceColor.entries) {
            enforceSingleKing(color, squares, confidences, squareCandidates, manualOverrides, warnings)
        }

        // 3. Build candidate BoardState and check legality / check consistency
        val castling = ChessRules.inferCastlingRights(squares)
        var board = BoardState(
            squares = squares,
            sideToMove = preferredSideToMove,
            castlingRights = castling
        )

        val whiteInCheck = ChessRules.isInCheck(board, PieceColor.WHITE)
        val blackInCheck = ChessRules.isInCheck(board, PieceColor.BLACK)
        var autoCorrectedTurn = false

        if (whiteInCheck && !blackInCheck && preferredSideToMove == PieceColor.BLACK) {
            if (allowAutoTurnSwitch) {
                board = board.copy(sideToMove = PieceColor.WHITE)
                autoCorrectedTurn = true
                warnings.add("Roi blanc en échec : trait aux Blancs")
            } else {
                warnings.add("Roi blanc en échec — passez aux Blancs ou vérifiez le plateau")
            }
        } else if (blackInCheck && !whiteInCheck && preferredSideToMove == PieceColor.WHITE) {
            if (allowAutoTurnSwitch) {
                board = board.copy(sideToMove = PieceColor.BLACK)
                autoCorrectedTurn = true
                warnings.add("Roi noir en échec : trait aux Noirs")
            } else {
                warnings.add("Roi noir en échec — passez aux Noirs ou vérifiez le plateau")
            }
        } else if (whiteInCheck && blackInCheck) {
            warnings.add("Position incohérente — vérifiez le plateau")
        }

        val valid = ChessRules.isPositionValidForEngine(board)
        if (!valid) {
            val wKing = ChessRules.findKing(board, PieceColor.WHITE)
            val bKing = ChessRules.findKing(board, PieceColor.BLACK)
            if (wKing == null) warnings.add("Roi blanc non visible")
            if (bKing == null) warnings.add("Roi noir non visible")
            if (wKing != null && bKing != null &&
                abs(wKing.file - bKing.file) <= 1 && abs(wKing.rank - bKing.rank) <= 1
            ) {
                warnings.add("Rois côte à côte — ajustez la caméra")
            }
        }

        return SanitizedBoardResult(
            board = board,
            isValid = valid,
            warnings = warnings,
            autoCorrectedTurn = autoCorrectedTurn
        )
    }

    private fun enforceSingleKing(
        color: PieceColor,
        squares: MutableList<Piece?>,
        confidences: FloatArray,
        squareCandidates: List<List<SquareCandidate>>,
        manualOverrides: Map<Int, Piece?>,
        warnings: MutableList<String>
    ) {
        val kingIndices = (0 until 64).filter {
            squares[it]?.color == color && squares[it]?.type == PieceType.KING
        }

        if (kingIndices.size > 1) {
            val keeper = kingIndices.maxByOrNull { idx ->
                val bonus = if (manualOverrides.containsKey(idx)) 10f else 0f
                bonus + confidences[idx]
            }!!
            for (idx in kingIndices) {
                if (idx == keeper) continue
                val rank = idx / 8
                val fallback = squareCandidates[idx].firstOrNull { cand ->
                    cand.piece.type != PieceType.KING &&
                        !(cand.piece.type == PieceType.PAWN && (rank == 0 || rank == 7))
                }?.piece ?: Piece(color, PieceType.QUEEN)
                squares[idx] = fallback
            }
        } else if (kingIndices.isEmpty()) {
            var bestIdx = -1
            var bestScore = 0.08f
            for (idx in 0 until 64) {
                if (manualOverrides.containsKey(idx)) continue
                val kingCand = squareCandidates[idx].firstOrNull {
                    it.piece.color == color && it.piece.type == PieceType.KING
                }
                if (kingCand != null && kingCand.confidence > bestScore) {
                    bestScore = kingCand.confidence
                    bestIdx = idx
                }
            }
            if (bestIdx >= 0) {
                squares[bestIdx] = Piece(color, PieceType.KING)
                confidences[bestIdx] = bestScore
            }
        }
    }
}
