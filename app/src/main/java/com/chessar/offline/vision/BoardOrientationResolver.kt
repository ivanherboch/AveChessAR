package com.chessar.offline.vision

import com.chessar.offline.chess.PieceColor
import com.chessar.offline.chess.PieceType
import com.chessar.offline.chess.Square
import com.chessar.offline.chess.SquareCandidate

/**
 * Automatically deduces which of the 4 board rotations (0, 1, 2, 3 clockwise quarter-turns
 * relative to the camera-upright board quad) matches the true chess coordinates (a1..h8),
 * using two physical invariants of chess:
 *
 * 1. Square Luminance Parity ("White on Right"):
 *    In standard chess, squares with `(file + rank) % 2 == 1` (including a8 and h1) are LIGHT,
 *    and squares with `(file + rank) % 2 == 0` (including a1 and h8) are DARK.
 *    Measuring median luminance on UNOCCUPIED squares separates {0, 2} from {1, 3}.
 *
 * 2. Camp Home-Rank Distribution:
 *    White's home camp (White King, Rooks, Pawns) clusters toward lower ranks (ranks 1..3),
 *    whereas Black's home camp clusters toward higher ranks (ranks 6..8).
 *    This separates White's side (0) from Black's side (2) — or left side (1) from right side (3)!
 */
object BoardOrientationResolver {

    /**
     * Rotates 64 square candidate lists from camera-upright indexing into logical chess indexing
     * using [quarterTurns] clockwise turns (matching `uprightCorners.rotated(quarterTurns)`).
     */
    fun rotateSquareCandidates(
        uprightCandidates: List<List<SquareCandidate>>,
        quarterTurns: Int
    ): List<List<SquareCandidate>> {
        val turns = ((quarterTurns % 4) + 4) % 4
        if (turns == 0) return uprightCandidates
        val out = MutableList<List<SquareCandidate>>(64) { emptyList() }
        for (idx in 0 until 64) {
            val cands = uprightCandidates[idx]
            if (cands.isEmpty()) continue
            val rotatedSq = Square.fromIndex(idx).rotatedClockwise(turns)
            out[rotatedSq.index] = cands
        }
        return out
    }

    /**
     * Scores all 4 rotations (0..3) relative to camera-upright and returns the highest-scoring
     * quarter-turn rotation.
     */
    fun inferBestQuarterTurns(
        uprightCandidates: List<List<SquareCandidate>>,
        uprightSquareLuminance: FloatArray?, // 64 luminances in [0..255], or null if unavailable
        poseHintTurns: Int = 0
    ): Int {
        var bestTurns = ((poseHintTurns % 4) + 4) % 4
        var bestScore = -Float.MAX_VALUE

        // Precompute luminance parity contrast on EMPTY squares (no piece candidate >= 0.25)
        var evenLumSum = 0.0
        var oddLumSum = 0.0
        var evenCnt = 0
        var oddCnt = 0
        if (uprightSquareLuminance != null && uprightSquareLuminance.size == 64) {
            for (idx in 0 until 64) {
                val occupied = uprightCandidates[idx].firstOrNull()?.let { it.confidence >= 0.25f } == true
                if (occupied) continue
                val sq = Square.fromIndex(idx)
                val lum = uprightSquareLuminance[idx].toDouble()
                if ((sq.file + sq.rank) % 2 != 0) {
                    oddLumSum += lum; oddCnt++
                } else {
                    evenLumSum += lum; evenCnt++
                }
            }
        }
        // Positive parityDiff means rotation 0 & 2 satisfy "white square on right"; negative means 1 & 3 do.
        val parityDiff = if (oddCnt >= 4 && evenCnt >= 4) {
            ((oddLumSum / oddCnt) - (evenLumSum / evenCnt)).toFloat()
        } else 0f

        for (r in 0..3) {
            var score = 0f

            // 1. Square color parity bonus (even rotations keep (file+rank)%2, odd rotations flip it)
            if (kotlin.math.abs(parityDiff) >= 8f) {
                val parityMatches = if (r % 2 == 0) parityDiff else -parityDiff
                score += (parityMatches * 0.45f).coerceIn(-14f, 14f)
            }

            // 2. Camp home-rank score: White pieces belong on low ranks (0..3), Black pieces on high ranks (4..7)
            val rotated = rotateSquareCandidates(uprightCandidates, r)
            for (idx in 0 until 64) {
                val top = rotated[idx].firstOrNull() ?: continue
                if (top.confidence < 0.30f) continue
                val rank = idx / 8 // 0 = rank 1 (White home), 7 = rank 8 (Black home)
                // Normalized rank centered at 0: -1.0 at rank 1, +1.0 at rank 8
                val centeredRank = (rank - 3.5f) / 3.5f
                val campSign = if (top.piece.color == PieceColor.BLACK) 1f else -1f
                val typeWeight = when (top.piece.type) {
                    PieceType.KING -> 2.6f
                    PieceType.PAWN -> 1.8f
                    PieceType.ROOK -> 1.2f
                    PieceType.BISHOP, PieceType.KNIGHT -> 0.8f
                    PieceType.QUEEN -> 0.7f
                }
                score += campSign * centeredRank * typeWeight * top.confidence

                // Penalize impossible pawns on rank 1 or rank 8 in this orientation
                if (top.piece.type == PieceType.PAWN && (rank == 0 || rank == 7)) {
                    score -= 3.5f * top.confidence
                }
            }

            // 3. Mild tie-breaker preference for pose model's hint
            if (r == ((poseHintTurns % 4) + 4) % 4) {
                score += 0.65f
            }

            if (score > bestScore) {
                bestScore = score
                bestTurns = r
            }
        }

        return bestTurns
    }
}
