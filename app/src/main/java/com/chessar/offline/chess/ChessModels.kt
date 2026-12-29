package com.chessar.offline.chess

import kotlin.math.abs

enum class PieceColor(val fenChar: Char) {
    WHITE('w'),
    BLACK('b');

    fun opposite(): PieceColor = if (this == WHITE) BLACK else WHITE
}

enum class PieceType(val fenUpper: Char, val frenchLetter: String, val value: Int) {
    PAWN('P', "", 1),
    KNIGHT('N', "C", 3),
    BISHOP('B', "F", 3),
    ROOK('R', "T", 5),
    QUEEN('Q', "D", 9),
    KING('K', "R", 100);

    companion object {
        fun fromFenChar(c: Char): Piece? {
            val color = if (c.isUpperCase()) PieceColor.WHITE else PieceColor.BLACK
            val type = entries.firstOrNull { it.fenUpper == c.uppercaseChar() } ?: return null
            return Piece(color, type)
        }
    }
}

data class Piece(val color: PieceColor, val type: PieceType) {
    val fenChar: Char
        get() = if (color == PieceColor.WHITE) type.fenUpper else type.fenUpper.lowercaseChar()

    val unicodeSymbol: String
        get() = when (color) {
            PieceColor.WHITE -> when (type) {
                PieceType.KING -> "♔"
                PieceType.QUEEN -> "♕"
                PieceType.ROOK -> "♖"
                PieceType.BISHOP -> "♗"
                PieceType.KNIGHT -> "♘"
                PieceType.PAWN -> "♙"
            }
            PieceColor.BLACK -> when (type) {
                PieceType.KING -> "♚"
                PieceType.QUEEN -> "♛"
                PieceType.ROOK -> "♜"
                PieceType.BISHOP -> "♝"
                PieceType.KNIGHT -> "♞"
                PieceType.PAWN -> "♟"
            }
        }
}

/**
 * Chess square with file in 0..7 ('a'..'h') and rank in 0..7 ('1'..'8').
 * Index = rank * 8 + file (0 = a1, 7 = h1, 56 = a8, 63 = h8).
 */
data class Square(val file: Int, val rank: Int) {
    init {
        require(file in 0..7 && rank in 0..7) { "Invalid square ($file, $rank)" }
    }

    val index: Int get() = rank * 8 + file

    val algebraic: String get() = "${('a' + file)}${rank + 1}"

    /** Rotates a square coordinate clockwise by [quarterTurns] * 90 degrees on the 8x8 grid. */
    fun rotatedClockwise(quarterTurns: Int): Square {
        val turns = ((quarterTurns % 4) + 4) % 4
        return when (turns) {
            0 -> this
            1 -> Square(rank, 7 - file)
            2 -> Square(7 - file, 7 - rank)
            3 -> Square(7 - rank, file)
            else -> this
        }
    }

    companion object {
        fun fromIndex(index: Int): Square = Square(index % 8, index / 8)

        fun fromAlgebraic(s: String): Square? {
            if (s.length < 2) return null
            val f = s[0].lowercaseChar() - 'a'
            val r = s[1] - '1'
            if (f !in 0..7 || r !in 0..7) return null
            return Square(f, r)
        }
    }
}

data class ChessMove(
    val from: Square,
    val to: Square,
    val promotion: PieceType? = null
) {
    val uci: String
        get() = buildString {
            append(from.algebraic)
            append(to.algebraic)
            if (promotion != null) append(promotion.fenUpper.lowercaseChar())
        }

    val readableArrow: String
        get() = buildString {
            append("${from.algebraic.uppercase()} → ${to.algebraic.uppercase()}")
            if (promotion != null) append("=${promotion.frenchLetter.ifEmpty { "D" }}")
        }

    companion object {
        fun fromUci(uci: String): ChessMove? {
            if (uci.length < 4) return null
            val from = Square.fromAlgebraic(uci.substring(0, 2)) ?: return null
            val to = Square.fromAlgebraic(uci.substring(2, 4)) ?: return null
            val promo = if (uci.length >= 5) {
                when (uci[4].lowercaseChar()) {
                    'q' -> PieceType.QUEEN
                    'r' -> PieceType.ROOK
                    'b' -> PieceType.BISHOP
                    'n' -> PieceType.KNIGHT
                    else -> null
                }
            } else null
            return ChessMove(from, to, promo)
        }
    }
}

data class BoardState(
    val squares: List<Piece?>, // 64 elements indexed by rank * 8 + file (0=a1 .. 63=h8)
    val sideToMove: PieceColor = PieceColor.WHITE,
    val castlingRights: String = "-",
    val enPassant: String = "-",
    val halfMoveClock: Int = 0,
    val fullMoveNumber: Int = 1
) {
    init {
        require(squares.size == 64) { "Board must have 64 squares" }
    }

    operator fun get(square: Square): Piece? = squares[square.index]
    operator fun get(file: Int, rank: Int): Piece? = squares[rank * 8 + file]

    fun withPiece(square: Square, piece: Piece?): BoardState {
        val copy = squares.toMutableList()
        copy[square.index] = piece
        return copy(squares = copy)
    }

    fun toFen(): String {
        val sb = StringBuilder()
        for (rank in 7 downTo 0) {
            var empty = 0
            for (file in 0..7) {
                val p = squares[rank * 8 + file]
                if (p == null) {
                    empty++
                } else {
                    if (empty > 0) {
                        sb.append(empty)
                        empty = 0
                    }
                    sb.append(p.fenChar)
                }
            }
            if (empty > 0) sb.append(empty)
            if (rank > 0) sb.append('/')
        }
        sb.append(' ').append(sideToMove.fenChar)
        sb.append(' ').append(castlingRights.ifEmpty { "-" })
        sb.append(' ').append(enPassant.ifEmpty { "-" })
        sb.append(' ').append(halfMoveClock)
        sb.append(' ').append(fullMoveNumber)
        return sb.toString()
    }

    companion object {
        fun fromFen(fen: String): BoardState? {
            val parts = fen.trim().split(Regex("\\s+"))
            if (parts.isEmpty()) return null
            val ranks = parts[0].split('/')
            if (ranks.size != 8) return null
            val squares = MutableList<Piece?>(64) { null }
            for (fenRankIdx in 0..7) {
                val rank = 7 - fenRankIdx
                var file = 0
                for (ch in ranks[fenRankIdx]) {
                    if (ch in '1'..'8') {
                        file += (ch - '0')
                    } else {
                        if (file >= 8) return null
                        val piece = PieceType.fromFenChar(ch) ?: return null
                        squares[rank * 8 + file] = piece
                        file++
                    }
                }
                if (file != 8) return null
            }
            val side = if (parts.getOrNull(1) == "b") PieceColor.BLACK else PieceColor.WHITE
            val castling = parts.getOrNull(2) ?: "-"
            val ep = parts.getOrNull(3) ?: "-"
            val half = parts.getOrNull(4)?.toIntOrNull() ?: 0
            val full = parts.getOrNull(5)?.toIntOrNull() ?: 1
            return BoardState(squares, side, castling, ep, half, full)
        }

        fun startingPosition(): BoardState =
            fromFen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")!!
    }
}

data class ScoredMove(
    val move: ChessMove,
    val centipawns: Int? = null,
    val mateIn: Int? = null,
    val depth: Int = 0,
    val pv: List<String> = emptyList(),
    val frenchSan: String = move.readableArrow
) {
    /** Compact evaluation string from White's standard perspective (+1.8, -2.4, M2, -M3). */
    fun formatEval(sideToMove: PieceColor): String {
        val sign = if (sideToMove == PieceColor.WHITE) 1 else -1
        if (mateIn != null) {
            val whiteMate = mateIn * sign
            return if (whiteMate > 0) "M$whiteMate" else "-M${-whiteMate}"
        }
        val cp = (centipawns ?: 0) * sign
        val pawns = cp / 100.0
        return if (cp >= 0) String.format("+%.1f", pawns) else String.format("%.1f", pawns)
    }

    /** Plain French evaluation label easy to understand for any player (White or Black). */
    fun formatFrenchAdvantage(sideToMove: PieceColor): String {
        val sign = if (sideToMove == PieceColor.WHITE) 1 else -1
        if (mateIn != null) {
            val moves = abs(mateIn)
            val winningSide = if (mateIn * sign > 0) "Blancs" else "Noirs"
            return "Mat en $moves ($winningSide)"
        }
        val whiteCp = (centipawns ?: 0) * sign
        if (abs(whiteCp) < 35) return "Égalité"
        val pawns = abs(whiteCp) / 100.0
        val leader = if (whiteCp > 0) "Blancs" else "Noirs"
        return String.format("%s +%.1f", leader, pawns)
    }

    /** Normalized White advantage in [0f, 1f] for evaluation bar. */
    fun whiteAdvantageRatio(sideToMove: PieceColor): Float {
        val sign = if (sideToMove == PieceColor.WHITE) 1 else -1
        if (mateIn != null) {
            return if (mateIn * sign > 0) 0.98f else 0.02f
        }
        val cp = ((centipawns ?: 0) * sign).toFloat()
        val normalized = 1f / (1f + kotlin.math.exp(-cp / 250f))
        return normalized.coerceIn(0.03f, 0.97f)
    }
}

data class EngineAnalysis(
    val fen: String,
    val sideToMove: PieceColor,
    val bestMove: ScoredMove?,
    val secondaryMove: ScoredMove? = null,
    val continuationFrench: String = "",
    val movingPiece: Piece? = null,
    val isCapture: Boolean = false,
    val isCheck: Boolean = false
)
