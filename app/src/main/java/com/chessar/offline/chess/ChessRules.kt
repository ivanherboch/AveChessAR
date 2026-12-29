package com.chessar.offline.chess

import kotlin.math.abs

/**
 * Pure-Kotlin chess rules engine used for:
 * - Validating reconstructed FEN positions before sending them to Stockfish
 * - Detecting if a King is in check (which also disambiguates side-to-move)
 * - Generating legal moves and detecting single-move transitions on the physical board
 */
object ChessRules {

    fun findKing(board: BoardState, color: PieceColor): Square? {
        for (i in 0 until 64) {
            val p = board.squares[i]
            if (p != null && p.color == color && p.type == PieceType.KING) {
                return Square.fromIndex(i)
            }
        }
        return null
    }

    fun isSquareAttacked(board: BoardState, target: Square, byColor: PieceColor): Boolean {
        val tf = target.file
        val tr = target.rank

        // Pawn attacks
        val pawnSourceRank = if (byColor == PieceColor.WHITE) tr - 1 else tr + 1
        if (pawnSourceRank in 0..7) {
            for (df in intArrayOf(-1, 1)) {
                val pf = tf + df
                if (pf in 0..7) {
                    val p = board[pf, pawnSourceRank]
                    if (p != null && p.color == byColor && p.type == PieceType.PAWN) return true
                }
            }
        }

        // Knight attacks
        val knightOffsets = arrayOf(
            intArrayOf(-2, -1), intArrayOf(-2, 1), intArrayOf(-1, -2), intArrayOf(-1, 2),
            intArrayOf(1, -2), intArrayOf(1, 2), intArrayOf(2, -1), intArrayOf(2, 1)
        )
        for (off in knightOffsets) {
            val nf = tf + off[0]
            val nr = tr + off[1]
            if (nf in 0..7 && nr in 0..7) {
                val p = board[nf, nr]
                if (p != null && p.color == byColor && p.type == PieceType.KNIGHT) return true
            }
        }

        // King attacks
        for (df in -1..1) {
            for (dr in -1..1) {
                if (df == 0 && dr == 0) continue
                val kf = tf + df
                val kr = tr + dr
                if (kf in 0..7 && kr in 0..7) {
                    val p = board[kf, kr]
                    if (p != null && p.color == byColor && p.type == PieceType.KING) return true
                }
            }
        }

        // Orthogonal sliders (Rook, Queen)
        val orthoDirs = arrayOf(intArrayOf(1, 0), intArrayOf(-1, 0), intArrayOf(0, 1), intArrayOf(0, -1))
        for (d in orthoDirs) {
            var f = tf + d[0]
            var r = tr + d[1]
            while (f in 0..7 && r in 0..7) {
                val p = board[f, r]
                if (p != null) {
                    if (p.color == byColor && (p.type == PieceType.ROOK || p.type == PieceType.QUEEN)) {
                        return true
                    }
                    break
                }
                f += d[0]
                r += d[1]
            }
        }

        // Diagonal sliders (Bishop, Queen)
        val diagDirs = arrayOf(intArrayOf(1, 1), intArrayOf(1, -1), intArrayOf(-1, 1), intArrayOf(-1, -1))
        for (d in diagDirs) {
            var f = tf + d[0]
            var r = tr + d[1]
            while (f in 0..7 && r in 0..7) {
                val p = board[f, r]
                if (p != null) {
                    if (p.color == byColor && (p.type == PieceType.BISHOP || p.type == PieceType.QUEEN)) {
                        return true
                    }
                    break
                }
                f += d[0]
                r += d[1]
            }
        }

        return false
    }

    fun isInCheck(board: BoardState, color: PieceColor): Boolean {
        val kingSq = findKing(board, color) ?: return false
        return isSquareAttacked(board, kingSq, color.opposite())
    }

    fun inferCastlingRights(squares: List<Piece?>): String {
        val sb = StringBuilder()
        val wKing = squares[4] == Piece(PieceColor.WHITE, PieceType.KING) // e1
        if (wKing) {
            if (squares[7] == Piece(PieceColor.WHITE, PieceType.ROOK)) sb.append('K') // h1
            if (squares[0] == Piece(PieceColor.WHITE, PieceType.ROOK)) sb.append('Q') // a1
        }
        val bKing = squares[60] == Piece(PieceColor.BLACK, PieceType.KING) // e8
        if (bKing) {
            if (squares[63] == Piece(PieceColor.BLACK, PieceType.ROOK)) sb.append('k') // h8
            if (squares[56] == Piece(PieceColor.BLACK, PieceType.ROOK)) sb.append('q') // a8
        }
        return if (sb.isEmpty()) "-" else sb.toString()
    }

    /**
     * Checks basic legality required by Stockfish UCI:
     * - Exactly 1 White King and 1 Black King
     * - Kings are not adjacent
     * - No pawns on rank 1 or rank 8
     * - The side NOT to move cannot currently be in check
     */
    fun isPositionValidForEngine(board: BoardState): Boolean {
        var wKings = 0
        var bKings = 0
        var wKingSq: Square? = null
        var bKingSq: Square? = null

        for (i in 0 until 64) {
            val p = board.squares[i] ?: continue
            val sq = Square.fromIndex(i)
            if (p.type == PieceType.PAWN && (sq.rank == 0 || sq.rank == 7)) return false
            if (p.type == PieceType.KING) {
                if (p.color == PieceColor.WHITE) {
                    wKings++
                    wKingSq = sq
                } else {
                    bKings++
                    bKingSq = sq
                }
            }
        }
        if (wKings != 1 || bKings != 1 || wKingSq == null || bKingSq == null) return false
        if (abs(wKingSq.file - bKingSq.file) <= 1 && abs(wKingSq.rank - bKingSq.rank) <= 1) return false

        // Opponent king cannot already be in check on our turn
        if (isInCheck(board, board.sideToMove.opposite())) return false
        return true
    }

    fun applyMove(board: BoardState, move: ChessMove): BoardState {
        val next = board.squares.toMutableList()
        val moving = next[move.from.index] ?: return board
        next[move.from.index] = null

        // Castling rook shift
        if (moving.type == PieceType.KING && abs(move.to.file - move.from.file) == 2) {
            val rank = move.from.rank
            if (move.to.file == 6) {
                next[rank * 8 + 5] = next[rank * 8 + 7]
                next[rank * 8 + 7] = null
            } else if (move.to.file == 2) {
                next[rank * 8 + 3] = next[rank * 8 + 0]
                next[rank * 8 + 0] = null
            }
        }

        // En passant capture
        if (moving.type == PieceType.PAWN && move.from.file != move.to.file && next[move.to.index] == null) {
            next[move.from.rank * 8 + move.to.file] = null
        }

        val placed = if (move.promotion != null) Piece(moving.color, move.promotion) else moving
        next[move.to.index] = placed

        val nextSide = board.sideToMove.opposite()
        return board.copy(
            squares = next,
            sideToMove = nextSide,
            castlingRights = inferCastlingRights(next),
            enPassant = "-",
            fullMoveNumber = if (board.sideToMove == PieceColor.BLACK) board.fullMoveNumber + 1 else board.fullMoveNumber
        )
    }

    /**
     * Generates all legal moves for [board.sideToMove].
     */
    fun generateLegalMoves(board: BoardState): List<ChessMove> {
        val color = board.sideToMove
        val pseudo = mutableListOf<ChessMove>()

        for (i in 0 until 64) {
            val piece = board.squares[i] ?: continue
            if (piece.color != color) continue
            val from = Square.fromIndex(i)

            when (piece.type) {
                PieceType.PAWN -> generatePawnMoves(board, from, color, pseudo)
                PieceType.KNIGHT -> generateStepMoves(
                    board, from, color,
                    arrayOf(
                        intArrayOf(-2, -1), intArrayOf(-2, 1), intArrayOf(-1, -2), intArrayOf(-1, 2),
                        intArrayOf(1, -2), intArrayOf(1, 2), intArrayOf(2, -1), intArrayOf(2, 1)
                    ),
                    pseudo
                )
                PieceType.BISHOP -> generateSliderMoves(
                    board, from, color,
                    arrayOf(intArrayOf(1, 1), intArrayOf(1, -1), intArrayOf(-1, 1), intArrayOf(-1, -1)),
                    pseudo
                )
                PieceType.ROOK -> generateSliderMoves(
                    board, from, color,
                    arrayOf(intArrayOf(1, 0), intArrayOf(-1, 0), intArrayOf(0, 1), intArrayOf(0, -1)),
                    pseudo
                )
                PieceType.QUEEN -> generateSliderMoves(
                    board, from, color,
                    arrayOf(
                        intArrayOf(1, 0), intArrayOf(-1, 0), intArrayOf(0, 1), intArrayOf(0, -1),
                        intArrayOf(1, 1), intArrayOf(1, -1), intArrayOf(-1, 1), intArrayOf(-1, -1)
                    ),
                    pseudo
                )
                PieceType.KING -> {
                    generateStepMoves(
                        board, from, color,
                        arrayOf(
                            intArrayOf(-1, -1), intArrayOf(-1, 0), intArrayOf(-1, 1),
                            intArrayOf(0, -1), intArrayOf(0, 1),
                            intArrayOf(1, -1), intArrayOf(1, 0), intArrayOf(1, 1)
                        ),
                        pseudo
                    )
                    generateCastlingMoves(board, from, color, pseudo)
                }
            }
        }

        return pseudo.filter { move ->
            val after = applyMove(board, move)
            !isInCheck(after, color)
        }
    }

    /**
     * Detects if [afterSquares] matches the result of playing a single legal move from [before].
     * Used during live tracking to automatically advance the side-to-move when a physical move is played.
     */
    fun detectPlayedMove(before: BoardState, afterSquares: List<Piece?>): ChessMove? {
        if (before.squares == afterSquares) return null
        val legal = generateLegalMoves(before)
        for (move in legal) {
            val candidate = applyMove(before, move)
            if (candidate.squares == afterSquares) return move
        }
        return null
    }

    /**
     * Formats a legal move into authentic French Standard Algebraic Notation (e.g. "Dh5+", "Cf3", "exd5", "O-O", "Te8#").
     */
    fun formatFrenchSan(board: BoardState, move: ChessMove): String {
        val moving = board[move.from] ?: return move.readableArrow

        // Castling
        if (moving.type == PieceType.KING && abs(move.to.file - move.from.file) == 2) {
            val base = if (move.to.file == 6) "O-O" else "O-O-O"
            return base + checkSuffix(board, move)
        }

        val isEnPassant = moving.type == PieceType.PAWN && move.from.file != move.to.file && board[move.to] == null
        val isCapture = board[move.to] != null || isEnPassant

        val sb = StringBuilder()
        if (moving.type == PieceType.PAWN) {
            if (isCapture) {
                sb.append('a' + move.from.file).append('x')
            }
            sb.append(move.to.algebraic)
            if (move.promotion != null) {
                sb.append('=').append(move.promotion.frenchLetter.ifEmpty { "D" })
            }
        } else {
            sb.append(moving.type.frenchLetter)
            // Disambiguate if another piece of same color & type can reach move.to
            val ambiguous = generateLegalMoves(board).filter {
                it.to == move.to && it.from != move.from && board[it.from] == moving
            }
            if (ambiguous.isNotEmpty()) {
                val sameFile = ambiguous.any { it.from.file == move.from.file }
                val sameRank = ambiguous.any { it.from.rank == move.from.rank }
                if (!sameFile) {
                    sb.append('a' + move.from.file)
                } else if (!sameRank) {
                    sb.append(move.from.rank + 1)
                } else {
                    sb.append(move.from.algebraic)
                }
            }
            if (isCapture) sb.append('x')
            sb.append(move.to.algebraic)
        }

        sb.append(checkSuffix(board, move))
        return sb.toString()
    }

    /** Formats the upcoming continuation moves (after the first move) into a concise French SAN string. */
    fun formatFrenchPv(board: BoardState, pvUci: List<String>, maxPlies: Int = 4): String {
        if (pvUci.size <= 1) return ""
        var cur = board
        val first = ChessMove.fromUci(pvUci[0]) ?: return ""
        cur = applyMove(cur, first)

        val parts = ArrayList<String>(maxPlies - 1)
        val limit = minOf(pvUci.size, maxPlies)
        for (i in 1 until limit) {
            val m = ChessMove.fromUci(pvUci[i]) ?: break
            if (cur[m.from] == null) break
            parts.add(formatFrenchSan(cur, m))
            cur = applyMove(cur, m)
        }
        return parts.joinToString(" → ")
    }

    private fun checkSuffix(board: BoardState, move: ChessMove): String {
        val after = applyMove(board, move)
        if (!isInCheck(after, after.sideToMove)) return ""
        val replies = generateLegalMoves(after)
        return if (replies.isEmpty()) "#" else "+"
    }

    private fun generatePawnMoves(
        board: BoardState,
        from: Square,
        color: PieceColor,
        out: MutableList<ChessMove>
    ) {
        val dir = if (color == PieceColor.WHITE) 1 else -1
        val startRank = if (color == PieceColor.WHITE) 1 else 6
        val promoRank = if (color == PieceColor.WHITE) 7 else 0

        val oneRank = from.rank + dir
        if (oneRank in 0..7 && board[from.file, oneRank] == null) {
            addPawnMove(from, Square(from.file, oneRank), promoRank, out)
            val twoRank = from.rank + 2 * dir
            if (from.rank == startRank && board[from.file, twoRank] == null) {
                out.add(ChessMove(from, Square(from.file, twoRank)))
            }
        }

        for (df in intArrayOf(-1, 1)) {
            val cf = from.file + df
            if (cf in 0..7 && oneRank in 0..7) {
                val target = board[cf, oneRank]
                if (target != null && target.color == color.opposite()) {
                    addPawnMove(from, Square(cf, oneRank), promoRank, out)
                }
            }
        }
    }

    private fun addPawnMove(from: Square, to: Square, promoRank: Int, out: MutableList<ChessMove>) {
        if (to.rank == promoRank) {
            out.add(ChessMove(from, to, PieceType.QUEEN))
            out.add(ChessMove(from, to, PieceType.ROOK))
            out.add(ChessMove(from, to, PieceType.BISHOP))
            out.add(ChessMove(from, to, PieceType.KNIGHT))
        } else {
            out.add(ChessMove(from, to))
        }
    }

    private fun generateStepMoves(
        board: BoardState,
        from: Square,
        color: PieceColor,
        offsets: Array<IntArray>,
        out: MutableList<ChessMove>
    ) {
        for (off in offsets) {
            val f = from.file + off[0]
            val r = from.rank + off[1]
            if (f !in 0..7 || r !in 0..7) continue
            val target = board[f, r]
            if (target == null || target.color != color) {
                out.add(ChessMove(from, Square(f, r)))
            }
        }
    }

    private fun generateSliderMoves(
        board: BoardState,
        from: Square,
        color: PieceColor,
        dirs: Array<IntArray>,
        out: MutableList<ChessMove>
    ) {
        for (d in dirs) {
            var f = from.file + d[0]
            var r = from.rank + d[1]
            while (f in 0..7 && r in 0..7) {
                val target = board[f, r]
                if (target == null) {
                    out.add(ChessMove(from, Square(f, r)))
                } else {
                    if (target.color != color) out.add(ChessMove(from, Square(f, r)))
                    break
                }
                f += d[0]
                r += d[1]
            }
        }
    }

    private fun generateCastlingMoves(
        board: BoardState,
        from: Square,
        color: PieceColor,
        out: MutableList<ChessMove>
    ) {
        val rank = if (color == PieceColor.WHITE) 0 else 7
        if (from.file != 4 || from.rank != rank) return
        if (isInCheck(board, color)) return

        val kChar = if (color == PieceColor.WHITE) 'K' else 'k'
        val qChar = if (color == PieceColor.WHITE) 'Q' else 'q'

        if (kChar in board.castlingRights &&
            board[5, rank] == null && board[6, rank] == null &&
            !isSquareAttacked(board, Square(5, rank), color.opposite()) &&
            !isSquareAttacked(board, Square(6, rank), color.opposite())
        ) {
            out.add(ChessMove(from, Square(6, rank)))
        }

        if (qChar in board.castlingRights &&
            board[3, rank] == null && board[2, rank] == null && board[1, rank] == null &&
            !isSquareAttacked(board, Square(3, rank), color.opposite()) &&
            !isSquareAttacked(board, Square(2, rank), color.opposite())
        ) {
            out.add(ChessMove(from, Square(2, rank)))
        }
    }
}
