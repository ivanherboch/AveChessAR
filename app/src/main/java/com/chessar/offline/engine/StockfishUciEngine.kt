package com.chessar.offline.engine

import android.content.Context
import com.chessar.offline.chess.BoardState
import com.chessar.offline.chess.ChessMove
import com.chessar.offline.chess.ChessRules
import com.chessar.offline.chess.EngineAnalysis
import com.chessar.offline.chess.ScoredMove
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.BufferedReader
import java.io.BufferedWriter
import java.io.File
import java.io.InputStreamReader
import java.io.OutputStreamWriter

interface UciTransport {
    fun start(): Boolean
    fun sendCommand(cmd: String)
    fun readLine(): String?
    fun stop()
}

class NativeStockfishTransport : UciTransport {
    override fun start(): Boolean {
        StockfishNative.ensureLoaded()
        return StockfishNative.nativeStart()
    }

    override fun sendCommand(cmd: String) = StockfishNative.nativeSendCommand(cmd)
    override fun readLine(): String? = StockfishNative.nativeReadLine()
    override fun stop() = StockfishNative.nativeStop()
}

class ProcessUciTransport(private val binaryPath: String, private val workDir: File? = null) : UciTransport {
    private var process: Process? = null
    private var writer: BufferedWriter? = null
    private var reader: BufferedReader? = null

    override fun start(): Boolean {
        val pb = ProcessBuilder(binaryPath).redirectErrorStream(true)
        if (workDir != null) pb.directory(workDir)
        val p = pb.start()
        process = p
        writer = BufferedWriter(OutputStreamWriter(p.outputStream))
        reader = BufferedReader(InputStreamReader(p.inputStream))
        return true
    }

    override fun sendCommand(cmd: String) {
        writer?.apply {
            write(cmd)
            newLine()
            flush()
        }
    }

    override fun readLine(): String? = reader?.readLine()

    override fun stop() {
        runCatching { sendCommand("quit") }
        runCatching { process?.destroy() }
        process = null
    }
}

/**
 * Offline Stockfish 17 UCI driver.
 * Supports fast search interruption via [requestStop] so switching White <-> Black is instant.
 */
class StockfishUciEngine(
    private val transport: UciTransport = NativeStockfishTransport()
) {
    private val mutex = Mutex()
    @Volatile
    private var initialized = false
    @Volatile
    private var searching = false

    companion object {
        const val BIG_NET = "nn-1111cefa1111.nnue"
        const val SMALL_NET = "nn-37f18f62d772.nnue"

        fun extractNnueFiles(context: Context): Pair<File, File> {
            val dir = File(context.filesDir, "stockfish").apply { mkdirs() }
            val big = extractAssetIfMissing(context, "stockfish/$BIG_NET", File(dir, BIG_NET))
            val small = extractAssetIfMissing(context, "stockfish/$SMALL_NET", File(dir, SMALL_NET))
            return big to small
        }

        private fun extractAssetIfMissing(context: Context, assetPath: String, target: File): File {
            if (target.exists() && target.length() > 1024) return target
            val tmp = File(target.parentFile, "${target.name}.tmp")
            context.assets.open(assetPath).use { input ->
                tmp.outputStream().use { output ->
                    input.copyTo(output, bufferSize = 65536)
                }
            }
            tmp.renameTo(target)
            return target
        }
    }

    suspend fun initialize(
        bigNetPath: String? = null,
        smallNetPath: String? = null,
        threads: Int = 2,
        hashMb: Int = 32,
        multiPv: Int = 2
    ): Boolean = withContext(Dispatchers.IO) {
        mutex.withLock {
            if (initialized) return@withLock true
            if (!transport.start()) return@withLock false

            transport.sendCommand("uci")
            if (!waitForToken("uciok")) return@withLock false

            transport.sendCommand("setoption name Threads value $threads")
            transport.sendCommand("setoption name Hash value $hashMb")
            transport.sendCommand("setoption name MultiPV value $multiPv")
            if (!bigNetPath.isNullOrBlank()) {
                transport.sendCommand("setoption name EvalFile value $bigNetPath")
            }
            if (!smallNetPath.isNullOrBlank()) {
                transport.sendCommand("setoption name EvalFileSmall value $smallNetPath")
            }

            transport.sendCommand("isready")
            initialized = waitForToken("readyok")
            initialized
        }
    }

    /** Immediately interrupts any active Stockfish search so a new turn/position starts right away. */
    fun requestStop() {
        if (initialized && searching) {
            runCatching { transport.sendCommand("stop") }
        }
    }

    suspend fun analyzePosition(
        board: BoardState,
        moveTimeMs: Int = 350
    ): EngineAnalysis? = withContext(Dispatchers.IO) {
        if (!ChessRules.isPositionValidForEngine(board)) return@withContext null
        val fen = board.toFen()

        mutex.withLock {
            if (!initialized) return@withLock null
            searching = true
            try {
                transport.sendCommand("position fen $fen")
                transport.sendCommand("go movetime $moveTimeMs")

                val pvMap = mutableMapOf<Int, ScoredMove>()
                var bestMoveUci: String? = null

                while (true) {
                    val line = transport.readLine() ?: break
                    if (line.startsWith("info ")) {
                        parseInfoLine(line)?.let { (pvIdx, scored) ->
                            pvMap[pvIdx] = scored
                        }
                    } else if (line.startsWith("bestmove ")) {
                        val tokens = line.split(" ")
                        if (tokens.size >= 2 && tokens[1] != "(none)") {
                            bestMoveUci = tokens[1]
                        }
                        break
                    }
                }

                val rawBest = pvMap[1] ?: bestMoveUci?.let { ChessMove.fromUci(it)?.let { m -> ScoredMove(m) } }
                val bestScored = rawBest?.let {
                    it.copy(frenchSan = ChessRules.formatFrenchSan(board, it.move))
                }
                val secondary = pvMap[2]
                    ?.takeIf { it.move != bestScored?.move }
                    ?.let { it.copy(frenchSan = ChessRules.formatFrenchSan(board, it.move)) }

                val continuation = bestScored?.let { ChessRules.formatFrenchPv(board, it.pv, maxPlies = 4) } ?: ""
                val movingPiece = bestScored?.let { board[it.move.from] }
                val isCapture = bestScored?.let {
                    board[it.move.to] != null ||
                        (movingPiece?.type == com.chessar.offline.chess.PieceType.PAWN && it.move.from.file != it.move.to.file)
                } ?: false
                val isCheck = bestScored?.let {
                    val after = ChessRules.applyMove(board, it.move)
                    ChessRules.isInCheck(after, board.sideToMove.opposite())
                } ?: false

                EngineAnalysis(
                    fen = fen,
                    sideToMove = board.sideToMove,
                    bestMove = bestScored,
                    secondaryMove = secondary,
                    continuationFrench = continuation,
                    movingPiece = movingPiece,
                    isCapture = isCapture,
                    isCheck = isCheck
                )
            } finally {
                searching = false
            }
        }
    }

    fun close() {
        runCatching { transport.stop() }
        initialized = false
        searching = false
    }

    private fun waitForToken(expected: String): Boolean {
        var guard = 0
        while (guard++ < 5000) {
            val line = transport.readLine() ?: return false
            if (line.trim() == expected) return true
        }
        return false
    }

    internal fun parseInfoLine(line: String): Pair<Int, ScoredMove>? {
        val tokens = line.split(Regex("\\s+"))
        var depth = 0
        var multiPv = 1
        var cp: Int? = null
        var mate: Int? = null
        var pvStart = -1

        var i = 1
        while (i < tokens.size) {
            when (tokens[i]) {
                "depth" -> if (i + 1 < tokens.size) { depth = tokens[i + 1].toIntOrNull() ?: 0; i += 2 } else i++
                "multipv" -> if (i + 1 < tokens.size) { multiPv = tokens[i + 1].toIntOrNull() ?: 1; i += 2 } else i++
                "score" -> {
                    if (i + 2 < tokens.size) {
                        when (tokens[i + 1]) {
                            "cp" -> cp = tokens[i + 2].toIntOrNull()
                            "mate" -> mate = tokens[i + 2].toIntOrNull()
                        }
                        i += 3
                    } else i++
                }
                "pv" -> {
                    pvStart = i + 1
                    break
                }
                else -> i++
            }
        }

        if (pvStart == -1 || pvStart >= tokens.size) return null
        val pvMoves = tokens.subList(pvStart, tokens.size)
        val firstMove = ChessMove.fromUci(pvMoves.first()) ?: return null
        return multiPv to ScoredMove(
            move = firstMove,
            centipawns = cp,
            mateIn = mate,
            depth = depth,
            pv = pvMoves
        )
    }
}
