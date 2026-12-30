package com.chessar.offline.vision

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Shader
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import androidx.core.net.toUri
import com.chessar.offline.chess.BoardState
import com.chessar.offline.chess.ChessMove
import com.chessar.offline.chess.EngineAnalysis
import com.chessar.offline.chess.PieceColor
import com.chessar.offline.chess.PieceType
import com.chessar.offline.chess.Square
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.sin

data class SavedArPhoto(
    val fileName: String,
    val uri: Uri?
)

/**
 * Full-Scene HD Augmented Reality Photo Compositor.
 * Composites onto the live HD camera frame:
 * 1. The tracked 3D chessboard overlay (board border, square halos, virtual 3D chess pieces when
 *    on an empty board, 3D parabolic Stockfish move arrow + cast shadow, and French SAN badge),
 * 2. All 100%-opaque 3D crimson AR hats on every detected human in the frame,
 * and saves directly into the Android Gallery (`Pictures/AveChessAR/`).
 */
object ArPhotoCompositor {

    fun saveFullArPhoto(
        context: Context,
        cameraBitmap: Bitmap,
        heads: List<DetectedHead>,
        boardCorners: BoardCorners? = null,
        analysis: EngineAnalysis? = null,
        isSimulatedBoard: Boolean = false,
        simulatedBoard: BoardState? = null,
        showAlternativeMove: Boolean = false
    ): SavedArPhoto? {
        val output = cameraBitmap.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(output)
        val imgW = output.width.toFloat()
        val imgH = output.height.toFloat()

        // 1. Draw 3D Chess AR scene if a board is visible in the frame
        if (boardCorners != null) {
            val proj = BoardProjection.fromCorners(boardCorners, output.width, output.height)
            if (proj != null) {
                drawBoardSceneOnCanvas(
                    canvas = canvas,
                    corners = boardCorners,
                    projection = proj,
                    analysis = analysis,
                    isSimulatedBoard = isSimulatedBoard,
                    simulatedBoard = simulatedBoard,
                    showAlternativeMove = showAlternativeMove
                )
            }
        }

        // 2. Draw 100%-opaque 3D crimson AR hats on every detected human (depth-sorted far-to-near)
        for (head in heads.sortedBy { it.width }) {
            drawRedHatOnCanvas(canvas, head, imgW, imgH)
        }

        val timestamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val fileName = "AveChessAR_$timestamp.jpg"

        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val values = ContentValues().apply {
                    put(MediaStore.Images.Media.DISPLAY_NAME, fileName)
                    put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                    put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/AveChessAR")
                    put(MediaStore.Images.Media.IS_PENDING, 1)
                }
                val resolver = context.contentResolver
                val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                    ?: return null
                resolver.openOutputStream(uri)?.use { stream ->
                    output.compress(Bitmap.CompressFormat.JPEG, 95, stream)
                }
                values.clear()
                values.put(MediaStore.Images.Media.IS_PENDING, 0)
                resolver.update(uri, values, null, null)
                SavedArPhoto(fileName, uri)
            } else {
                val dir = File(
                    context.getExternalFilesDir(Environment.DIRECTORY_PICTURES),
                    "AveChessAR"
                ).apply { mkdirs() }
                val file = File(dir, fileName)
                FileOutputStream(file).use { stream ->
                    output.compress(Bitmap.CompressFormat.JPEG, 95, stream)
                }
                SavedArPhoto(fileName, file.toUri())
            }
        } catch (_: Exception) {
            null
        } finally {
            output.recycle()
        }
    }

    private fun drawBoardSceneOnCanvas(
        canvas: Canvas,
        corners: BoardCorners,
        projection: BoardProjection,
        analysis: EngineAnalysis?,
        isSimulatedBoard: Boolean,
        simulatedBoard: BoardState?,
        showAlternativeMove: Boolean
    ) {
        val paint = Paint(Paint.ANTI_ALIAS_FLAG)

        // Outer board frame
        val pts = corners.asOrderedList()
        val borderPath = Path().apply {
            moveTo(pts[0].x, pts[0].y)
            lineTo(pts[1].x, pts[1].y)
            lineTo(pts[2].x, pts[2].y)
            lineTo(pts[3].x, pts[3].y)
            close()
        }
        paint.style = Paint.Style.STROKE
        paint.strokeWidth = if (isSimulatedBoard) 3.5f else 2.5f
        paint.color = if (isSimulatedBoard) Color.argb(170, 56, 189, 248) else Color.argb(95, 255, 255, 255)
        canvas.drawPath(borderPath, paint)

        val best = analysis?.bestMove
        val accentInt = if (best?.mateIn != null) 0xFFF59E0B.toInt() else 0xFF22C55E.toInt()

        if (best != null) {
            drawSquareHaloOnCanvas(canvas, projection, best.move.from, 0xFF38BDF8.toInt())
            drawSquareHaloOnCanvas(canvas, projection, best.move.to, accentInt)
        }

        if (isSimulatedBoard && simulatedBoard != null) {
            drawVirtualPiecesOnCanvas(canvas, projection, simulatedBoard)
        }

        val secondary = analysis?.secondaryMove
        if (showAlternativeMove && secondary != null) {
            draw3DMoveArcOnCanvas(canvas, projection, secondary.move, 0xFF38BDF8.toInt(), 0.95f, 7f)
        }

        if (best != null) {
            val peak = if (isSimulatedBoard) 1.95f else 1.6f
            draw3DMoveArcOnCanvas(canvas, projection, best.move, accentInt, peak, 12f)
            val (tx, ty) = projection.squareCenterBoard(best.move.to)
            val badgePt = projection.project3D(tx, ty, if (isSimulatedBoard) 1.65f else 1.35f)
            val label = "${best.frenchSan} (${best.move.readableArrow})"
            drawBadgeOnCanvas(canvas, label, badgePt.x, badgePt.y, accentInt)
        }
    }

    private fun drawSquareHaloOnCanvas(canvas: Canvas, proj: BoardProjection, sq: Square, colorInt: Int) {
        val q = proj.squareQuad(sq)
        val path = Path().apply {
            moveTo(q[0].x, q[0].y); lineTo(q[1].x, q[1].y); lineTo(q[2].x, q[2].y); lineTo(q[3].x, q[3].y); close()
        }
        val r = Color.red(colorInt); val g = Color.green(colorInt); val b = Color.blue(colorInt)
        val p = Paint(Paint.ANTI_ALIAS_FLAG)
        p.style = Paint.Style.FILL
        p.color = Color.argb(72, r, g, b)
        canvas.drawPath(path, p)
        p.style = Paint.Style.STROKE
        p.strokeWidth = 4f
        p.color = Color.argb(230, r, g, b)
        canvas.drawPath(path, p)
    }

    private fun drawVirtualPiecesOnCanvas(canvas: Canvas, proj: BoardProjection, board: BoardState) {
        data class Item(
            val symbol: String,
            val isWhite: Boolean,
            val basePt: Point2D,
            val topPt: Point2D,
            val crownPt: Point2D,
            val rx: Float,
            val ry: Float
        )
        val items = ArrayList<Item>(32)
        for (idx in 0 until 64) {
            val piece = board.squares[idx] ?: continue
            val sq = Square.fromIndex(idx)
            val (bx, by) = proj.squareCenterBoard(sq)
            val quad = proj.squareQuad(sq)
            val sqW = hypot((quad[1].x - quad[0].x).toDouble(), (quad[1].y - quad[0].y).toDouble()).toFloat()
            val sqH = hypot((quad[3].x - quad[0].x).toDouble(), (quad[3].y - quad[0].y).toDouble()).toFloat()
            val hz = when (piece.type) {
                PieceType.KING -> 0.85f
                PieceType.QUEEN -> 0.78f
                PieceType.BISHOP -> 0.68f
                PieceType.ROOK, PieceType.KNIGHT -> 0.60f
                PieceType.PAWN -> 0.45f
            }
            items.add(
                Item(
                    symbol = piece.unicodeSymbol,
                    isWhite = piece.color == PieceColor.WHITE,
                    basePt = proj.projectFlat(bx, by),
                    topPt = proj.project3D(bx, by, 0.24f),
                    crownPt = proj.project3D(bx, by, hz),
                    rx = (sqW * 0.34f).coerceIn(10f, 54f),
                    ry = (sqH * 0.22f).coerceIn(6f, 34f)
                )
            )
        }
        items.sortBy { it.basePt.y }

        val paint = Paint(Paint.ANTI_ALIAS_FLAG)
        val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            isFakeBoldText = true
            textAlign = Paint.Align.CENTER
        }

        for (it in items) {
            val sideCol = if (it.isWhite) 0xFFCBD5E1.toInt() else 0xFF1E293B.toInt()
            val topCol = if (it.isWhite) 0xFFF8FAFC.toInt() else 0xFF334155.toInt()
            val rimCol = if (it.isWhite) 0xFF94A3B8.toInt() else 0xFFF59E0B.toInt()

            paint.style = Paint.Style.FILL
            paint.color = Color.argb(105, 0, 0, 0)
            canvas.drawOval(RectF(it.basePt.x - it.rx * 1.1f, it.basePt.y - it.ry * 0.9f, it.basePt.x + it.rx * 1.1f, it.basePt.y + it.ry * 1.05f), paint)

            paint.alpha = 255
            paint.color = sideCol
            val body = Path().apply {
                moveTo(it.basePt.x - it.rx, it.basePt.y)
                lineTo(it.topPt.x - it.rx * 0.85f, it.topPt.y)
                lineTo(it.topPt.x + it.rx * 0.85f, it.topPt.y)
                lineTo(it.basePt.x + it.rx, it.basePt.y)
                close()
            }
            canvas.drawPath(body, paint)
            canvas.drawOval(RectF(it.basePt.x - it.rx, it.basePt.y - it.ry, it.basePt.x + it.rx, it.basePt.y + it.ry), paint)

            paint.color = topCol
            val topRect = RectF(it.topPt.x - it.rx * 0.85f, it.topPt.y - it.ry * 0.85f, it.topPt.x + it.rx * 0.85f, it.topPt.y + it.ry * 0.85f)
            canvas.drawOval(topRect, paint)
            paint.style = Paint.Style.STROKE
            paint.strokeWidth = 2.2f
            paint.color = rimCol
            canvas.drawOval(topRect, paint)

            val br = (it.rx * 0.88f).coerceIn(11f, 36f)
            paint.style = Paint.Style.FILL
            paint.color = if (it.isWhite) 0xFFF8FAFC.toInt() else 0xFF0F172A.toInt()
            canvas.drawCircle(it.crownPt.x, it.crownPt.y, br, paint)
            paint.style = Paint.Style.STROKE
            paint.strokeWidth = 2.4f
            paint.color = rimCol
            canvas.drawCircle(it.crownPt.x, it.crownPt.y, br, paint)

            textPaint.color = if (it.isWhite) Color.rgb(15, 23, 42) else Color.rgb(254, 243, 199)
            textPaint.textSize = br * 1.45f
            val fm = textPaint.fontMetrics
            canvas.drawText(it.symbol, it.crownPt.x, it.crownPt.y - (fm.ascent + fm.descent) * 0.5f, textPaint)
        }
    }

    private fun draw3DMoveArcOnCanvas(
        canvas: Canvas,
        proj: BoardProjection,
        move: ChessMove,
        colorInt: Int,
        peakHeight: Float,
        strokeWidth: Float
    ) {
        val (fx, fy) = proj.squareCenterBoard(move.from)
        val (tx, ty) = proj.squareCenterBoard(move.to)
        val steps = 28

        val shadowPath = Path()
        for (i in 0..steps) {
            val t = i.toFloat() / steps
            val p = proj.projectFlat(fx + (tx - fx) * t, fy + (ty - fy) * t)
            if (i == 0) shadowPath.moveTo(p.x, p.y) else shadowPath.lineTo(p.x, p.y)
        }
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeCap = Paint.Cap.ROUND
            strokeJoin = Paint.Join.ROUND
        }
        paint.strokeWidth = strokeWidth * 0.9f
        paint.color = Color.argb(95, 0, 0, 0)
        canvas.drawPath(shadowPath, paint)

        val arcPts = ArrayList<Point2D>(steps + 1)
        val arcPath = Path()
        for (i in 0..steps) {
            val t = i.toFloat() / steps
            val p = proj.project3D(fx + (tx - fx) * t, fy + (ty - fy) * t, 4f * peakHeight * t * (1f - t))
            arcPts.add(p)
            if (i == 0) arcPath.moveTo(p.x, p.y) else arcPath.lineTo(p.x, p.y)
        }

        paint.alpha = 255
        paint.strokeWidth = strokeWidth
        paint.shader = LinearGradient(
            arcPts.first().x, arcPts.first().y, arcPts.last().x, arcPts.last().y,
            0xFF38BDF8.toInt(), colorInt, Shader.TileMode.CLAMP
        )
        canvas.drawPath(arcPath, paint)
        paint.shader = null

        val tip = arcPts.last()
        val prev = arcPts[max(0, arcPts.size - 3)]
        val angle = atan2(tip.y - prev.y, tip.x - prev.x)
        val headLen = strokeWidth * 2.5f
        val headPath = Path().apply {
            moveTo(tip.x, tip.y)
            lineTo(tip.x - headLen * cos(angle - 0.52f), tip.y - headLen * sin(angle - 0.52f))
            lineTo(tip.x - headLen * cos(angle + 0.52f), tip.y - headLen * sin(angle + 0.52f))
            close()
        }
        paint.style = Paint.Style.FILL
        paint.color = colorInt
        canvas.drawPath(headPath, paint)
    }

    private fun drawBadgeOnCanvas(canvas: Canvas, text: String, x: Float, y: Float, accentInt: Int) {
        val tp = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            textSize = 30f
            isFakeBoldText = true
            textAlign = Paint.Align.CENTER
        }
        val tw = tp.measureText(text)
        val rect = RectF(x - tw * 0.5f - 20f, y - 42f, x + tw * 0.5f + 20f, y + 12f)
        val bg = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            color = Color.argb(230, 15, 23, 42)
        }
        val border = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 3f
            color = accentInt
        }
        canvas.drawRoundRect(rect, 18f, 18f, bg)
        canvas.drawRoundRect(rect, 18f, 18f, border)
        canvas.drawText(text, x, y - 4f, tp)
    }

    private fun drawRedHatOnCanvas(canvas: Canvas, head: DetectedHead, imgW: Float, imgH: Float) {
        val cx = head.centerX
        val by = head.topY + head.height * 0.12f
        val cuffW = (head.width * 1.16f).coerceIn(18f, imgW * 0.82f)
        val cuffH = (cuffW * 0.27f).coerceAtLeast(5f)
        val hatH = (cuffW * 0.88f).coerceIn(14f, imgH * 0.44f)

        canvas.save()
        canvas.rotate(-head.rollDegrees, cx, by)

        val paint = Paint(Paint.ANTI_ALIAS_FLAG)

        // 1. Soft forehead contact shadow beneath the fluffy white fur cuff
        paint.style = Paint.Style.FILL
        paint.shader = null
        paint.color = Color.argb(76, 0, 0, 0)
        canvas.drawOval(
            RectF(cx - cuffW * 0.48f, by - cuffH * 0.04f, cx + cuffW * 0.48f, by + cuffH * 0.66f),
            paint
        )

        // 2. 100% OPAQUE sculpted crimson velvet Santa cone + drooping right fold
        val conePath = Path().apply {
            moveTo(cx - cuffW * 0.45f, by - cuffH * 0.05f)
            cubicTo(
                cx - cuffW * 0.50f, by - hatH * 0.64f,
                cx - cuffW * 0.26f, by - hatH * 1.02f,
                cx - cuffW * 0.02f, by - hatH * 0.96f
            )
            cubicTo(
                cx + cuffW * 0.28f, by - hatH * 0.92f,
                cx + cuffW * 0.57f, by - hatH * 0.56f,
                cx + cuffW * 0.64f, by - hatH * 0.12f
            )
            lineTo(cx + cuffW * 0.52f, by - hatH * 0.07f)
            quadTo(
                cx + cuffW * 0.44f, by - hatH * 0.36f,
                cx + cuffW * 0.35f, by - hatH * 0.48f
            )
            quadTo(
                cx + cuffW * 0.45f, by - hatH * 0.25f,
                cx + cuffW * 0.43f, by - cuffH * 0.05f
            )
            close()
        }
        paint.style = Paint.Style.FILL
        paint.alpha = 255
        paint.shader = LinearGradient(
            cx - cuffW * 0.50f, by, cx + cuffW * 0.65f, by,
            intArrayOf(0xFFB91C1C.toInt(), 0xFFEF4444.toInt(), 0xFFDC2626.toInt(), 0xFF881313.toInt()),
            null, Shader.TileMode.CLAMP
        )
        canvas.drawPath(conePath, paint)

        paint.shader = null
        paint.style = Paint.Style.STROKE
        paint.strokeJoin = Paint.Join.ROUND
        paint.strokeCap = Paint.Cap.ROUND
        paint.strokeWidth = (cuffW * 0.018f).coerceIn(1.1f, 4.2f)
        paint.color = 0xFF7F1D1D.toInt()
        canvas.drawPath(conePath, paint)

        // 2b. Fabric fold crease where the drooping tail bends over the cone
        val foldPath = Path().apply {
            moveTo(cx + cuffW * 0.10f, by - hatH * 0.64f)
            quadTo(
                cx + cuffW * 0.26f, by - hatH * 0.56f,
                cx + cuffW * 0.35f, by - hatH * 0.48f
            )
        }
        paint.strokeWidth = (cuffW * 0.024f).coerceIn(1.1f, 4.5f)
        paint.color = 0xFF7F1D1D.toInt()
        canvas.drawPath(foldPath, paint)

        // 2c. Soft velvet highlight along left arch
        val shinePath = Path().apply {
            moveTo(cx - cuffW * 0.31f, by - cuffH * 0.45f)
            quadTo(
                cx - cuffW * 0.34f, by - hatH * 0.55f,
                cx - cuffW * 0.12f, by - hatH * 0.80f
            )
        }
        paint.strokeWidth = (cuffW * 0.055f).coerceIn(1.2f, 7.5f)
        paint.color = Color.argb(62, 255, 255, 255)
        canvas.drawPath(shinePath, paint)

        // 3. 100% OPAQUE fluffy 3D snow-white fur cuff ("bordure en fourrure blanche") arching across forehead
        paint.style = Paint.Style.FILL
        paint.alpha = 255
        val numPuffs = 7
        for (pass in 0..2) {
            paint.color = when (pass) {
                0 -> 0xFF94A3B8.toInt()
                1 -> 0xFFE2E8F0.toInt()
                else -> Color.WHITE
            }
            for (i in 0 until numPuffs) {
                val u = i.toFloat() / (numPuffs - 1)
                val arch = 4f * u * (1f - u)
                val px = cx + (u - 0.5f) * cuffW * 0.84f
                val py = by - arch * cuffH * 0.22f
                val pr = cuffH * (0.48f + 0.08f * arch)
                val (dy, rScale) = when (pass) {
                    0 -> (cuffH * 0.07f) to 1.07f
                    1 -> (cuffH * 0.03f) to 0.98f
                    else -> (-cuffH * 0.05f) to 0.88f
                }
                canvas.drawCircle(px, py + dy, (pr * rScale).coerceAtLeast(1.4f), paint)
            }
        }

        // 4. 100% OPAQUE fluffy 3D snow-white pom-pom hanging in front at the drooping tip
        val pomX = cx + cuffW * 0.60f
        val pomY = by - hatH * 0.06f
        val pomR = (cuffW * 0.16f).coerceAtLeast(3.2f)
        paint.color = 0xFF94A3B8.toInt()
        canvas.drawCircle(pomX, pomY + pomR * 0.10f, pomR * 1.06f, paint)
        for (a in 0 until 8) {
            val rad = (a * Math.PI / 4.0)
            val ox = (cos(rad) * pomR * 0.34).toFloat()
            val oy = (sin(rad) * pomR * 0.34).toFloat()
            paint.color = if (oy > pomR * 0.06f) 0xFFE2E8F0.toInt() else Color.WHITE
            canvas.drawCircle(pomX + ox, pomY + oy, (pomR * 0.74f).coerceAtLeast(1.6f), paint)
        }
        paint.color = Color.WHITE
        canvas.drawCircle(pomX - pomR * 0.16f, pomY - pomR * 0.16f, (pomR * 0.58f).coerceAtLeast(1.2f), paint)

        canvas.restore()
    }
}
