package com.chessar.offline.ui.ar

import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.rotate
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.input.pointer.pointerInput
import com.chessar.offline.chess.BoardState
import com.chessar.offline.chess.ChessMove
import com.chessar.offline.chess.EngineAnalysis
import com.chessar.offline.chess.Piece
import com.chessar.offline.chess.PieceColor
import com.chessar.offline.chess.PieceType
import com.chessar.offline.chess.Square
import com.chessar.offline.vision.BoardCorners
import com.chessar.offline.vision.BoardProjection
import com.chessar.offline.vision.DetectedHead
import com.chessar.offline.vision.Point2D
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.sin

/**
 * Clean 60 FPS Augmented Reality overlay:
 * - Subtle outer border around the detected chessboard (full grid only during manual corner calibration)
 * - When the real board is empty: renders 32 depth-sorted 3D virtual chess pieces standing on the real squares!
 * - Ground halos on departure & arrival squares (Z = 0)
 * - Crisp 3D parabolic arrow arcing over pieces (Z > 0) with cast shadow (Z = 0) + floating label ("D1 → H5")
 */
@Composable
fun ArChessOverlay(
    corners: BoardCorners?,
    frameWidth: Int,
    frameHeight: Int,
    analysis: EngineAnalysis?,
    isSimulatedBoard: Boolean,
    simulatedBoard: BoardState?,
    detectedHeads: List<DetectedHead>,
    isManualCalibrationMode: Boolean,
    onManualCornerDrag: (Int, Point2D) -> Unit,
    modifier: Modifier = Modifier
) {
    val infiniteTransition = rememberInfiniteTransition(label = "ar_pulse")
    val pulsePhase by infiniteTransition.animateFloat(
        initialValue = 0f,
        targetValue = 1f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 1500, easing = LinearEasing),
            repeatMode = RepeatMode.Restart
        ),
        label = "pulsePhase"
    )

    var draggedCornerIdx by remember { mutableIntStateOf(-1) }

    Canvas(
        modifier = modifier
            .fillMaxSize()
            .pointerInput(isManualCalibrationMode, corners, frameWidth, frameHeight) {
                if (!isManualCalibrationMode || corners == null) return@pointerInput
                detectDragGestures(
                    onDragStart = { touch ->
                        val mapper = PreviewCoordinateMapper(frameWidth, frameHeight, size.width.toFloat(), size.height.toFloat())
                        val pts = corners.asOrderedList().map { mapper.imageToScreen(it) }
                        var bestIdx = -1
                        var bestDist = 110f
                        pts.forEachIndexed { idx, pt ->
                            val d = hypot(pt.x - touch.x, pt.y - touch.y)
                            if (d < bestDist) {
                                bestDist = d
                                bestIdx = idx
                            }
                        }
                        draggedCornerIdx = bestIdx
                    },
                    onDragEnd = { draggedCornerIdx = -1 },
                    onDragCancel = { draggedCornerIdx = -1 },
                    onDrag = { change, _ ->
                        if (draggedCornerIdx >= 0) {
                            change.consume()
                            val mapper = PreviewCoordinateMapper(frameWidth, frameHeight, size.width.toFloat(), size.height.toFloat())
                            val imgPt = mapper.screenToImage(change.position)
                            onManualCornerDrag(draggedCornerIdx, imgPt)
                        }
                    }
                )
            }
    ) {
        if (frameWidth <= 1 || frameHeight <= 1) return@Canvas
        val mapper = PreviewCoordinateMapper(frameWidth, frameHeight, size.width, size.height)

        // 0. Fun AR Red Hats on every detected human head (works with or without a chessboard in view!)
        for (head in detectedHeads) {
            drawRedArHat(head, mapper)
        }

        if (corners == null) return@Canvas
        val screenCorners = BoardCorners(
            a8 = mapper.imageToScreenPoint(corners.a8),
            h8 = mapper.imageToScreenPoint(corners.h8),
            h1 = mapper.imageToScreenPoint(corners.h1),
            a1 = mapper.imageToScreenPoint(corners.a1)
        )
        val projection = BoardProjection.fromCorners(screenCorners, size.width.toInt(), size.height.toInt())
            ?: return@Canvas

        // 1. Calibration mode vs normal outer frame
        if (isManualCalibrationMode) {
            drawPerspectiveGrid(projection)
            val labels = listOf("a8", "h8", "h1", "a1")
            screenCorners.asOrderedList().forEachIndexed { idx, pt ->
                val center = Offset(pt.x, pt.y)
                drawCircle(Color(0xFF0EA5E9).copy(alpha = 0.28f), radius = 36f, center = center)
                drawCircle(Color(0xFF38BDF8), radius = 15f, center = center)
                drawCircle(Color.White, radius = 6f, center = center)
                drawCornerLabel(labels[idx], center.x, center.y - 28f)
            }
            return@Canvas
        } else {
            drawBoardOuterBorder(screenCorners, isSimulatedBoard)
        }

        // 2. Ground halos (underneath virtual pieces & arrow)
        val best = analysis?.bestMove
        val accentColor = if (best?.mateIn != null) Color(0xFFF59E0B) else Color(0xFF22C55E)
        if (best != null) {
            drawSquareHalo(projection, best.move.from, Color(0xFF38BDF8))
            drawSquareHalo(projection, best.move.to, accentColor)
        }

        // 3. Fun mode: 3D virtual chess pieces standing on the real empty board (depth-sorted back-to-front)
        if (isSimulatedBoard && simulatedBoard != null) {
            drawSimulated3DPieces(projection, simulatedBoard)
        }

        // 4. Primary Stockfish recommended 3D move arrow
        if (best != null) {
            draw3DMoveArc(
                projection = projection,
                move = best.move,
                primaryColor = accentColor,
                glowColor = accentColor.copy(alpha = 0.32f),
                peakHeight = if (isSimulatedBoard) 1.95f else 1.6f,
                strokeWidth = 13f,
                pulsePhase = pulsePhase
            )

            val (tx, ty) = projection.squareCenterBoard(best.move.to)
            val badgeAnchor = projection.project3D(tx, ty, if (isSimulatedBoard) 1.65f else 1.35f)
            val badgeText = buildString {
                append(best.move.readableArrow)
                if (best.mateIn != null) append("  MAT")
                else if (analysis.isCheck) append("  +")
            }
            drawFloatingBadge(badgeText, badgeAnchor.x, badgeAnchor.y, accentColor)
        }
    }
}

private data class VirtualPieceRenderItem(
    val piece: Piece,
    val basePt: Point2D,
    val topPt: Point2D,
    val crownPt: Point2D,
    val radiusX: Float,
    val radiusY: Float
)

/**
 * Renders all pieces on an empty physical chessboard as 3D perspective tokens with ground shadow,
 * extruded pedestal cylinder, and floating chess emblem, depth-sorted from back to front.
 */
private fun DrawScope.drawSimulated3DPieces(projection: BoardProjection, board: BoardState) {
    val items = ArrayList<VirtualPieceRenderItem>(32)

    for (idx in 0 until 64) {
        val piece = board.squares[idx] ?: continue
        val sq = Square.fromIndex(idx)
        val (bx, by) = projection.squareCenterBoard(sq)
        val quad = projection.squareQuad(sq)
        val sqWidth = hypot((quad[1].x - quad[0].x).toDouble(), (quad[1].y - quad[0].y).toDouble()).toFloat()
        val sqHeight = hypot((quad[3].x - quad[0].x).toDouble(), (quad[3].y - quad[0].y).toDouble()).toFloat()

        val pieceHeightZ = when (piece.type) {
            PieceType.KING -> 0.85f
            PieceType.QUEEN -> 0.78f
            PieceType.BISHOP -> 0.68f
            PieceType.ROOK, PieceType.KNIGHT -> 0.60f
            PieceType.PAWN -> 0.45f
        }

        val basePt = projection.projectFlat(bx, by)
        val topPt = projection.project3D(bx, by, 0.22f)
        val crownPt = projection.project3D(bx, by, pieceHeightZ)

        items.add(
            VirtualPieceRenderItem(
                piece = piece,
                basePt = basePt,
                topPt = topPt,
                crownPt = crownPt,
                radiusX = (sqWidth * 0.34f).coerceIn(10f, 54f),
                radiusY = (sqHeight * 0.22f).coerceIn(6f, 34f)
            )
        )
    }

    // Painter's algorithm: draw farthest (smallest screen Y) pieces first
    items.sortBy { it.basePt.y }

    val textPaint = android.graphics.Paint().apply {
        isAntiAlias = true
        isFakeBoldText = true
        textAlign = android.graphics.Paint.Align.CENTER
    }

    for (item in items) {
        val isWhite = item.piece.color == PieceColor.WHITE
        val rx = item.radiusX
        val ry = item.radiusY

        // 1. Soft ground shadow on Z = 0
        drawOval(
            color = Color.Black.copy(alpha = 0.42f),
            topLeft = Offset(item.basePt.x - rx * 1.12f, item.basePt.y - ry * 0.9f),
            size = Size(rx * 2.24f, ry * 1.95f)
        )

        // 2. Extruded 3D cylindrical pedestal side
        val sideColor = if (isWhite) Color(0xFFCBD5E1) else Color(0xFF1E293B)
        val topColor = if (isWhite) Color(0xFFF8FAFC) else Color(0xFF334155)
        val rimColor = if (isWhite) Color(0xFF94A3B8) else Color(0xFFF59E0B)

        val bodyPath = Path().apply {
            moveTo(item.basePt.x - rx, item.basePt.y)
            lineTo(item.topPt.x - rx, item.topPt.y)
            lineTo(item.topPt.x + rx, item.topPt.y)
            lineTo(item.basePt.x + rx, item.basePt.y)
            close()
        }
        drawPath(bodyPath, color = sideColor)

        // Base ellipse
        drawOval(
            color = sideColor,
            topLeft = Offset(item.basePt.x - rx, item.basePt.y - ry),
            size = Size(rx * 2f, ry * 2f)
        )

        // Top cap ellipse
        drawOval(
            color = topColor,
            topLeft = Offset(item.topPt.x - rx, item.topPt.y - ry),
            size = Size(rx * 2f, ry * 2f)
        )
        drawOval(
            color = rimColor,
            topLeft = Offset(item.topPt.x - rx, item.topPt.y - ry),
            size = Size(rx * 2f, ry * 2f),
            style = Stroke(width = 2.2f)
        )

        // 3. Standing holographic chess piece glyph at Z = pieceHeightZ
        val badgeRadius = (rx * 0.88f).coerceIn(11f, 36f)
        val cx = item.crownPt.x
        val cy = item.crownPt.y

        // Subtle vertical stem connecting pedestal to standing emblem
        drawLine(
            color = rimColor.copy(alpha = 0.55f),
            start = Offset(item.topPt.x, item.topPt.y),
            end = Offset(cx, cy + badgeRadius * 0.6f),
            strokeWidth = 3f,
            cap = StrokeCap.Round
        )

        drawCircle(
            color = if (isWhite) Color(0xF2F8FAFC) else Color(0xF20F172A),
            radius = badgeRadius,
            center = Offset(cx, cy)
        )
        drawCircle(
            color = rimColor,
            radius = badgeRadius,
            center = Offset(cx, cy),
            style = Stroke(width = 2.4f)
        )

        textPaint.color = if (isWhite) android.graphics.Color.rgb(15, 23, 42) else android.graphics.Color.rgb(254, 243, 199)
        textPaint.textSize = badgeRadius * 1.45f
        val fm = textPaint.fontMetrics
        val baselineY = cy - (fm.ascent + fm.descent) * 0.5f
        drawContext.canvas.nativeCanvas.drawText(item.piece.unicodeSymbol, cx, baselineY, textPaint)
    }
}

private fun DrawScope.drawBoardOuterBorder(corners: BoardCorners, isSimulated: Boolean) {
    val pts = corners.asOrderedList()
    val path = Path().apply {
        moveTo(pts[0].x, pts[0].y)
        lineTo(pts[1].x, pts[1].y)
        lineTo(pts[2].x, pts[2].y)
        lineTo(pts[3].x, pts[3].y)
        close()
    }
    drawPath(
        path = path,
        color = if (isSimulated) Color(0xFF38BDF8).copy(alpha = 0.65f) else Color.White.copy(alpha = 0.35f),
        style = Stroke(width = if (isSimulated) 3.5f else 2.5f, join = StrokeJoin.Round)
    )
}

private fun DrawScope.drawPerspectiveGrid(projection: BoardProjection) {
    val lineColor = Color(0xFF38BDF8).copy(alpha = 0.65f)
    for (i in 0..8) {
        val vStart = projection.projectFlat(i.toFloat(), 0f)
        val vEnd = projection.projectFlat(i.toFloat(), 8f)
        drawLine(
            color = if (i == 0 || i == 8) Color(0xFF38BDF8) else lineColor,
            start = Offset(vStart.x, vStart.y),
            end = Offset(vEnd.x, vEnd.y),
            strokeWidth = if (i == 0 || i == 8) 3.5f else 1.4f
        )

        val hStart = projection.projectFlat(0f, i.toFloat())
        val hEnd = projection.projectFlat(8f, i.toFloat())
        drawLine(
            color = if (i == 0 || i == 8) Color(0xFF38BDF8) else lineColor,
            start = Offset(hStart.x, hStart.y),
            end = Offset(hEnd.x, hEnd.y),
            strokeWidth = if (i == 0 || i == 8) 3.5f else 1.4f
        )
    }
}

private fun DrawScope.drawSquareHalo(projection: BoardProjection, square: Square, color: Color) {
    val quad = projection.squareQuad(square)
    val path = Path().apply {
        moveTo(quad[0].x, quad[0].y)
        lineTo(quad[1].x, quad[1].y)
        lineTo(quad[2].x, quad[2].y)
        lineTo(quad[3].x, quad[3].y)
        close()
    }
    drawPath(path, color = color.copy(alpha = 0.28f))
    drawPath(path, color = color.copy(alpha = 0.90f), style = Stroke(width = 4.5f, join = StrokeJoin.Round))
}

private fun DrawScope.draw3DMoveArc(
    projection: BoardProjection,
    move: ChessMove,
    primaryColor: Color,
    glowColor: Color,
    peakHeight: Float,
    strokeWidth: Float,
    pulsePhase: Float
) {
    val (fx, fy) = projection.squareCenterBoard(move.from)
    val (tx, ty) = projection.squareCenterBoard(move.to)
    val steps = 28

    // Ground cast shadow (Z = 0)
    val shadowPath = Path()
    for (i in 0..steps) {
        val t = i.toFloat() / steps
        val p = projection.projectFlat(fx + (tx - fx) * t, fy + (ty - fy) * t)
        if (i == 0) shadowPath.moveTo(p.x, p.y) else shadowPath.lineTo(p.x, p.y)
    }
    drawPath(
        path = shadowPath,
        color = Color.Black.copy(alpha = 0.38f),
        style = Stroke(width = strokeWidth * 0.9f, cap = StrokeCap.Round)
    )

    // 3D Parabolic elevated arc
    val arcPoints = ArrayList<Offset>(steps + 1)
    for (i in 0..steps) {
        val t = i.toFloat() / steps
        val bx = fx + (tx - fx) * t
        val by = fy + (ty - fy) * t
        val bz = 4f * peakHeight * t * (1f - t)
        val projected = projection.project3D(bx, by, bz)
        arcPoints.add(Offset(projected.x, projected.y))
    }

    val arcPath = Path().apply {
        moveTo(arcPoints.first().x, arcPoints.first().y)
        for (i in 1 until arcPoints.size) {
            lineTo(arcPoints[i].x, arcPoints[i].y)
        }
    }

    drawPath(
        path = arcPath,
        color = glowColor,
        style = Stroke(width = strokeWidth * 2.1f, cap = StrokeCap.Round, join = StrokeJoin.Round)
    )

    drawPath(
        path = arcPath,
        brush = Brush.linearGradient(
            colors = listOf(Color(0xFF38BDF8), primaryColor),
            start = arcPoints.first(),
            end = arcPoints.last()
        ),
        style = Stroke(width = strokeWidth, cap = StrokeCap.Round, join = StrokeJoin.Round)
    )

    // Animated directional pulse
    val bx = fx + (tx - fx) * pulsePhase
    val by = fy + (ty - fy) * pulsePhase
    val bz = 4f * peakHeight * pulsePhase * (1f - pulsePhase)
    val pulsePt = projection.project3D(bx, by, bz)
    drawCircle(Color.White.copy(alpha = 0.45f), radius = strokeWidth * 1.4f, center = Offset(pulsePt.x, pulsePt.y))
    drawCircle(Color.White, radius = strokeWidth * 0.65f, center = Offset(pulsePt.x, pulsePt.y))

    // Arrowhead
    val tip = arcPoints.last()
    val prev = arcPoints[max(0, arcPoints.size - 3)]
    val angle = atan2(tip.y - prev.y, tip.x - prev.x)
    val headLen = strokeWidth * 2.6f
    val headSpread = 0.52f
    val left = Offset(tip.x - headLen * cos(angle - headSpread), tip.y - headLen * sin(angle - headSpread))
    val right = Offset(tip.x - headLen * cos(angle + headSpread), tip.y - headLen * sin(angle + headSpread))
    val headPath = Path().apply {
        moveTo(tip.x, tip.y)
        lineTo(left.x, left.y)
        lineTo(right.x, right.y)
        close()
    }
    drawPath(headPath, color = primaryColor)
    drawPath(headPath, color = Color.White.copy(alpha = 0.85f), style = Stroke(width = 2.5f))
}

private fun DrawScope.drawFloatingBadge(text: String, x: Float, y: Float, accent: Color) {
    val paintText = android.graphics.Paint().apply {
        color = android.graphics.Color.WHITE
        textSize = 36f
        isFakeBoldText = true
        isAntiAlias = true
        textAlign = android.graphics.Paint.Align.CENTER
    }
    val textWidth = paintText.measureText(text)
    val padH = 24f
    val padV = 14f
    val rect = android.graphics.RectF(
        x - textWidth * 0.5f - padH,
        y - 36f - padV,
        x + textWidth * 0.5f + padH,
        y + padV
    )

    val bgPaint = android.graphics.Paint().apply {
        color = android.graphics.Color.argb(225, 15, 23, 42)
        isAntiAlias = true
    }
    val borderPaint = android.graphics.Paint().apply {
        color = android.graphics.Color.rgb(
            (accent.red * 255).toInt(),
            (accent.green * 255).toInt(),
            (accent.blue * 255).toInt()
        )
        style = android.graphics.Paint.Style.STROKE
        strokeWidth = 3.5f
        isAntiAlias = true
    }

    drawContext.canvas.nativeCanvas.drawRoundRect(rect, 20f, 20f, bgPaint)
    drawContext.canvas.nativeCanvas.drawRoundRect(rect, 20f, 20f, borderPaint)
    drawContext.canvas.nativeCanvas.drawText(text, x, y - 4f, paintText)
}

private fun DrawScope.drawCornerLabel(text: String, x: Float, y: Float) {
    val paintText = android.graphics.Paint().apply {
        color = android.graphics.Color.WHITE
        textSize = 34f
        isFakeBoldText = true
        isAntiAlias = true
        textAlign = android.graphics.Paint.Align.CENTER
        setShadowLayer(6f, 0f, 2f, android.graphics.Color.BLACK)
    }
    drawContext.canvas.nativeCanvas.drawText(text, x, y, paintText)
}

private fun DrawScope.drawRedArHat(head: DetectedHead, mapper: PreviewCoordinateMapper) {
    val pivot = mapper.imageToScreen(Point2D(head.centerX, head.topY + head.height * 0.04f))
    val brimW = (head.width * mapper.scale * 1.55f).coerceIn(72f, size.width * 0.9f)
    val brimH = (brimW * 0.24f).coerceAtLeast(18f)
    val crownW = brimW * 0.64f
    val crownH = (head.height * mapper.scale * 0.68f).coerceIn(44f, size.height * 0.45f)

    rotate(degrees = -head.rollDegrees, pivot = pivot) {
        val cx = pivot.x
        val by = pivot.y

        // 1. Soft shadow cast on the forehead
        drawOval(
            color = Color.Black.copy(alpha = 0.35f),
            topLeft = Offset(cx - brimW * 0.48f, by - brimH * 0.15f),
            size = Size(brimW * 0.96f, brimH * 0.85f)
        )

        // 2. Wide curved crimson brim
        drawOval(
            brush = Brush.horizontalGradient(
                colors = listOf(Color(0xFF991B1B), Color(0xFFEF4444), Color(0xFFDC2626), Color(0xFF7F1D1D)),
                startX = cx - brimW * 0.5f,
                endX = cx + brimW * 0.5f
            ),
            topLeft = Offset(cx - brimW * 0.5f, by - brimH * 0.52f),
            size = Size(brimW, brimH)
        )
        drawOval(
            color = Color(0xFFFCA5A5).copy(alpha = 0.65f),
            topLeft = Offset(cx - brimW * 0.5f, by - brimH * 0.52f),
            size = Size(brimW, brimH),
            style = Stroke(width = 2.5f)
        )

        // 3. Sculpted crimson crown (classic fedora dome with soft pinch at top)
        val crownPath = Path().apply {
            moveTo(cx - crownW * 0.52f, by - brimH * 0.05f)
            cubicTo(
                cx - crownW * 0.54f, by - crownH * 0.65f,
                cx - crownW * 0.38f, by - crownH * 1.02f,
                cx - crownW * 0.16f, by - crownH * 0.96f
            )
            quadraticBezierTo(cx, by - crownH * 0.84f, cx + crownW * 0.16f, by - crownH * 0.96f)
            cubicTo(
                cx + crownW * 0.38f, by - crownH * 1.02f,
                cx + crownW * 0.54f, by - crownH * 0.65f,
                cx + crownW * 0.52f, by - brimH * 0.05f
            )
            quadraticBezierTo(cx, by + brimH * 0.18f, cx - crownW * 0.52f, by - brimH * 0.05f)
            close()
        }
        drawPath(
            path = crownPath,
            brush = Brush.horizontalGradient(
                colors = listOf(Color(0xFFB91C1C), Color(0xFFEF4444), Color(0xFFDC2626), Color(0xFF991B1B)),
                startX = cx - crownW * 0.55f,
                endX = cx + crownW * 0.55f
            )
        )
        drawPath(
            path = crownPath,
            color = Color(0xFF7F1D1D),
            style = Stroke(width = 2.5f, join = StrokeJoin.Round)
        )

        // 4. Dark ribbon band + gold buckle accent
        val bandH = (crownH * 0.18f).coerceAtLeast(8f)
        val bandTop = by - bandH - brimH * 0.02f
        val bandPath = Path().apply {
            moveTo(cx - crownW * 0.51f, bandTop)
            quadraticBezierTo(cx, bandTop + bandH * 0.45f, cx + crownW * 0.51f, bandTop)
            lineTo(cx + crownW * 0.52f, bandTop + bandH)
            quadraticBezierTo(cx, bandTop + bandH * 1.45f, cx - crownW * 0.52f, bandTop + bandH)
            close()
        }
        drawPath(bandPath, color = Color(0xFF1E293B))

        // Gold buckle on the left of the ribbon
        val buckleW = bandH * 1.15f
        val buckleX = cx - crownW * 0.24f
        val buckleY = bandTop + bandH * 0.18f
        drawRect(
            color = Color(0xFFF59E0B),
            topLeft = Offset(buckleX, buckleY),
            size = Size(buckleW, bandH * 0.85f),
            style = Stroke(width = 3f)
        )

        // 5. Glossy highlight on left side of crown
        val shinePath = Path().apply {
            moveTo(cx - crownW * 0.30f, by - crownH * 0.78f)
            quadraticBezierTo(cx - crownW * 0.36f, by - crownH * 0.50f, cx - crownW * 0.31f, by - crownH * 0.28f)
        }
        drawPath(
            path = shinePath,
            color = Color.White.copy(alpha = 0.28f),
            style = Stroke(width = (crownW * 0.06f).coerceIn(3f, 8f), cap = StrokeCap.Round)
        )
    }
}

private class PreviewCoordinateMapper(
    private val imgW: Int,
    private val imgH: Int,
    private val viewW: Float,
    private val viewH: Float
) {
    val scale = max(viewW / imgW.toFloat(), viewH / imgH.toFloat())
    private val offsetX = (viewW - imgW * scale) * 0.5f
    private val offsetY = (viewH - imgH * scale) * 0.5f

    fun imageToScreen(pt: Point2D): Offset = Offset(pt.x * scale + offsetX, pt.y * scale + offsetY)
    fun imageToScreenPoint(pt: Point2D): Point2D = Point2D(pt.x * scale + offsetX, pt.y * scale + offsetY)
    fun screenToImage(offset: Offset): Point2D = Point2D(
        ((offset.x - offsetX) / scale).coerceIn(0f, imgW.toFloat()),
        ((offset.y - offsetY) / scale).coerceIn(0f, imgH.toFloat())
    )
}
