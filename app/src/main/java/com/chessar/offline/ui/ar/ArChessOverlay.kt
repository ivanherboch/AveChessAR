package com.chessar.offline.ui.ar

import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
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
 * 60 FPS Augmented Reality overlay (AveChessAR v2.0):
 * - Interactive Touch-to-Play on empty physical chessboards via inverse homography (`imageToSquare`),
 *   showing gold selection halo + glowing 3D perspective legal-move target rings!
 * - Sculpted 3D virtual chess pieces depth-sorted back-to-front on empty boards.
 * - Optional cyan 3D alternative move arc (`MultiPV = 2`) + primary Stockfish 3D parabolic move arc
 *   with French SAN badge (e.g. "Dh5+ (D1 → H5)").
 * - 100%-opaque 3D cranium-fitted crimson AR hats on every detected human.
 */
@Composable
fun ArChessOverlay(
    corners: BoardCorners?,
    frameWidth: Int,
    frameHeight: Int,
    analysis: EngineAnalysis?,
    showAlternativeMove: Boolean,
    isSimulatedBoard: Boolean,
    simulatedBoard: BoardState?,
    lastSimulatedMove: ChessMove?,
    selectedVirtualSquare: Square?,
    legalTargetsForSelected: List<Square>,
    detectedHeads: List<DetectedHead>,
    isManualCalibrationMode: Boolean,
    onManualCornerDrag: (Int, Point2D) -> Unit,
    onVirtualSquareTap: (Square) -> Unit,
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
            .pointerInput(isSimulatedBoard, isManualCalibrationMode, corners, frameWidth, frameHeight) {
                if (!isSimulatedBoard || isManualCalibrationMode || corners == null || frameWidth <= 1 || frameHeight <= 1) {
                    return@pointerInput
                }
                detectTapGestures { tapOffset ->
                    val mapper = PreviewCoordinateMapper(frameWidth, frameHeight, size.width.toFloat(), size.height.toFloat())
                    val screenCorners = BoardCorners(
                        a8 = mapper.imageToScreenPoint(corners.a8),
                        h8 = mapper.imageToScreenPoint(corners.h8),
                        h1 = mapper.imageToScreenPoint(corners.h1),
                        a1 = mapper.imageToScreenPoint(corners.a1)
                    )
                    val proj = BoardProjection.fromCorners(screenCorners, size.width, size.height) ?: return@detectTapGestures
                    val tappedSq = proj.imageToSquare(tapOffset.x, tapOffset.y)
                    if (tappedSq != null) {
                        onVirtualSquareTap(tappedSq)
                    }
                }
            }
    ) {
        if (frameWidth <= 1 || frameHeight <= 1) return@Canvas
        val mapper = PreviewCoordinateMapper(frameWidth, frameHeight, size.width, size.height)

        // 0. 3D Crimson AR Hats on every detected human head (depth-sorted far-to-near)
        for (head in detectedHeads.sortedBy { it.width }) {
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

        // 2. Last simulated move & interactive touch selection / legal targets on empty board
        if (isSimulatedBoard) {
            if (lastSimulatedMove != null) {
                drawSquareHalo(projection, lastSimulatedMove.from, Color(0xFFF59E0B).copy(alpha = 0.65f), fillAlpha = 0.16f)
                drawSquareHalo(projection, lastSimulatedMove.to, Color(0xFFF59E0B).copy(alpha = 0.80f), fillAlpha = 0.20f)
            }
            if (selectedVirtualSquare != null) {
                drawSquareHalo(projection, selectedVirtualSquare, Color(0xFFFBBF24), fillAlpha = 0.42f)
            }
            for (targetSq in legalTargetsForSelected) {
                val isCaptureTarget = simulatedBoard?.get(targetSq) != null
                drawLegalTargetIndicator(projection, targetSq, isCaptureTarget)
            }
        }

        // 3. Primary Stockfish departure & arrival halos
        val best = analysis?.bestMove
        val accentColor = if (best?.mateIn != null) Color(0xFFF59E0B) else Color(0xFF22C55E)
        if (best != null && selectedVirtualSquare == null) {
            drawSquareHalo(projection, best.move.from, Color(0xFF38BDF8))
            drawSquareHalo(projection, best.move.to, accentColor)
        }

        // 4. Sculpted 3D virtual chess pieces on empty physical board (depth-sorted back-to-front)
        if (isSimulatedBoard && simulatedBoard != null) {
            drawSimulated3DPieces(projection, simulatedBoard, selectedVirtualSquare)
        }

        // 5. Optional 2nd-best move (MultiPV = 2) as sleek cyan 3D arc
        val secondary = analysis?.secondaryMove
        if (showAlternativeMove && secondary != null && selectedVirtualSquare == null) {
            draw3DMoveArc(
                projection = projection,
                move = secondary.move,
                primaryColor = Color(0xFF38BDF8),
                glowColor = Color(0xFF0284C7).copy(alpha = 0.25f),
                peakHeight = if (isSimulatedBoard) 1.15f else 0.95f,
                strokeWidth = 7.5f,
                pulsePhase = null
            )
            val (sx, sy) = projection.squareCenterBoard(secondary.move.to)
            val secAnchor = projection.project3D(sx, sy, 0.85f)
            drawFloatingBadge("2e: ${secondary.frenchSan}", secAnchor.x, secAnchor.y, Color(0xFF38BDF8))
        }

        // 6. Primary Stockfish recommended 3D move arrow
        if (best != null && selectedVirtualSquare == null) {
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
                append(best.frenchSan)
                append("  (")
                append(best.move.readableArrow)
                append(")")
            }
            drawFloatingBadge(badgeText, badgeAnchor.x, badgeAnchor.y, accentColor)
        }
    }
}

private fun DrawScope.drawLegalTargetIndicator(
    projection: BoardProjection,
    square: Square,
    isCapture: Boolean
) {
    if (isCapture) {
        drawSquareHalo(projection, square, Color(0xFFEF4444), fillAlpha = 0.28f)
    } else {
        val (bx, by) = projection.squareCenterBoard(square)
        val center = projection.projectFlat(bx, by)
        val quad = projection.squareQuad(square)
        val sqW = hypot((quad[1].x - quad[0].x).toDouble(), (quad[1].y - quad[0].y).toDouble()).toFloat()
        val r = (sqW * 0.18f).coerceIn(7f, 22f)
        drawCircle(Color(0xFF38BDF8).copy(alpha = 0.35f), radius = r * 1.55f, center = Offset(center.x, center.y))
        drawCircle(Color(0xFF38BDF8), radius = r, center = Offset(center.x, center.y))
        drawCircle(Color.White, radius = r * 0.42f, center = Offset(center.x, center.y))
    }
}

private data class VirtualPieceRenderItem(
    val piece: Piece,
    val isSelected: Boolean,
    val basePt: Point2D,
    val topPt: Point2D,
    val crownPt: Point2D,
    val radiusX: Float,
    val radiusY: Float
)

private fun DrawScope.drawSimulated3DPieces(
    projection: BoardProjection,
    board: BoardState,
    selectedSquare: Square?
) {
    val items = ArrayList<VirtualPieceRenderItem>(32)

    for (idx in 0 until 64) {
        val piece = board.squares[idx] ?: continue
        val sq = Square.fromIndex(idx)
        val isSel = sq == selectedSquare
        val (bx, by) = projection.squareCenterBoard(sq)
        val quad = projection.squareQuad(sq)
        val sqWidth = hypot((quad[1].x - quad[0].x).toDouble(), (quad[1].y - quad[0].y).toDouble()).toFloat()
        val sqHeight = hypot((quad[3].x - quad[0].x).toDouble(), (quad[3].y - quad[0].y).toDouble()).toFloat()

        val liftZ = if (isSel) 0.25f else 0f
        val pieceHeightZ = when (piece.type) {
            PieceType.KING -> 0.88f
            PieceType.QUEEN -> 0.80f
            PieceType.BISHOP -> 0.70f
            PieceType.ROOK, PieceType.KNIGHT -> 0.62f
            PieceType.PAWN -> 0.46f
        } + liftZ

        val basePt = projection.projectFlat(bx, by)
        val pedestalBasePt = if (isSel) projection.project3D(bx, by, liftZ) else basePt
        val topPt = projection.project3D(bx, by, 0.25f + liftZ)
        val crownPt = projection.project3D(bx, by, pieceHeightZ)

        items.add(
            VirtualPieceRenderItem(
                piece = piece,
                isSelected = isSel,
                basePt = pedestalBasePt,
                topPt = topPt,
                crownPt = crownPt,
                radiusX = (sqWidth * 0.35f).coerceIn(10f, 54f),
                radiusY = (sqHeight * 0.22f).coerceIn(6f, 34f)
            )
        )
    }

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

        // 1. Soft ground shadow
        drawOval(
            color = Color.Black.copy(alpha = 0.42f),
            topLeft = Offset(item.basePt.x - rx * 1.12f, item.basePt.y - ry * 0.9f),
            size = Size(rx * 2.24f, ry * 1.95f)
        )

        // 2. Tapered 3D column pedestal
        val sideColor = if (isWhite) Color(0xFFCBD5E1) else Color(0xFF1E293B)
        val topColor = if (isWhite) Color(0xFFF8FAFC) else Color(0xFF334155)
        val rimColor = when {
            item.isSelected -> Color(0xFFFBBF24)
            isWhite -> Color(0xFF94A3B8)
            else -> Color(0xFFF59E0B)
        }

        val topRx = rx * 0.84f
        val topRy = ry * 0.84f
        val bodyPath = Path().apply {
            moveTo(item.basePt.x - rx, item.basePt.y)
            lineTo(item.topPt.x - topRx, item.topPt.y)
            lineTo(item.topPt.x + topRx, item.topPt.y)
            lineTo(item.basePt.x + rx, item.basePt.y)
            close()
        }
        drawPath(bodyPath, color = sideColor)

        drawOval(
            color = sideColor,
            topLeft = Offset(item.basePt.x - rx, item.basePt.y - ry),
            size = Size(rx * 2f, ry * 2f)
        )
        drawOval(
            color = topColor,
            topLeft = Offset(item.topPt.x - topRx, item.topPt.y - topRy),
            size = Size(topRx * 2f, topRy * 2f)
        )
        drawOval(
            color = rimColor,
            topLeft = Offset(item.topPt.x - topRx, item.topPt.y - topRy),
            size = Size(topRx * 2f, topRy * 2f),
            style = Stroke(width = if (item.isSelected) 3.2f else 2.2f)
        )

        // 3. Standing chess piece emblem at Z = pieceHeightZ
        val badgeRadius = (rx * 0.90f).coerceIn(11f, 36f)
        val cx = item.crownPt.x
        val cy = item.crownPt.y

        drawLine(
            color = rimColor.copy(alpha = 0.65f),
            start = Offset(item.topPt.x, item.topPt.y),
            end = Offset(cx, cy + badgeRadius * 0.58f),
            strokeWidth = 3.5f,
            cap = StrokeCap.Round
        )

        drawCircle(
            color = if (isWhite) Color(0xFFF8FAFC) else Color(0xFF0F172A),
            radius = badgeRadius,
            center = Offset(cx, cy)
        )
        drawCircle(
            color = rimColor,
            radius = badgeRadius,
            center = Offset(cx, cy),
            style = Stroke(width = if (item.isSelected) 3.5f else 2.4f)
        )

        textPaint.color = if (isWhite) android.graphics.Color.rgb(15, 23, 42) else android.graphics.Color.rgb(254, 243, 199)
        textPaint.textSize = badgeRadius * 1.48f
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

private fun DrawScope.drawSquareHalo(
    projection: BoardProjection,
    square: Square,
    color: Color,
    fillAlpha: Float = 0.28f
) {
    val quad = projection.squareQuad(square)
    val path = Path().apply {
        moveTo(quad[0].x, quad[0].y)
        lineTo(quad[1].x, quad[1].y)
        lineTo(quad[2].x, quad[2].y)
        lineTo(quad[3].x, quad[3].y)
        close()
    }
    drawPath(path, color = color.copy(alpha = fillAlpha))
    drawPath(path, color = color.copy(alpha = 0.90f), style = Stroke(width = 4.5f, join = StrokeJoin.Round))
}

private fun DrawScope.draw3DMoveArc(
    projection: BoardProjection,
    move: ChessMove,
    primaryColor: Color,
    glowColor: Color,
    peakHeight: Float,
    strokeWidth: Float,
    pulsePhase: Float?
) {
    val (fx, fy) = projection.squareCenterBoard(move.from)
    val (tx, ty) = projection.squareCenterBoard(move.to)
    val steps = 28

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

    if (pulsePhase != null) {
        val bx = fx + (tx - fx) * pulsePhase
        val by = fy + (ty - fy) * pulsePhase
        val bz = 4f * peakHeight * pulsePhase * (1f - pulsePhase)
        val pulsePt = projection.project3D(bx, by, bz)
        drawCircle(Color.White.copy(alpha = 0.45f), radius = strokeWidth * 1.4f, center = Offset(pulsePt.x, pulsePt.y))
        drawCircle(Color.White, radius = strokeWidth * 0.65f, center = Offset(pulsePt.x, pulsePt.y))
    }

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
        textSize = 34f
        isFakeBoldText = true
        isAntiAlias = true
        textAlign = android.graphics.Paint.Align.CENTER
    }
    val textWidth = paintText.measureText(text)
    val padH = 22f
    val padV = 13f
    val rect = android.graphics.RectF(
        x - textWidth * 0.5f - padH,
        y - 34f - padV,
        x + textWidth * 0.5f + padH,
        y + padV
    )

    val bgPaint = android.graphics.Paint().apply {
        color = android.graphics.Color.argb(228, 15, 23, 42)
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
    val pivot = mapper.imageToScreen(Point2D(head.centerX, head.topY + head.height * 0.12f))
    val cuffW = (head.width * mapper.scale * 1.16f).coerceIn(20f, size.width * 0.82f)
    val cuffH = (cuffW * 0.27f).coerceAtLeast(5.5f)
    val hatH = (cuffW * 0.88f).coerceIn(16f, size.height * 0.44f)

    rotate(degrees = -head.rollDegrees, pivot = pivot) {
        val cx = pivot.x
        val by = pivot.y

        // 1. Soft forehead contact shadow beneath the fluffy white fur cuff
        drawOval(
            color = Color.Black.copy(alpha = 0.30f),
            topLeft = Offset(cx - cuffW * 0.48f, by - cuffH * 0.04f),
            size = Size(cuffW * 0.96f, cuffH * 0.70f)
        )

        // 2. 100% OPAQUE sculpted crimson velvet Santa cone + drooping right fold
        val conePath = Path().apply {
            moveTo(cx - cuffW * 0.45f, by - cuffH * 0.05f)
            // Left velvet dome rising to rounded peak
            cubicTo(
                cx - cuffW * 0.50f, by - hatH * 0.64f,
                cx - cuffW * 0.26f, by - hatH * 1.02f,
                cx - cuffW * 0.02f, by - hatH * 0.96f
            )
            // Upper drooping tail sweeping down toward right pom-pom
            cubicTo(
                cx + cuffW * 0.28f, by - hatH * 0.92f,
                cx + cuffW * 0.57f, by - hatH * 0.56f,
                cx + cuffW * 0.64f, by - hatH * 0.12f
            )
            // Pom-pom attachment neck
            lineTo(cx + cuffW * 0.52f, by - hatH * 0.07f)
            // Inner underside of drooping fold returning to right crease
            quadraticTo(
                cx + cuffW * 0.44f, by - hatH * 0.36f,
                cx + cuffW * 0.35f, by - hatH * 0.48f
            )
            // Right side descending behind white fur cuff
            quadraticTo(
                cx + cuffW * 0.45f, by - hatH * 0.25f,
                cx + cuffW * 0.43f, by - cuffH * 0.05f
            )
            close()
        }
        drawPath(
            path = conePath,
            brush = Brush.horizontalGradient(
                colors = listOf(Color(0xFFB91C1C), Color(0xFFEF4444), Color(0xFFDC2626), Color(0xFF881313)),
                startX = cx - cuffW * 0.50f,
                endX = cx + cuffW * 0.65f
            )
        )
        drawPath(
            path = conePath,
            color = Color(0xFF7F1D1D),
            style = Stroke(width = (cuffW * 0.018f).coerceIn(1.2f, 3.5f), join = StrokeJoin.Round)
        )

        // 2b. Fabric fold crease where the drooping tail bends over the cone
        val foldPath = Path().apply {
            moveTo(cx + cuffW * 0.10f, by - hatH * 0.64f)
            quadraticTo(
                cx + cuffW * 0.26f, by - hatH * 0.56f,
                cx + cuffW * 0.35f, by - hatH * 0.48f
            )
        }
        drawPath(
            path = foldPath,
            color = Color(0xFF7F1D1D),
            style = Stroke(width = (cuffW * 0.024f).coerceIn(1.2f, 4.2f), cap = StrokeCap.Round)
        )

        // 2c. Soft velvet highlight along left arch
        val shinePath = Path().apply {
            moveTo(cx - cuffW * 0.31f, by - cuffH * 0.45f)
            quadraticTo(
                cx - cuffW * 0.34f, by - hatH * 0.55f,
                cx - cuffW * 0.12f, by - hatH * 0.80f
            )
        }
        drawPath(
            path = shinePath,
            color = Color.White.copy(alpha = 0.24f),
            style = Stroke(width = (cuffW * 0.055f).coerceIn(1.4f, 8f), cap = StrokeCap.Round)
        )

        // 3. 100% OPAQUE fluffy 3D snow-white fur cuff ("bordure en fourrure blanche") arching across forehead
        val numPuffs = 7
        for (pass in 0..2) {
            for (i in 0 until numPuffs) {
                val u = i.toFloat() / (numPuffs - 1)
                val arch = 4f * u * (1f - u)
                val px = cx + (u - 0.5f) * cuffW * 0.84f
                val py = by - arch * cuffH * 0.22f
                val pr = cuffH * (0.48f + 0.08f * arch)
                when (pass) {
                    0 -> drawCircle(
                        color = Color(0xFF94A3B8),
                        radius = (pr * 1.07f).coerceAtLeast(2f),
                        center = Offset(px, py + cuffH * 0.07f)
                    )
                    1 -> drawCircle(
                        color = Color(0xFFE2E8F0),
                        radius = (pr * 0.98f).coerceAtLeast(1.8f),
                        center = Offset(px, py + cuffH * 0.03f)
                    )
                    else -> drawCircle(
                        color = Color.White,
                        radius = (pr * 0.88f).coerceAtLeast(1.5f),
                        center = Offset(px, py - cuffH * 0.05f)
                    )
                }
            }
        }

        // 4. 100% OPAQUE fluffy 3D snow-white pom-pom hanging in front at the drooping tip
        val pomX = cx + cuffW * 0.60f
        val pomY = by - hatH * 0.06f
        val pomR = (cuffW * 0.16f).coerceAtLeast(3.5f)
        drawCircle(
            color = Color(0xFF94A3B8),
            radius = pomR * 1.06f,
            center = Offset(pomX, pomY + pomR * 0.10f)
        )
        for (a in 0 until 8) {
            val rad = (a * Math.PI / 4.0)
            val ox = (kotlin.math.cos(rad) * pomR * 0.34f).toFloat()
            val oy = (kotlin.math.sin(rad) * pomR * 0.34f).toFloat()
            val puffCol = if (oy > pomR * 0.06f) Color(0xFFE2E8F0) else Color.White
            drawCircle(
                color = puffCol,
                radius = (pomR * 0.74f).coerceAtLeast(1.8f),
                center = Offset(pomX + ox, pomY + oy)
            )
        }
        drawCircle(
            color = Color.White,
            radius = (pomR * 0.58f).coerceAtLeast(1.4f),
            center = Offset(pomX - pomR * 0.16f, pomY - pomR * 0.16f)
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
