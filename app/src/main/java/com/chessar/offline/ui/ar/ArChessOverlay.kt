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
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.input.pointer.pointerInput
import com.chessar.offline.chess.ChessMove
import com.chessar.offline.chess.EngineAnalysis
import com.chessar.offline.chess.Square
import com.chessar.offline.vision.BoardCorners
import com.chessar.offline.vision.BoardProjection
import com.chessar.offline.vision.Point2D
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.sin

/**
 * 60 FPS Augmented Reality overlay drawn over the live CameraX preview.
 * Uses 6-DoF homographic pose decomposition to render:
 * - Subtle perspective grid + semantic corner markers (a8, h8, h1, a1)
 * - Ground-plane glowing halos on the source and target squares (Z = 0)
 * - 3D parabolic elevated move arrow arcing ABOVE physical chess pieces (Z > 0) with cast shadow (Z = 0)
 * - Animated pulse travelling along the 3D arc + floating tactical badge (+1.8, M3, Prise)
 * - Optional secondary alternative move arrow (MultiPV = 2)
 */
@Composable
fun ArChessOverlay(
    corners: BoardCorners?,
    frameWidth: Int,
    frameHeight: Int,
    analysis: EngineAnalysis?,
    showGrid: Boolean,
    showSecondaryMove: Boolean,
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
        if (corners == null || frameWidth <= 1 || frameHeight <= 1) return@Canvas

        val mapper = PreviewCoordinateMapper(frameWidth, frameHeight, size.width, size.height)
        val screenCorners = BoardCorners(
            a8 = mapper.imageToScreenPoint(corners.a8),
            h8 = mapper.imageToScreenPoint(corners.h8),
            h1 = mapper.imageToScreenPoint(corners.h1),
            a1 = mapper.imageToScreenPoint(corners.a1)
        )
        val projection = BoardProjection.fromCorners(screenCorners, size.width.toInt(), size.height.toInt())
            ?: return@Canvas

        // 1. Perspective board grid & outer frame
        if (showGrid || isManualCalibrationMode) {
            drawPerspectiveGrid(projection, highlightBorder = isManualCalibrationMode)
        }

        // 2. Manual calibration corner handles (a8, h8, h1, a1)
        if (isManualCalibrationMode) {
            val labels = listOf("a8", "h8", "h1", "a1")
            screenCorners.asOrderedList().forEachIndexed { idx, pt ->
                val center = Offset(pt.x, pt.y)
                drawCircle(Color(0xFF0EA5E9).copy(alpha = 0.28f), radius = 34f, center = center)
                drawCircle(Color(0xFF38BDF8), radius = 14f, center = center)
                drawCircle(Color.White, radius = 6f, center = center)
                drawCornerLabel(labels[idx], center.x, center.y - 26f)
            }
            return@Canvas
        }

        // 3. Secondary alternative move (subtle cyan flat-to-low arc)
        val secondary = analysis?.secondaryMove
        if (showSecondaryMove && secondary != null) {
            draw3DMoveArc(
                projection = projection,
                move = secondary.move,
                primaryColor = Color(0xFF38BDF8).copy(alpha = 0.65f),
                glowColor = Color(0xFF0284C7).copy(alpha = 0.30f),
                peakHeight = 0.85f,
                strokeWidth = 7f,
                pulsePhase = null,
                drawHalos = false
            )
        }

        // 4. Primary Stockfish recommended move (3D elevated emerald/gold arc + cast shadow + halos)
        val best = analysis?.bestMove
        if (best != null) {
            val accentColor = when {
                best.mateIn != null -> Color(0xFFF59E0B) // Amber gold for forced mate
                analysis.isCapture -> Color(0xFF10B981)  // Bright emerald for capture
                else -> Color(0xFF22C55E)                // Vibrant green
            }
            draw3DMoveArc(
                projection = projection,
                move = best.move,
                primaryColor = accentColor,
                glowColor = accentColor.copy(alpha = 0.35f),
                peakHeight = 1.65f,
                strokeWidth = 13f,
                pulsePhase = pulsePhase,
                drawHalos = true
            )

            // Floating tactical badge above target square
            val (tx, ty) = projection.squareCenterBoard(best.move.to)
            val badgeAnchor = projection.project3D(tx, ty, 1.35f)
            val evalStr = best.formatEval(analysis.sideToMove)
            val badgeText = buildString {
                append(best.move.uci.uppercase())
                append("  ")
                append(evalStr)
                if (analysis.isCheck) append(" +")
            }
            drawFloatingBadge(badgeText, badgeAnchor.x, badgeAnchor.y, accentColor)
        }
    }
}

private fun DrawScope.drawPerspectiveGrid(projection: BoardProjection, highlightBorder: Boolean) {
    val lineColor = if (highlightBorder) Color(0xFF38BDF8).copy(alpha = 0.65f) else Color.White.copy(alpha = 0.22f)
    for (i in 0..8) {
        val vStart = projection.projectFlat(i.toFloat(), 0f)
        val vEnd = projection.projectFlat(i.toFloat(), 8f)
        drawLine(
            color = if (i == 0 || i == 8) lineColor.copy(alpha = if (highlightBorder) 0.9f else 0.45f) else lineColor,
            start = Offset(vStart.x, vStart.y),
            end = Offset(vEnd.x, vEnd.y),
            strokeWidth = if (i == 0 || i == 8) 3f else 1.2f
        )

        val hStart = projection.projectFlat(0f, i.toFloat())
        val hEnd = projection.projectFlat(8f, i.toFloat())
        drawLine(
            color = if (i == 0 || i == 8) lineColor.copy(alpha = if (highlightBorder) 0.9f else 0.45f) else lineColor,
            start = Offset(hStart.x, hStart.y),
            end = Offset(hEnd.x, hEnd.y),
            strokeWidth = if (i == 0 || i == 8) 3f else 1.2f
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
    drawPath(path, color = color.copy(alpha = 0.85f), style = Stroke(width = 4f, join = StrokeJoin.Round))
}

private fun DrawScope.draw3DMoveArc(
    projection: BoardProjection,
    move: ChessMove,
    primaryColor: Color,
    glowColor: Color,
    peakHeight: Float,
    strokeWidth: Float,
    pulsePhase: Float?,
    drawHalos: Boolean
) {
    if (drawHalos) {
        drawSquareHalo(projection, move.from, Color(0xFF38BDF8))
        drawSquareHalo(projection, move.to, primaryColor)
    }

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

    // 3D Parabolic elevated arc (Z(t) = 4 * peakHeight * t * (1 - t))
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

    // Outer glow
    drawPath(
        path = arcPath,
        color = glowColor,
        style = Stroke(width = strokeWidth * 2.1f, cap = StrokeCap.Round, join = StrokeJoin.Round)
    )

    // Core 3D arc gradient
    drawPath(
        path = arcPath,
        brush = Brush.linearGradient(
            colors = listOf(Color(0xFF38BDF8), primaryColor),
            start = arcPoints.first(),
            end = arcPoints.last()
        ),
        style = Stroke(width = strokeWidth, cap = StrokeCap.Round, join = StrokeJoin.Round)
    )

    // Animated directional photon pulse traveling along the 3D arc
    if (pulsePhase != null) {
        val bx = fx + (tx - fx) * pulsePhase
        val by = fy + (ty - fy) * pulsePhase
        val bz = 4f * peakHeight * pulsePhase * (1f - pulsePhase)
        val pulsePt = projection.project3D(bx, by, bz)
        drawCircle(Color.White.copy(alpha = 0.45f), radius = strokeWidth * 1.4f, center = Offset(pulsePt.x, pulsePt.y))
        drawCircle(Color.White, radius = strokeWidth * 0.65f, center = Offset(pulsePt.x, pulsePt.y))
    }

    // 3D Arrowhead aligned with the final tangent of the arc
    val tip = arcPoints.last()
    val prev = arcPoints[max(0, arcPoints.size - 3)]
    val angle = atan2(tip.y - prev.y, tip.x - prev.x)
    val headLen = strokeWidth * 2.6f
    val headSpread = 0.52f
    val left = Offset(
        tip.x - headLen * cos(angle - headSpread),
        tip.y - headLen * sin(angle - headSpread)
    )
    val right = Offset(
        tip.x - headLen * cos(angle + headSpread),
        tip.y - headLen * sin(angle + headSpread)
    )
    val headPath = Path().apply {
        moveTo(tip.x, tip.y)
        lineTo(left.x, left.y)
        lineTo(right.x, right.y)
        close()
    }
    drawPath(headPath, color = primaryColor)
    drawPath(headPath, color = Color.White.copy(alpha = 0.8f), style = Stroke(width = 2.5f))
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
    val padV = 14f
    val rectLeft = x - textWidth * 0.5f - padH
    val rectRight = x + textWidth * 0.5f + padH
    val rectTop = y - 34f - padV
    val rectBottom = y + padV

    val bgPaint = android.graphics.Paint().apply {
        color = android.graphics.Color.argb(215, 15, 23, 42)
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

    val rect = android.graphics.RectF(rectLeft, rectTop, rectRight, rectBottom)
    drawContext.canvas.nativeCanvas.drawRoundRect(rect, 18f, 18f, bgPaint)
    drawContext.canvas.nativeCanvas.drawRoundRect(rect, 18f, 18f, borderPaint)
    drawContext.canvas.nativeCanvas.drawText(text, x, y - 4f, paintText)
}

private fun DrawScope.drawCornerLabel(text: String, x: Float, y: Float) {
    val paintText = android.graphics.Paint().apply {
        color = android.graphics.Color.WHITE
        textSize = 32f
        isFakeBoldText = true
        isAntiAlias = true
        textAlign = android.graphics.Paint.Align.CENTER
        setShadowLayer(6f, 0f, 2f, android.graphics.Color.BLACK)
    }
    drawContext.canvas.nativeCanvas.drawText(text, x, y, paintText)
}

/**
 * Maps between upright CameraX ImageAnalysis pixel coordinates and PreviewView FILL_CENTER screen coordinates.
 */
private class PreviewCoordinateMapper(
    private val imgW: Int,
    private val imgH: Int,
    private val viewW: Float,
    private val viewH: Float
) {
    private val scale = max(viewW / imgW.toFloat(), viewH / imgH.toFloat())
    private val offsetX = (viewW - imgW * scale) * 0.5f
    private val offsetY = (viewH - imgH * scale) * 0.5f

    fun imageToScreen(pt: Point2D): Offset = Offset(pt.x * scale + offsetX, pt.y * scale + offsetY)
    fun imageToScreenPoint(pt: Point2D): Point2D = Point2D(pt.x * scale + offsetX, pt.y * scale + offsetY)
    fun screenToImage(offset: Offset): Point2D = Point2D(
        ((offset.x - offsetX) / scale).coerceIn(0f, imgW.toFloat()),
        ((offset.y - offsetY) / scale).coerceIn(0f, imgH.toFloat())
    )
}
