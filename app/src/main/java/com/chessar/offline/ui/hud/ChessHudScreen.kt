package com.chessar.offline.ui.hud

import android.view.ViewGroup
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CropFree
import androidx.compose.material.icons.filled.GridOn
import androidx.compose.material.icons.filled.Lock
import androidx.compose.material.icons.filled.LockOpen
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.RotateRight
import androidx.compose.material.icons.filled.SwapVert
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.chessar.offline.chess.PieceColor
import com.chessar.offline.ui.ar.ArChessOverlay
import com.chessar.offline.vision.ChessArController
import java.util.concurrent.Executors

@Composable
fun ChessHudScreen(controller: ChessArController) {
    val state by controller.uiState.collectAsState()
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val cameraExecutor = remember { Executors.newSingleThreadExecutor() }

    DisposableEffect(Unit) {
        onDispose { cameraExecutor.shutdown() }
    }

    Box(modifier = Modifier.fillMaxSize().background(Color.Black)) {
        // 1. Live CameraX Preview + Frame Analysis
        AndroidView(
            modifier = Modifier.fillMaxSize(),
            factory = { ctx ->
                val previewView = PreviewView(ctx).apply {
                    layoutParams = ViewGroup.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        ViewGroup.LayoutParams.MATCH_PARENT
                    )
                    scaleType = PreviewView.ScaleType.FILL_CENTER
                }

                val providerFuture = ProcessCameraProvider.getInstance(ctx)
                providerFuture.addListener({
                    val cameraProvider = providerFuture.get()
                    val preview = Preview.Builder().build().also {
                        it.surfaceProvider = previewView.surfaceProvider
                    }
                    val analysis = ImageAnalysis.Builder()
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .build()
                        .also {
                            it.setAnalyzer(cameraExecutor) { proxy ->
                                controller.processCameraFrame(proxy)
                            }
                        }

                    try {
                        cameraProvider.unbindAll()
                        cameraProvider.bindToLifecycle(
                            lifecycleOwner,
                            CameraSelector.DEFAULT_BACK_CAMERA,
                            preview,
                            analysis
                        )
                    } catch (_: Exception) {
                    }
                }, ContextCompat.getMainExecutor(ctx))

                previewView
            }
        )

        // 2. 60 FPS Augmented Reality 3D Overlay
        ArChessOverlay(
            corners = state.boardCorners,
            frameWidth = state.frameWidth,
            frameHeight = state.frameHeight,
            analysis = state.analysis,
            showGrid = state.showGridOverlay,
            showSecondaryMove = state.showSecondaryMove,
            isManualCalibrationMode = state.isManualCalibrationMode,
            onManualCornerDrag = controller::updateManualCorner
        )

        // 3. Vertical Stockfish Evaluation Bar (left edge)
        val whiteRatio by animateFloatAsState(
            targetValue = state.analysis?.bestMove?.whiteAdvantageRatio(state.sideToMove) ?: 0.5f,
            label = "evalBar"
        )
        Box(
            modifier = Modifier
                .align(Alignment.CenterStart)
                .padding(start = 10.dp)
                .width(14.dp)
                .height(220.dp)
                .clip(RoundedCornerShape(7.dp))
                .border(1.dp, Color.White.copy(alpha = 0.4f), RoundedCornerShape(7.dp))
                .background(Color(0xFF1E293B))
        ) {
            Box(
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .fillMaxWidth()
                    .fillMaxHeight(whiteRatio)
                    .background(Color(0xFFF8FAFC))
            )
        }

        // 4. Top Status & Best Move Banner
        Column(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .fillMaxWidth()
                .safeDrawingPadding()
                .padding(horizontal = 14.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Surface(
                shape = RoundedCornerShape(14.dp),
                color = Color(0xCC0F172A),
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Box(
                                modifier = Modifier
                                    .size(8.dp)
                                    .clip(CircleShape)
                                    .background(
                                        when {
                                            state.handDetected -> Color(0xFFF59E0B)
                                            state.isBoardValid -> Color(0xFF22C55E)
                                            else -> Color(0xFF38BDF8)
                                        }
                                    )
                            )
                            Spacer(modifier = Modifier.width(8.dp))
                            Text(
                                text = "100 % HORS-LIGNE • STOCKFISH 17",
                                color = Color(0xFF94A3B8),
                                fontSize = 10.sp,
                                fontWeight = FontWeight.Bold
                            )
                        }
                        Spacer(modifier = Modifier.height(2.dp))
                        Text(
                            text = state.statusMessage,
                            color = Color.White,
                            fontSize = 13.sp,
                            fontWeight = FontWeight.Medium,
                            maxLines = 1
                        )
                    }

                    val best = state.analysis?.bestMove
                    if (best != null) {
                        Column(horizontalAlignment = Alignment.End) {
                            Text(
                                text = best.move.uci.uppercase(),
                                color = Color(0xFF22C55E),
                                fontSize = 18.sp,
                                fontWeight = FontWeight.ExtraBold
                            )
                            Text(
                                text = "${best.formatEval(state.sideToMove)} (p.${best.depth})",
                                color = Color(0xFFCBD5E1),
                                fontSize = 11.sp
                            )
                        }
                    }
                }
            }
        }

        // 5. Bottom Controls + Interactive 2D Mini-Board
        Column(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .safeDrawingPadding()
                .padding(horizontal = 14.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.Bottom
            ) {
                // Interactive 2D Mini-Board for visual verification & 1-tap fixes
                MiniBoardOverlay(
                    board = state.detectedBoard,
                    bestMove = state.analysis?.bestMove?.move,
                    onEditSquare = controller::setManualSquarePiece
                )

                // Quick AR & orientation toolbar
                Surface(
                    shape = RoundedCornerShape(14.dp),
                    color = Color(0xCC0F172A)
                ) {
                    Column(
                        modifier = Modifier.padding(6.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                        horizontalAlignment = Alignment.CenterHorizontally
                    ) {
                        Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                            HudIconButton(
                                icon = Icons.Default.RotateRight,
                                contentDesc = "Pivoter 90°",
                                active = false,
                                onClick = controller::rotateBoardClockwise
                            )
                            HudIconButton(
                                icon = Icons.Default.SwapVert,
                                contentDesc = "Inverser 180°",
                                active = false,
                                onClick = controller::flipBoard180
                            )
                            HudIconButton(
                                icon = Icons.Default.CropFree,
                                contentDesc = "Calibration 4 coins",
                                active = state.isManualCalibrationMode,
                                onClick = controller::toggleManualCalibration
                            )
                        }
                        Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                            HudIconButton(
                                icon = if (state.isPositionLocked) Icons.Default.Lock else Icons.Default.LockOpen,
                                contentDesc = "Verrouiller position",
                                active = state.isPositionLocked,
                                onClick = controller::toggleLockPosition
                            )
                            HudIconButton(
                                icon = Icons.Default.GridOn,
                                contentDesc = "Grille AR",
                                active = state.showGridOverlay,
                                onClick = controller::toggleGridOverlay
                            )
                            HudIconButton(
                                icon = Icons.Default.Refresh,
                                contentDesc = "Réinitialiser corrections",
                                active = state.manualOverrides.isNotEmpty(),
                                onClick = controller::clearManualOverrides
                            )
                        }
                    }
                }
            }

            // Side-to-move segmented pill (instant switch for mid-game boards)
            Surface(
                shape = RoundedCornerShape(16.dp),
                color = Color(0xDD0F172A),
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    modifier = Modifier.padding(4.dp),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    TurnButton(
                        label = "♔ Trait aux Blancs",
                        selected = state.sideToMove == PieceColor.WHITE,
                        modifier = Modifier.weight(1f),
                        onClick = { controller.setSideToMove(PieceColor.WHITE) }
                    )
                    TurnButton(
                        label = "♚ Trait aux Noirs",
                        selected = state.sideToMove == PieceColor.BLACK,
                        modifier = Modifier.weight(1f),
                        onClick = { controller.setSideToMove(PieceColor.BLACK) }
                    )
                }
            }
        }
    }
}

@Composable
private fun TurnButton(
    label: String,
    selected: Boolean,
    modifier: Modifier = Modifier,
    onClick: () -> Unit
) {
    val bg = if (selected) Color(0xFF22C55E) else Color.Transparent
    val fg = if (selected) Color(0xFF052E16) else Color(0xFFCBD5E1)
    Box(
        modifier = modifier
            .clip(RoundedCornerShape(12.dp))
            .background(bg)
            .clickable(onClick = onClick)
            .padding(vertical = 10.dp),
        contentAlignment = Alignment.Center
    ) {
        Text(text = label, color = fg, fontWeight = FontWeight.Bold, fontSize = 13.sp)
    }
}

@Composable
private fun HudIconButton(
    icon: ImageVector,
    contentDesc: String,
    active: Boolean,
    onClick: () -> Unit
) {
    IconButton(
        onClick = onClick,
        modifier = Modifier
            .size(40.dp)
            .clip(RoundedCornerShape(10.dp))
            .background(if (active) Color(0xFF0EA5E9) else Color.White.copy(alpha = 0.08f))
    ) {
        Icon(
            imageVector = icon,
            contentDescription = contentDesc,
            tint = Color.White,
            modifier = Modifier.size(20.dp)
        )
    }
}
