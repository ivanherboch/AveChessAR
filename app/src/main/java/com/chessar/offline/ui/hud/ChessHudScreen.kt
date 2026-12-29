package com.chessar.offline.ui.hud

import android.view.ViewGroup
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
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
import androidx.compose.material.icons.automirrored.filled.RotateRight
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.CropFree
import androidx.compose.material.icons.filled.GridView
import androidx.compose.material.icons.filled.Lock
import androidx.compose.material.icons.filled.LockOpen
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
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

/**
 * Minimal, self-explanatory AR Chess HUD with automatic Empty-Board Virtual AR Simulation mode.
 */
@Composable
fun ChessHudScreen(controller: ChessArController) {
    val state by controller.uiState.collectAsState()
    val lifecycleOwner = LocalLifecycleOwner.current
    val cameraExecutor = remember { Executors.newSingleThreadExecutor() }

    DisposableEffect(Unit) {
        onDispose { cameraExecutor.shutdown() }
    }

    Box(modifier = Modifier.fillMaxSize().background(Color.Black)) {
        // 1. Live CameraX Preview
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

        // 2. 3D AR Overlay (real move arrow + virtual 3D pieces when board is empty + red hats on humans)
        ArChessOverlay(
            corners = state.boardCorners,
            frameWidth = state.frameWidth,
            frameHeight = state.frameHeight,
            analysis = state.analysis,
            isSimulatedBoard = state.isSimulatedBoard,
            simulatedBoard = state.simulatedBoard,
            detectedHeads = state.detectedHeads,
            isManualCalibrationMode = state.isManualCalibrationMode,
            onManualCornerDrag = controller::updateManualCorner
        )

        // 3. Top Recommendation / Status Pill
        Column(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .fillMaxWidth()
                .safeDrawingPadding()
                .padding(horizontal = 16.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Surface(
                shape = RoundedCornerShape(18.dp),
                color = Color(0xD90F172A),
                modifier = Modifier.fillMaxWidth()
            ) {
                val analysis = state.analysis
                val best = analysis?.bestMove
                if (best != null && !state.isManualCalibrationMode && !state.handDetected) {
                    Row(
                        modifier = Modifier.padding(horizontal = 16.dp, vertical = 12.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            val pieceGlyph = analysis.movingPiece?.unicodeSymbol
                                ?: if (state.sideToMove == PieceColor.WHITE) "♔" else "♚"
                            Text(text = pieceGlyph, fontSize = 26.sp, color = Color.White)
                            Spacer(modifier = Modifier.width(10.dp))
                            Column {
                                Text(
                                    text = best.move.readableArrow,
                                    color = Color(0xFF4ADE80),
                                    fontSize = 22.sp,
                                    fontWeight = FontWeight.ExtraBold
                                )
                                Text(
                                    text = best.formatFrenchAdvantage(analysis.sideToMove),
                                    color = Color(0xFFCBD5E1),
                                    fontSize = 13.sp,
                                    fontWeight = FontWeight.Medium
                                )
                            }
                        }

                        val tag = when {
                            best.mateIn != null -> "MAT"
                            analysis.isCheck -> "ÉCHEC"
                            analysis.isCapture -> "PRISE"
                            else -> null
                        }
                        if (tag != null) {
                            Box(
                                modifier = Modifier
                                    .clip(RoundedCornerShape(10.dp))
                                    .background(
                                        if (tag == "MAT") Color(0xFFF59E0B) else Color(0xFF22C55E).copy(alpha = 0.25f)
                                    )
                                    .padding(horizontal = 10.dp, vertical = 6.dp)
                            ) {
                                Text(
                                    text = tag,
                                    color = if (tag == "MAT") Color(0xFF0F172A) else Color(0xFF4ADE80),
                                    fontWeight = FontWeight.ExtraBold,
                                    fontSize = 12.sp
                                )
                            }
                        }
                    }
                } else {
                    Row(
                        modifier = Modifier.padding(horizontal = 16.dp, vertical = 14.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Box(
                            modifier = Modifier
                                .size(10.dp)
                                .clip(CircleShape)
                                .background(
                                    when {
                                        state.handDetected -> Color(0xFFF59E0B)
                                        state.isSimulatedBoard -> Color(0xFF38BDF8)
                                        state.isBoardValid -> Color(0xFF22C55E)
                                        else -> Color(0xFF38BDF8)
                                    }
                                )
                        )
                        Spacer(modifier = Modifier.width(10.dp))
                        Text(
                            text = state.statusMessage,
                            color = Color.White,
                            fontSize = 15.sp,
                            fontWeight = FontWeight.SemiBold
                        )
                    }
                }
            }

            // Subtle badge shown only when fun virtual AR pieces mode is active on an empty board
            if (state.isSimulatedBoard && !state.isManualCalibrationMode) {
                Surface(
                    shape = RoundedCornerShape(20.dp),
                    color = Color(0xD90284C7)
                ) {
                    Text(
                        text = "✨ Échiquier vide — Pièces AR simulées",
                        color = Color.White,
                        fontSize = 12.sp,
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 5.dp)
                    )
                }
            }
        }

        // 4. Bottom Dock
        Column(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .safeDrawingPadding()
                .padding(horizontal = 16.dp, vertical = 14.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            // Interactive controls for Empty-Board Virtual AR Simulation
            AnimatedVisibility(
                visible = state.isSimulatedBoard && !state.isManualCalibrationMode,
                enter = fadeIn(),
                exit = fadeOut()
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Button(
                        onClick = controller::playSimulatedBestMove,
                        enabled = state.analysis?.bestMove != null,
                        colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF22C55E)),
                        shape = RoundedCornerShape(12.dp),
                        modifier = Modifier.weight(1f).height(44.dp)
                    ) {
                        Icon(Icons.Default.PlayArrow, contentDescription = null, tint = Color(0xFF052E16))
                        Spacer(modifier = Modifier.width(6.dp))
                        Text(
                            text = "Jouer le coup AR",
                            color = Color(0xFF052E16),
                            fontWeight = FontWeight.ExtraBold,
                            fontSize = 14.sp
                        )
                    }
                    LabeledActionPill(
                        icon = Icons.Default.Refresh,
                        label = "Reset",
                        active = false,
                        onClick = controller::resetSimulatedBoard
                    )
                }
            }

            // Optional 2D Mini-Board drawer
            AnimatedVisibility(
                visible = state.showMiniBoard && !state.isManualCalibrationMode,
                enter = fadeIn(),
                exit = fadeOut()
            ) {
                Surface(
                    shape = RoundedCornerShape(16.dp),
                    color = Color(0xE60F172A),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Row(
                        modifier = Modifier.padding(12.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        MiniBoardOverlay(
                            board = state.detectedBoard,
                            bestMove = state.analysis?.bestMove?.move,
                            onEditSquare = controller::setManualSquarePiece
                        )
                        Column(
                            modifier = Modifier.weight(1f),
                            verticalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            Text(
                                text = "Touchez une case pour corriger une pièce.",
                                color = Color(0xFFCBD5E1),
                                fontSize = 12.sp
                            )
                            LabeledActionPill(
                                icon = if (state.isPositionLocked) Icons.Default.Lock else Icons.Default.LockOpen,
                                label = if (state.isPositionLocked) "Position figée" else "Figer la position",
                                active = state.isPositionLocked,
                                modifier = Modifier.fillMaxWidth(),
                                onClick = controller::toggleLockPosition
                            )
                            if (state.manualOverrides.isNotEmpty()) {
                                TextButton(
                                    onClick = controller::clearManualOverrides,
                                    modifier = Modifier.fillMaxWidth()
                                ) {
                                    Icon(Icons.Default.Refresh, contentDescription = null, tint = Color(0xFF38BDF8), modifier = Modifier.size(16.dp))
                                    Spacer(modifier = Modifier.width(6.dp))
                                    Text("Effacer corrections", color = Color(0xFF38BDF8), fontSize = 12.sp)
                                }
                            }
                        }
                    }
                }
            }

            // Calibration confirm button OR compact 3-button labeled bar
            if (state.isManualCalibrationMode) {
                Button(
                    onClick = controller::toggleManualCalibration,
                    colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF22C55E)),
                    shape = RoundedCornerShape(14.dp),
                    modifier = Modifier.fillMaxWidth().height(48.dp)
                ) {
                    Icon(Icons.Default.Check, contentDescription = null, tint = Color(0xFF052E16))
                    Spacer(modifier = Modifier.width(8.dp))
                    Text(
                        text = "Valider les 4 coins",
                        color = Color(0xFF052E16),
                        fontWeight = FontWeight.Bold,
                        fontSize = 15.sp
                    )
                }
            } else {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    LabeledActionPill(
                        icon = Icons.Default.GridView,
                        label = "Plateau",
                        active = state.showMiniBoard,
                        modifier = Modifier.weight(1f),
                        onClick = controller::toggleMiniBoard
                    )
                    LabeledActionPill(
                        icon = Icons.AutoMirrored.Filled.RotateRight,
                        label = "Pivoter",
                        active = false,
                        modifier = Modifier.weight(1f),
                        onClick = controller::rotateBoardClockwise
                    )
                    LabeledActionPill(
                        icon = Icons.Default.CropFree,
                        label = "Coins",
                        active = false,
                        modifier = Modifier.weight(1f),
                        onClick = controller::toggleManualCalibration
                    )
                }
            }

            // Large, unmistakable Turn Switcher (White vs Black)
            Surface(
                shape = RoundedCornerShape(16.dp),
                color = Color(0xE60F172A),
                modifier = Modifier
                    .fillMaxWidth()
                    .border(1.dp, Color.White.copy(alpha = 0.15f), RoundedCornerShape(16.dp))
            ) {
                Row(
                    modifier = Modifier.padding(5.dp),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    TurnToggleButton(
                        label = "♔  Blancs jouent",
                        selected = state.sideToMove == PieceColor.WHITE,
                        selectedBg = Color(0xFFF8FAFC),
                        selectedFg = Color(0xFF0F172A),
                        modifier = Modifier.weight(1f),
                        onClick = { controller.setSideToMove(PieceColor.WHITE) }
                    )
                    TurnToggleButton(
                        label = "♚  Noirs jouent",
                        selected = state.sideToMove == PieceColor.BLACK,
                        selectedBg = Color(0xFFF59E0B),
                        selectedFg = Color(0xFF0F172A),
                        modifier = Modifier.weight(1f),
                        onClick = { controller.setSideToMove(PieceColor.BLACK) }
                    )
                }
            }
        }
    }
}

@Composable
private fun LabeledActionPill(
    icon: ImageVector,
    label: String,
    active: Boolean,
    modifier: Modifier = Modifier,
    onClick: () -> Unit
) {
    val bg = if (active) Color(0xFF0EA5E9) else Color(0xCC0F172A)
    Row(
        modifier = modifier
            .clip(RoundedCornerShape(12.dp))
            .background(bg)
            .clickable(onClick = onClick)
            .padding(horizontal = 10.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.Center
    ) {
        Icon(icon, contentDescription = label, tint = Color.White, modifier = Modifier.size(18.dp))
        Spacer(modifier = Modifier.width(6.dp))
        Text(text = label, color = Color.White, fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
    }
}

@Composable
private fun TurnToggleButton(
    label: String,
    selected: Boolean,
    selectedBg: Color,
    selectedFg: Color,
    modifier: Modifier = Modifier,
    onClick: () -> Unit
) {
    val bg = if (selected) selectedBg else Color.Transparent
    val fg = if (selected) selectedFg else Color(0xFF94A3B8)
    Box(
        modifier = modifier
            .clip(RoundedCornerShape(12.dp))
            .background(bg)
            .clickable(onClick = onClick)
            .padding(vertical = 12.dp),
        contentAlignment = Alignment.Center
    ) {
        Text(text = label, color = fg, fontWeight = FontWeight.ExtraBold, fontSize = 14.sp)
    }
}
