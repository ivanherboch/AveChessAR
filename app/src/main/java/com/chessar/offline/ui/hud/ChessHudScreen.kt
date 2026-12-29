package com.chessar.offline.ui.hud

import android.view.ViewGroup
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.tween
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
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.Cameraswitch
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
import androidx.compose.material3.IconButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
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

/**
 * Minimal, self-explanatory AR Chess HUD with:
 * - Instant AR Photo Capture button (saves photo with red AR hats straight to Gallery)
 * - Front / Back camera switch for selfies or group shots
 * - Empty-board 3D virtual AR pieces mode
 */
@Composable
fun ChessHudScreen(controller: ChessArController) {
    val state by controller.uiState.collectAsState()
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val cameraExecutor = remember { Executors.newSingleThreadExecutor() }
    var previewViewRef by remember { mutableStateOf<PreviewView?>(null) }

    // Camera shutter flash animation
    val flashAlpha = remember { Animatable(0f) }
    LaunchedEffect(state.photoFlashCounter) {
        if (state.photoFlashCounter > 0) {
            flashAlpha.snapTo(0.85f)
            flashAlpha.animateTo(0f, animationSpec = tween(260))
        }
    }

    // Re-bind CameraX whenever user toggles Front / Back camera
    LaunchedEffect(previewViewRef, state.useFrontCamera) {
        val pv = previewViewRef ?: return@LaunchedEffect
        val providerFuture = ProcessCameraProvider.getInstance(context)
        providerFuture.addListener({
            val cameraProvider = providerFuture.get()
            val preview = Preview.Builder().build().also {
                it.surfaceProvider = pv.surfaceProvider
            }
            val resolutionSelector = androidx.camera.core.resolutionselector.ResolutionSelector.Builder()
                .setResolutionStrategy(
                    androidx.camera.core.resolutionselector.ResolutionStrategy(
                        android.util.Size(1280, 960),
                        androidx.camera.core.resolutionselector.ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                    )
                )
                .build()
            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(resolutionSelector)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also {
                    it.setAnalyzer(cameraExecutor) { proxy ->
                        controller.processCameraFrame(proxy)
                    }
                }
            val selector = if (state.useFrontCamera) {
                CameraSelector.DEFAULT_FRONT_CAMERA
            } else {
                CameraSelector.DEFAULT_BACK_CAMERA
            }
            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(lifecycleOwner, selector, preview, analysis)
            } catch (_: Exception) {
            }
        }, ContextCompat.getMainExecutor(context))
    }

    DisposableEffect(Unit) {
        onDispose { cameraExecutor.shutdown() }
    }

    Box(modifier = Modifier.fillMaxSize().background(Color.Black)) {
        // 1. Live CameraX Preview
        AndroidView(
            modifier = Modifier.fillMaxSize(),
            factory = { ctx ->
                PreviewView(ctx).apply {
                    layoutParams = ViewGroup.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        ViewGroup.LayoutParams.MATCH_PARENT
                    )
                    scaleType = PreviewView.ScaleType.FILL_CENTER
                    previewViewRef = this
                }
            }
        )

        // 2. 3D AR Overlay (move arrow + virtual 3D pieces when empty + 360-degree red hats on humans)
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

        // White shutter flash overlay
        if (flashAlpha.value > 0.01f) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Color.White.copy(alpha = flashAlpha.value))
            )
        }

        // 3. Top Recommendation / Status Pill + Camera Switcher
        Column(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .fillMaxWidth()
                .safeDrawingPadding()
                .padding(horizontal = 16.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Surface(
                    shape = RoundedCornerShape(18.dp),
                    color = Color(0xD90F172A),
                    modifier = Modifier.weight(1f)
                ) {
                    val analysis = state.analysis
                    val best = analysis?.bestMove
                    if (best != null && !state.isManualCalibrationMode && !state.handDetected && !state.useFrontCamera) {
                        Row(
                            modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                val pieceGlyph = analysis.movingPiece?.unicodeSymbol
                                    ?: if (state.sideToMove == PieceColor.WHITE) "♔" else "♚"
                                Text(text = pieceGlyph, fontSize = 24.sp, color = Color.White)
                                Spacer(modifier = Modifier.width(8.dp))
                                Column {
                                    Text(
                                        text = best.move.readableArrow,
                                        color = Color(0xFF4ADE80),
                                        fontSize = 20.sp,
                                        fontWeight = FontWeight.ExtraBold
                                    )
                                    Text(
                                        text = best.formatFrenchAdvantage(analysis.sideToMove),
                                        color = Color(0xFFCBD5E1),
                                        fontSize = 12.sp,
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
                                        .padding(horizontal = 9.dp, vertical = 5.dp)
                                ) {
                                    Text(
                                        text = tag,
                                        color = if (tag == "MAT") Color(0xFF0F172A) else Color(0xFF4ADE80),
                                        fontWeight = FontWeight.ExtraBold,
                                        fontSize = 11.sp
                                    )
                                }
                            }
                        }
                    } else {
                        Row(
                            modifier = Modifier.padding(horizontal = 14.dp, vertical = 13.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Box(
                                modifier = Modifier
                                    .size(9.dp)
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
                                text = if (state.useFrontCamera) "Mode selfie — chapeaux AR" else state.statusMessage,
                                color = Color.White,
                                fontSize = 14.sp,
                                fontWeight = FontWeight.SemiBold,
                                maxLines = 1
                            )
                        }
                    }
                }

                // Front / Back Camera Switcher button
                Surface(
                    shape = CircleShape,
                    color = Color(0xD90F172A),
                    modifier = Modifier.size(46.dp)
                ) {
                    IconButton(onClick = controller::toggleCameraLens) {
                        Icon(
                            imageVector = Icons.Default.Cameraswitch,
                            contentDescription = "Changer de caméra",
                            tint = Color.White,
                            modifier = Modifier.size(22.dp)
                        )
                    }
                }
            }

            // Photo saved confirmation toast
            AnimatedVisibility(visible = state.photoFeedback != null, enter = fadeIn(), exit = fadeOut()) {
                Surface(
                    shape = RoundedCornerShape(20.dp),
                    color = Color(0xE622C55E)
                ) {
                    Text(
                        text = state.photoFeedback ?: "",
                        color = Color(0xFF052E16),
                        fontSize = 13.sp,
                        fontWeight = FontWeight.ExtraBold,
                        modifier = Modifier.padding(horizontal = 16.dp, vertical = 6.dp)
                    )
                }
            }

            // Empty-board virtual pieces indicator
            if (state.isSimulatedBoard && !state.isManualCalibrationMode && !state.useFrontCamera) {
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
                visible = state.isSimulatedBoard && !state.isManualCalibrationMode && !state.useFrontCamera,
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

            // Calibration confirm button OR compact action bar with Photo shutter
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
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    LabeledActionPill(
                        icon = Icons.Default.CameraAlt,
                        label = "Photo",
                        active = false,
                        accentBg = Color(0xFFDC2626),
                        modifier = Modifier.weight(1f),
                        onClick = controller::capturePhoto
                    )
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
            if (!state.useFrontCamera) {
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
}

@Composable
private fun LabeledActionPill(
    icon: ImageVector,
    label: String,
    active: Boolean,
    modifier: Modifier = Modifier,
    accentBg: Color? = null,
    onClick: () -> Unit
) {
    val bg = accentBg ?: if (active) Color(0xFF0EA5E9) else Color(0xCC0F172A)
    Row(
        modifier = modifier
            .clip(RoundedCornerShape(12.dp))
            .background(bg)
            .clickable(onClick = onClick)
            .padding(horizontal = 8.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.Center
    ) {
        Icon(icon, contentDescription = label, tint = Color.White, modifier = Modifier.size(17.dp))
        Spacer(modifier = Modifier.width(5.dp))
        Text(text = label, color = Color.White, fontSize = 12.sp, fontWeight = FontWeight.SemiBold, maxLines = 1)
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
