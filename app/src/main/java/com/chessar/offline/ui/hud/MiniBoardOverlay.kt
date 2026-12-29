package com.chessar.offline.ui.hud

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.chessar.offline.chess.BoardState
import com.chessar.offline.chess.ChessMove
import com.chessar.offline.chess.Piece
import com.chessar.offline.chess.PieceColor
import com.chessar.offline.chess.PieceType
import com.chessar.offline.chess.Square

/**
 * Interactive 2D mini-board displayed in the corner of the AR HUD.
 * Shows the exact reconstructed position fed to Stockfish; tapping any square lets the user
 * fix an occluded piece in one second.
 */
@Composable
fun MiniBoardOverlay(
    board: BoardState?,
    bestMove: ChessMove?,
    onEditSquare: (Square, Piece?) -> Unit,
    modifier: Modifier = Modifier
) {
    var editingSquare by remember { mutableStateOf<Square?>(null) }

    Surface(
        modifier = modifier
            .size(144.dp)
            .clip(RoundedCornerShape(10.dp))
            .border(1.5.dp, Color.White.copy(alpha = 0.35f), RoundedCornerShape(10.dp)),
        color = Color(0xDD0F172A)
    ) {
        Column(modifier = Modifier.padding(3.dp)) {
            for (rank in 7 downTo 0) {
                Row(modifier = Modifier.weight(1f).fillMaxWidth()) {
                    for (file in 0..7) {
                        val sq = Square(file, rank)
                        val isLight = (file + rank) % 2 != 0
                        val isFrom = bestMove?.from == sq
                        val isTo = bestMove?.to == sq
                        val bg = when {
                            isTo -> Color(0xFF22C55E)
                            isFrom -> Color(0xFF0EA5E9)
                            isLight -> Color(0xFFE2E8F0)
                            else -> Color(0xFF475569)
                        }
                        val piece = board?.get(sq)
                        Box(
                            modifier = Modifier
                                .weight(1f)
                                .aspectRatio(1f)
                                .background(bg)
                                .clickable { editingSquare = sq },
                            contentAlignment = Alignment.Center
                        ) {
                            if (piece != null) {
                                Text(
                                    text = piece.unicodeSymbol,
                                    fontSize = 11.sp,
                                    color = if (piece.color == PieceColor.WHITE) Color(0xFF0F172A) else Color.Black,
                                    fontWeight = FontWeight.Bold
                                )
                            }
                        }
                    }
                }
            }
        }
    }

    val targetSq = editingSquare
    if (targetSq != null) {
        PiecePickerDialog(
            square = targetSq,
            onSelect = { piece ->
                onEditSquare(targetSq, piece)
                editingSquare = null
            },
            onDismiss = { editingSquare = null }
        )
    }
}

@Composable
private fun PiecePickerDialog(
    square: Square,
    onSelect: (Piece?) -> Unit,
    onDismiss: () -> Unit
) {
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Corriger la case ${square.algebraic.uppercase()}") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text("Pièces Blanches", fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    PieceType.entries.forEach { type ->
                        val p = Piece(PieceColor.WHITE, type)
                        Button(
                            onClick = { onSelect(p) },
                            modifier = Modifier.weight(1f),
                            contentPadding = androidx.compose.foundation.layout.PaddingValues(0.dp)
                        ) {
                            Text(p.unicodeSymbol, fontSize = 18.sp)
                        }
                    }
                }
                Text("Pièces Noires", fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    PieceType.entries.forEach { type ->
                        val p = Piece(PieceColor.BLACK, type)
                        Button(
                            onClick = { onSelect(p) },
                            modifier = Modifier.weight(1f),
                            contentPadding = androidx.compose.foundation.layout.PaddingValues(0.dp)
                        ) {
                            Text(p.unicodeSymbol, fontSize = 18.sp)
                        }
                    }
                }
                Spacer(modifier = Modifier.height(4.dp))
                TextButton(onClick = { onSelect(null) }, modifier = Modifier.fillMaxWidth()) {
                    Text("Vider la case", color = Color(0xFFEF4444))
                }
            }
        },
        confirmButton = {
            TextButton(onClick = onDismiss) { Text("Annuler") }
        }
    )
}
