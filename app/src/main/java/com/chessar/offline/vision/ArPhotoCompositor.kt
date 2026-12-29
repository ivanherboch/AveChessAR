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
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Composites the live camera frame with all tilted red AR hats and saves the photo directly
 * into the phone's Gallery (Pictures/AveChessAR/) using scoped MediaStore (zero extra permissions).
 */
object ArPhotoCompositor {

    fun savePhotoWithHats(
        context: Context,
        cameraBitmap: Bitmap,
        heads: List<DetectedHead>
    ): String? {
        val output = cameraBitmap.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(output)

        for (head in heads) {
            drawRedHatOnCanvas(canvas, head, output.width.toFloat(), output.height.toFloat())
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
                fileName
            } else {
                val dir = File(
                    context.getExternalFilesDir(Environment.DIRECTORY_PICTURES),
                    "AveChessAR"
                ).apply { mkdirs() }
                val file = File(dir, fileName)
                FileOutputStream(file).use { stream ->
                    output.compress(Bitmap.CompressFormat.JPEG, 95, stream)
                }
                fileName
            }
        } catch (_: Exception) {
            null
        } finally {
            output.recycle()
        }
    }

    private fun drawRedHatOnCanvas(canvas: Canvas, head: DetectedHead, imgW: Float, imgH: Float) {
        val cx = head.centerX
        val by = head.topY + head.height * 0.04f
        val brimW = (head.width * 1.55f).coerceIn(50f, imgW * 0.9f)
        val brimH = (brimW * 0.24f).coerceAtLeast(14f)
        val crownW = brimW * 0.64f
        val crownH = (head.height * 0.68f).coerceIn(32f, imgH * 0.45f)

        canvas.save()
        canvas.rotate(-head.rollDegrees, cx, by)

        val paint = Paint(Paint.ANTI_ALIAS_FLAG)

        // 1. Forehead drop shadow
        paint.style = Paint.Style.FILL
        paint.shader = null
        paint.color = Color.argb(90, 0, 0, 0)
        canvas.drawOval(
            RectF(cx - brimW * 0.48f, by - brimH * 0.15f, cx + brimW * 0.48f, by + brimH * 0.70f),
            paint
        )

        // 2. Curved crimson brim
        val brimRect = RectF(cx - brimW * 0.5f, by - brimH * 0.52f, cx + brimW * 0.5f, by + brimH * 0.48f)
        paint.shader = LinearGradient(
            cx - brimW * 0.5f, by, cx + brimW * 0.5f, by,
            intArrayOf(0xFF991B1B.toInt(), 0xFFEF4444.toInt(), 0xFFDC2626.toInt(), 0xFF7F1D1D.toInt()),
            null, Shader.TileMode.CLAMP
        )
        canvas.drawOval(brimRect, paint)

        paint.shader = null
        paint.style = Paint.Style.STROKE
        paint.strokeWidth = 2.5f
        paint.color = Color.argb(165, 252, 165, 165)
        canvas.drawOval(brimRect, paint)

        // 3. Sculpted fedora crown
        val crownPath = Path().apply {
            moveTo(cx - crownW * 0.52f, by - brimH * 0.05f)
            cubicTo(
                cx - crownW * 0.54f, by - crownH * 0.65f,
                cx - crownW * 0.38f, by - crownH * 1.02f,
                cx - crownW * 0.16f, by - crownH * 0.96f
            )
            quadTo(cx, by - crownH * 0.84f, cx + crownW * 0.16f, by - crownH * 0.96f)
            cubicTo(
                cx + crownW * 0.38f, by - crownH * 1.02f,
                cx + crownW * 0.54f, by - crownH * 0.65f,
                cx + crownW * 0.52f, by - brimH * 0.05f
            )
            quadTo(cx, by + brimH * 0.18f, cx - crownW * 0.52f, by - brimH * 0.05f)
            close()
        }
        paint.style = Paint.Style.FILL
        paint.shader = LinearGradient(
            cx - crownW * 0.55f, by, cx + crownW * 0.55f, by,
            intArrayOf(0xFFB91C1C.toInt(), 0xFFEF4444.toInt(), 0xFFDC2626.toInt(), 0xFF991B1B.toInt()),
            null, Shader.TileMode.CLAMP
        )
        canvas.drawPath(crownPath, paint)

        paint.shader = null
        paint.style = Paint.Style.STROKE
        paint.strokeWidth = 2.5f
        paint.color = 0xFF7F1D1D.toInt()
        canvas.drawPath(crownPath, paint)

        // 4. Dark ribbon band + gold buckle
        val bandH = (crownH * 0.18f).coerceAtLeast(7f)
        val bandTop = by - bandH - brimH * 0.02f
        val bandPath = Path().apply {
            moveTo(cx - crownW * 0.51f, bandTop)
            quadTo(cx, bandTop + bandH * 0.45f, cx + crownW * 0.51f, bandTop)
            lineTo(cx + crownW * 0.52f, bandTop + bandH)
            quadTo(cx, bandTop + bandH * 1.45f, cx - crownW * 0.52f, bandTop + bandH)
            close()
        }
        paint.style = Paint.Style.FILL
        paint.color = 0xFF1E293B.toInt()
        canvas.drawPath(bandPath, paint)

        val buckleW = bandH * 1.15f
        val buckleX = cx - crownW * 0.24f
        val buckleY = bandTop + bandH * 0.18f
        paint.style = Paint.Style.STROKE
        paint.strokeWidth = 3f
        paint.color = 0xFFF59E0B.toInt()
        canvas.drawRect(buckleX, buckleY, buckleX + buckleW, buckleY + bandH * 0.85f, paint)

        // 5. Left glossy highlight
        val shinePath = Path().apply {
            moveTo(cx - crownW * 0.30f, by - crownH * 0.78f)
            quadTo(cx - crownW * 0.36f, by - crownH * 0.50f, cx - crownW * 0.31f, by - crownH * 0.28f)
        }
        paint.style = Paint.Style.STROKE
        paint.strokeCap = Paint.Cap.ROUND
        paint.strokeWidth = (crownW * 0.06f).coerceIn(2.5f, 7f)
        paint.color = Color.argb(72, 255, 255, 255)
        canvas.drawPath(shinePath, paint)

        canvas.restore()
    }
}
