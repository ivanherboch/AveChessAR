package com.chessar.offline.vision

import android.graphics.Bitmap
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import java.util.concurrent.TimeUnit

data class DetectedHead(
    val centerX: Float,
    val topY: Float,
    val width: Float,
    val height: Float,
    val rollDegrees: Float
)

/**
 * 100% offline multi-human head detector backed by bundled ML Kit Face Detection.
 * Returns every detected person's forehead position, head size, and tilt angle so red AR hats
 * sit naturally on all humans in the camera frame.
 */
class HumanHeadDetector : AutoCloseable {

    private val detector: FaceDetector = FaceDetection.getClient(
        FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setMinFaceSize(0.06f)
            .enableTracking()
            .build()
    )

    fun detectHeads(uprightBitmap: Bitmap): List<DetectedHead> {
        return try {
            val image = InputImage.fromBitmap(uprightBitmap, 0)
            val faces = Tasks.await(detector.process(image), 120, TimeUnit.MILLISECONDS)
            faces.map { face ->
                val box = face.boundingBox
                DetectedHead(
                    centerX = box.exactCenterX(),
                    topY = box.top.toFloat(),
                    width = box.width().toFloat(),
                    height = box.height().toFloat(),
                    rollDegrees = face.headEulerAngleZ
                )
            }
        } catch (_: Exception) {
            emptyList()
        }
    }

    override fun close() {
        runCatching { detector.close() }
    }
}
