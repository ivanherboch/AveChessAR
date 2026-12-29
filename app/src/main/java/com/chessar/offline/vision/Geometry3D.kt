package com.chessar.offline.vision

import com.chessar.offline.chess.Square
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.sqrt

data class Point2D(val x: Float, val y: Float)

/**
 * The four semantic corners of the chessboard in image pixel coordinates:
 * - a8: top-left in canonical White-at-bottom view -> board (0, 0)
 * - h8: top-right -> board (8, 0)
 * - h1: bottom-right -> board (8, 8)
 * - a1: bottom-left -> board (0, 8)
 */
data class BoardCorners(
    val a8: Point2D,
    val h8: Point2D,
    val h1: Point2D,
    val a1: Point2D
) {
    fun asOrderedList(): List<Point2D> = listOf(a8, h8, h1, a1)

    /**
     * Rotates the logical board coordinates clockwise by [quarterTurns] * 90 degrees.
     */
    fun rotated(quarterTurns: Int): BoardCorners {
        val turns = ((quarterTurns % 4) + 4) % 4
        return when (turns) {
            0 -> this
            1 -> BoardCorners(a8 = a1, h8 = a8, h1 = h8, a1 = h1)
            2 -> BoardCorners(a8 = h1, h8 = a1, h1 = a8, a1 = h8)
            3 -> BoardCorners(a8 = h8, h8 = h1, h1 = a1, a1 = a8)
            else -> this
        }
    }

    /**
     * Orders these 4 physical corners into a canonical CAMERA-UPRIGHT quad where the edge
     * closest to the bottom of the camera image is the bottom edge (a1..h1), and returns
     * `(cameraUprightCorners, quarterTurnsToReachThis)` such that
     * `cameraUprightCorners.rotated(turns) == this`.
     *
     * Crucial CV fix: feeding a camera-upright warp into YOLO11m keeps 3D chess pieces standing
     * upright regardless of whether the user films from White's side, Black's side, or sideways!
     */
    fun toCameraUpright(): Pair<BoardCorners, Int> {
        var bestTurns = 0
        var bestBottomY = -Float.MAX_VALUE
        // Find which rotation R puts the bottom edge (a1, h1) lowest on the camera image (largest Y)
        for (r in 0..3) {
            val cand = this.rotated((4 - r) % 4)
            val bottomEdgeY = (cand.a1.y + cand.h1.y) * 0.5f - (cand.a8.y + cand.h8.y) * 0.5f
            if (bottomEdgeY > bestBottomY) {
                bestBottomY = bottomEdgeY
                bestTurns = r
            }
        }
        val upright = this.rotated((4 - bestTurns) % 4)
        return upright to bestTurns
    }

    /** Unsigned shoelace area in pixels^2. */
    fun area(): Float {
        val pts = asOrderedList()
        var sum = 0f
        for (i in 0 until 4) {
            val p1 = pts[i]
            val p2 = pts[(i + 1) % 4]
            sum += p1.x * p2.y - p2.x * p1.y
        }
        return abs(sum) * 0.5f
    }

    fun isConvexQuad(): Boolean {
        val pts = asOrderedList()
        var sign = 0f
        for (i in 0 until 4) {
            val a = pts[i]
            val b = pts[(i + 1) % 4]
            val c = pts[(i + 2) % 4]
            val cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x)
            if (abs(cross) < 1e-3f) return false
            if (sign == 0f) sign = cross else if (sign * cross < 0f) return false
        }
        return true
    }

    companion object {
        /** Normalizes 4 arbitrary corner points into a clockwise camera-upright quad (TL, TR, BR, BL). */
        fun fromUnorderedQuad(points: List<Point2D>): BoardCorners {
            require(points.size == 4)
            val cx = points.map { it.x }.average().toFloat()
            val cy = points.map { it.y }.average().toFloat()
            val cw = points.sortedBy { atan2((it.y - cy).toDouble(), (it.x - cx).toDouble()) }
            val tlIdx = cw.indices.minByOrNull { cw[it].x + cw[it].y } ?: 0
            val raw = BoardCorners(
                a8 = cw[tlIdx],
                h8 = cw[(tlIdx + 1) % 4],
                h1 = cw[(tlIdx + 2) % 4],
                a1 = cw[(tlIdx + 3) % 4]
            )
            return raw.toCameraUpright().first
        }
    }
}

/**
 * 1-Euro low-pass filter for smooth, low-latency AR corner stabilization at 60 FPS.
 */
class OneEuroFilter(
    private val minCutoff: Float = 1.2f,
    private val beta: Float = 0.02f,
    private val dCutoff: Float = 1.0f
) {
    private var prevX: Float? = null
    private var prevDx: Float = 0f
    private var prevTimeSec: Double? = null

    fun reset() {
        prevX = null
        prevDx = 0f
        prevTimeSec = null
    }

    fun filter(value: Float, timestampSec: Double): Float {
        val lastX = prevX
        val lastT = prevTimeSec
        if (lastX == null || lastT == null) {
            prevX = value
            prevDx = 0f
            prevTimeSec = timestampSec
            return value
        }
        val dt = (timestampSec - lastT).toFloat().coerceIn(1f / 240f, 0.5f)
        val dx = (value - lastX) / dt
        val alphaD = smoothingFactor(dt, dCutoff)
        val dxHat = alphaD * dx + (1f - alphaD) * prevDx

        val cutoff = minCutoff + beta * abs(dxHat)
        val alpha = smoothingFactor(dt, cutoff)
        val xHat = alpha * value + (1f - alpha) * lastX

        prevX = xHat
        prevDx = dxHat
        prevTimeSec = timestampSec
        return xHat
    }

    private fun smoothingFactor(dt: Float, cutoff: Float): Float {
        val r = (2.0 * PI * cutoff * dt).toFloat()
        return r / (r + 1f)
    }
}

class CornersSmoother {
    private val filters = Array(8) { OneEuroFilter(minCutoff = 1.6f, beta = 0.018f) }

    fun reset() = filters.forEach { it.reset() }

    fun smooth(corners: BoardCorners, timestampSec: Double): BoardCorners {
        return BoardCorners(
            a8 = Point2D(filters[0].filter(corners.a8.x, timestampSec), filters[1].filter(corners.a8.y, timestampSec)),
            h8 = Point2D(filters[2].filter(corners.h8.x, timestampSec), filters[3].filter(corners.h8.y, timestampSec)),
            h1 = Point2D(filters[4].filter(corners.h1.x, timestampSec), filters[5].filter(corners.h1.y, timestampSec)),
            a1 = Point2D(filters[6].filter(corners.a1.x, timestampSec), filters[7].filter(corners.a1.y, timestampSec))
        )
    }
}

/**
 * Projective & 3D pose projection helper for the chessboard plane (Z = 0), elevated AR objects (Z > 0),
 * and inverse touch-to-square picking (`imageToBoard` / `imageToSquare`).
 * Board coordinates: x in [0..8] (file a..h), y in [0..8] (rank 8..1, so a8=(0,0), h1=(8,8)).
 */
class BoardProjection private constructor(
    private val h: DoubleArray,    // 3x3 row-major homography board(8x8) -> image(px)
    private val hInv: DoubleArray, // 3x3 row-major inverse homography image(px) -> board(8x8)
    private val p3d: DoubleArray,  // 3x4 row-major camera projection matrix K * [r1, r2, r3, t]
    val cameraBoardPosition: Triple<Float, Float, Float> // 3D camera center in board-square units (bx, by, bz)
) {
    /** Projects a flat board point (bx in [0..8], by in [0..8]) at Z=0 into image pixels. */
    fun projectFlat(bx: Float, by: Float): Point2D {
        val x = h[0] * bx + h[1] * by + h[2]
        val y = h[3] * bx + h[4] * by + h[5]
        val w = h[6] * bx + h[7] * by + h[8]
        val invW = if (abs(w) > 1e-9) 1.0 / w else 1.0
        return Point2D((x * invW).toFloat(), (y * invW).toFloat())
    }

    /** Inverse homography: maps an image/screen point back onto the Z=0 board plane (bx, by). */
    fun imageToBoard(px: Float, py: Float): Point2D? {
        val x = hInv[0] * px + hInv[1] * py + hInv[2]
        val y = hInv[3] * px + hInv[4] * py + hInv[5]
        val w = hInv[6] * px + hInv[7] * py + hInv[8]
        if (abs(w) < 1e-9) return null
        return Point2D((x / w).toFloat(), (y / w).toFloat())
    }

    /** Maps an image/screen tap directly to a chess [Square] if inside the 8x8 board, or null if outside. */
    fun imageToSquare(px: Float, py: Float): Square? {
        val b = imageToBoard(px, py) ?: return null
        if (b.x < -0.15f || b.x > 8.15f || b.y < -0.15f || b.y > 8.15f) return null
        val file = b.x.toInt().coerceIn(0, 7)
        val topRow = b.y.toInt().coerceIn(0, 7)
        val rank = 7 - topRow
        return Square(file, rank)
    }

    /**
     * Projects a 3D point above the board (bz in board-square units; bz > 0 rises toward the camera).
     */
    fun project3D(bx: Float, by: Float, bz: Float): Point2D {
        if (abs(bz) < 1e-4f) return projectFlat(bx, by)
        val x = p3d[0] * bx + p3d[1] * by + p3d[2] * bz + p3d[3]
        val y = p3d[4] * bx + p3d[5] * by + p3d[6] * bz + p3d[7]
        val w = p3d[8] * bx + p3d[9] * by + p3d[10] * bz + p3d[11]
        val invW = if (abs(w) > 1e-9) 1.0 / w else 1.0
        return Point2D((x * invW).toFloat(), (y * invW).toFloat())
    }

    /** Returns the 4 image-space corners of a given chess square. */
    fun squareQuad(square: Square): List<Point2D> {
        val x0 = square.file.toFloat()
        val y0 = (7 - square.rank).toFloat()
        return listOf(
            projectFlat(x0, y0),
            projectFlat(x0 + 1f, y0),
            projectFlat(x0 + 1f, y0 + 1f),
            projectFlat(x0, y0 + 1f)
        )
    }

    /** Returns board coordinates (bx, by) of the center of a chess square. */
    fun squareCenterBoard(square: Square): Pair<Float, Float> {
        return (square.file + 0.5f) to (7 - square.rank + 0.5f)
    }

    companion object {
        fun fromCorners(corners: BoardCorners, imageWidth: Int, imageHeight: Int): BoardProjection? {
            val src = listOf(
                Point2D(0f, 0f),
                Point2D(8f, 0f),
                Point2D(8f, 8f),
                Point2D(0f, 8f)
            )
            val dst = corners.asOrderedList()
            val h = solveHomography(src, dst) ?: return null
            val hInv = invert3x3(h) ?: return null

            val f = 1.05 * maxOf(imageWidth, imageHeight).toDouble()
            val cx = imageWidth * 0.5
            val cy = imageHeight * 0.5

            // K^-1 * H columns
            val c1 = doubleArrayOf((h[0] - cx * h[6]) / f, (h[3] - cy * h[6]) / f, h[6])
            val c2 = doubleArrayOf((h[1] - cx * h[7]) / f, (h[4] - cy * h[7]) / f, h[7])
            val ct = doubleArrayOf((h[2] - cx * h[8]) / f, (h[5] - cy * h[8]) / f, h[8])

            val n1 = norm(c1)
            val n2 = norm(c2)
            val scale = (n1 + n2) * 0.5
            if (scale < 1e-9) return null

            val sign = if (ct[2] / scale < 0.0) -1.0 else 1.0
            val s = scale * sign

            val r1 = doubleArrayOf(c1[0] / s, c1[1] / s, c1[2] / s)
            val r2 = doubleArrayOf(c2[0] / s, c2[1] / s, c2[2] / s)
            val t = doubleArrayOf(ct[0] / s, ct[1] / s, ct[2] / s)

            // Orthonormalize [r1, r2, r3] via polar/Gram-Schmidt refinement for rock-solid 3D pose
            var r3 = cross(r1, r2)
            val r3Norm = norm(r3)
            if (r3Norm > 1e-9) {
                r3 = doubleArrayOf(r3[0] / r3Norm, r3[1] / r3Norm, r3[2] / r3Norm)
            }
            val toCam = doubleArrayOf(
                -(4.0 * r1[0] + 4.0 * r2[0] + t[0]),
                -(4.0 * r1[1] + 4.0 * r2[1] + t[1]),
                -(4.0 * r1[2] + 4.0 * r2[2] + t[2])
            )
            if (dot(r3, toCam) < 0.0) {
                r3 = doubleArrayOf(-r3[0], -r3[1], -r3[2])
            }

            // Camera optical center in board 3D coordinates: C_board = -R^T * t
            val camBx = -dot(r1, t).toFloat()
            val camBy = -dot(r2, t).toFloat()
            val camBz = abs(dot(r3, t)).toFloat().coerceAtLeast(3f)

            val p3d = DoubleArray(12)
            val cols = arrayOf(r1, r2, r3, t)
            for (j in 0 until 4) {
                val col = cols[j]
                p3d[0 * 4 + j] = f * col[0] + cx * col[2]
                p3d[1 * 4 + j] = f * col[1] + cy * col[2]
                p3d[2 * 4 + j] = col[2]
            }

            return BoardProjection(h, hInv, p3d, Triple(camBx, camBy, camBz))
        }

        fun solveHomography(src: List<Point2D>, dst: List<Point2D>): DoubleArray? {
            if (src.size != 4 || dst.size != 4) return null
            val a = Array(8) { DoubleArray(9) }
            for (i in 0 until 4) {
                val sx = src[i].x.toDouble()
                val sy = src[i].y.toDouble()
                val dx = dst[i].x.toDouble()
                val dy = dst[i].y.toDouble()

                a[2 * i][0] = sx; a[2 * i][1] = sy; a[2 * i][2] = 1.0
                a[2 * i][6] = -dx * sx; a[2 * i][7] = -dx * sy; a[2 * i][8] = dx

                a[2 * i + 1][3] = sx; a[2 * i + 1][4] = sy; a[2 * i + 1][5] = 1.0
                a[2 * i + 1][6] = -dy * sx; a[2 * i + 1][7] = -dy * sy; a[2 * i + 1][8] = dy
            }

            for (col in 0 until 8) {
                var pivot = col
                for (row in col + 1 until 8) {
                    if (abs(a[row][col]) > abs(a[pivot][col])) pivot = row
                }
                if (abs(a[pivot][col]) < 1e-10) return null
                val tmp = a[col]; a[col] = a[pivot]; a[pivot] = tmp

                val div = a[col][col]
                for (j in col until 9) a[col][j] /= div
                for (row in 0 until 8) {
                    if (row == col) continue
                    val factor = a[row][col]
                    for (j in col until 9) a[row][j] -= factor * a[col][j]
                }
            }

            return doubleArrayOf(
                a[0][8], a[1][8], a[2][8],
                a[3][8], a[4][8], a[5][8],
                a[6][8], a[7][8], 1.0
            )
        }

        private fun invert3x3(m: DoubleArray): DoubleArray? {
            val c00 = m[4] * m[8] - m[5] * m[7]
            val c01 = -(m[3] * m[8] - m[5] * m[6])
            val c02 = m[3] * m[7] - m[4] * m[6]
            val det = m[0] * c00 + m[1] * c01 + m[2] * c02
            if (abs(det) < 1e-12) return null
            val invDet = 1.0 / det
            return doubleArrayOf(
                c00 * invDet,
                -(m[1] * m[8] - m[2] * m[7]) * invDet,
                (m[1] * m[5] - m[2] * m[4]) * invDet,
                c01 * invDet,
                (m[0] * m[8] - m[2] * m[6]) * invDet,
                -(m[0] * m[5] - m[2] * m[3]) * invDet,
                c02 * invDet,
                -(m[0] * m[7] - m[1] * m[6]) * invDet,
                (m[0] * m[4] - m[1] * m[3]) * invDet
            )
        }

        private fun norm(v: DoubleArray): Double = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        private fun dot(a: DoubleArray, b: DoubleArray): Double = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
        private fun cross(a: DoubleArray, b: DoubleArray): DoubleArray = doubleArrayOf(
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]
        )
    }
}
