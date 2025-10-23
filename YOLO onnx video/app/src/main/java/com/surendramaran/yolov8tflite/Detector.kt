package com.surendramaran.yolov8tflite

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import ai.onnxruntime.*
import java.io.IOException
import java.io.BufferedReader
import java.io.InputStream
import java.io.InputStreamReader
import java.nio.FloatBuffer
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max
import kotlin.math.min
import android.graphics.RectF

class Detector(
    private val context: Context,
    private val modelPath: String,
    private val labelPath: String,
    private val detectorListener: DetectorListener
) {
    private var labels = mutableListOf<String>()

    // Model input size (change if your model uses different size)
    private val inputWidth = 640
    private val inputHeight = 640

    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null

    fun setup() {
        try {
            env = OrtEnvironment.getEnvironment()
            // copy model from assets to internal storage (so createSession works reliably)
            val outFile = File(context.filesDir, modelPath)
            if (!outFile.exists()) {
                context.assets.open(modelPath).use { inp ->
                    FileOutputStream(outFile).use { out -> inp.copyTo(out) }
                }
            }
            val modelBytes = outFile.readBytes()
            session = env!!.createSession(modelBytes)

            // load labels exactly as before
            labels.clear()
            context.assets.open(labelPath).bufferedReader().useLines { lines ->
                labels = lines.filter { it.isNotEmpty() }.toMutableList()
            }

            Log.i(TAG, "Model & labels loaded. labels=${labels.size}")
        } catch (e: Exception) {
            Log.e(TAG, "Setup failed", e)
        }
    }

    fun detect(bitmap: Bitmap) {
        val sess = session ?: return
        val envLocal = env ?: return

        // Preprocess: scale -> put into FloatBuffer in R..., G..., B... order (0..1)
        val scaled = Bitmap.createScaledBitmap(bitmap, inputWidth, inputHeight, true)
        val pxCount = inputWidth * inputHeight
        val pixels = IntArray(pxCount)
        scaled.getPixels(pixels, 0, inputWidth, 0, 0, inputWidth, inputHeight)

        // create FloatBuffer of size pxCount * 3
        val floatBuf = FloatBuffer.allocate(pxCount * 3)
        // R plane
        for (i in 0 until pxCount) {
            val p = pixels[i]
            floatBuf.put(((p shr 16) and 0xFF) / 255f)
        }
        // G plane
        for (i in 0 until pxCount) {
            val p = pixels[i]
            floatBuf.put(((p shr 8) and 0xFF) / 255f)
        }
        // B plane
        for (i in 0 until pxCount) {
            val p = pixels[i]
            floatBuf.put((p and 0xFF) / 255f)
        }
        floatBuf.rewind()

        // Create direct ByteBuffer and wrap as FloatBuffer for ONNX
        val byteBuf = ByteBuffer.allocateDirect(floatBuf.capacity() * 4).order(ByteOrder.nativeOrder())
        val fb = byteBuf.asFloatBuffer()
        fb.put(floatBuf)
        fb.rewind()

        val inputTensor = OnnxTensor.createTensor(envLocal, fb, longArrayOf(1, 3, inputHeight.toLong(), inputWidth.toLong()))

        val start = SystemClock.uptimeMillis()
        val results = sess.run(mapOf("images" to inputTensor))
        val inferenceTime = SystemClock.uptimeMillis() - start

        try {
            val raw = results[0].value
            val output2D = extractOutput(raw, labels.size) // Array<FloatArray> with features 4 + C
            if (output2D.isEmpty()) {
                Log.i(TAG, "No predictions from model (output2D empty)")
                detectorListener.onEmptyDetect()
                return
            }

            // Parse rows: each row expected [cx, cy, w, h, class0, class1, ...] (normalized to 0..1)
            val detections = mutableListOf<DetectionResult>()
            val numClasses = labels.size
            for (row in output2D) {
                if (row.size < 4 + numClasses) continue
                val cx = row[0]
                val cy = row[1]
                val w = row[2]
                val h = row[3]

                val classScores = row.copyOfRange(4, 4 + numClasses)
                val bestIdx = classScores.indices.maxByOrNull { classScores[it] } ?: continue
                val bestScore = classScores[bestIdx]

                if (bestScore < CONF_THRESHOLD) continue

                // Convert from normalized center coords -> rect in normalized coordinates
                val left = cx - w / 2f
                val top = cy - h / 2f
                val right = cx + w / 2f
                val bottom = cy + h / 2f

                // Store as rect normalized [0..1] for now (we will scale to original bitmap below)
                val rect = RectF(left, top, right, bottom)
                detections.add(DetectionResult(labels.getOrElse(bestIdx) { "unknown" }, bestScore, rect, bestIdx))
            }

            if (detections.isEmpty()) {
                detectorListener.onEmptyDetect()
                return
            }

            // NMS per-class
            val kept = nonMaxSuppression(detections, IOU_THRESHOLD)

            // Scale boxes to original bitmap size
//            val scaleX = bitmap.width.toFloat() / inputWidth
//            val scaleY = bitmap.height.toFloat() / inputHeight
//
//            val finalBoxes = kept.map { d ->
//                val left = (d.boundingBox.left * inputWidth) * scaleX
//                val top = (d.boundingBox.top * inputHeight) * scaleY
//                val right = (d.boundingBox.right * inputWidth) * scaleX
//                val bottom = (d.boundingBox.bottom * inputHeight) * scaleY
//
//                BoundingBox(
//                    x1 = left.coerceIn(0f, bitmap.width.toFloat()),
//                    y1 = top.coerceIn(0f, bitmap.height.toFloat()),
//                    x2 = right.coerceIn(0f, bitmap.width.toFloat()),
//                    y2 = bottom.coerceIn(0f, bitmap.height.toFloat()),
//                    cx = ((left + right) / 2f).coerceIn(0f, bitmap.width.toFloat()),
//                    cy = ((top + bottom) / 2f).coerceIn(0f, bitmap.height.toFloat()),
//                    w = (right - left).coerceAtLeast(0f),
//                    h = (bottom - top).coerceAtLeast(0f),
//                    cnf = d.confidence,
//                    cls = d.classIndex,
//                    clsName = d.label
//                )
//            }

            val finalBoxes = kept.map { d ->
                // Pass normalized coordinates directly (relative to the input bitmap, 0..1)
                // The BoundingBox structure requires pixel coordinates, so we'll use 0-1
                // or very small numbers here, and scale in MainActivity.
                BoundingBox(
                    x1 = d.boundingBox.left, // 0 to 1
                    y1 = d.boundingBox.top,  // 0 to 1
                    x2 = d.boundingBox.right,
                    y2 = d.boundingBox.bottom,
                    cx = d.boundingBox.centerX(),
                    cy = d.boundingBox.centerY(),
                    w = d.boundingBox.width(),
                    h = d.boundingBox.height(),
                    cnf = d.confidence,
                    cls = d.classIndex,
                    clsName = d.label
                )
            }

            // CRITICAL DEBUG STEP: Log the first box's coordinates
            if (finalBoxes.isNotEmpty()) {
                val firstBox = finalBoxes.first()
                Log.d(TAG, "Detector Output - W: ${bitmap.width}, H: ${bitmap.height}")
                Log.d(TAG, "First Box Coords (x1, y1, x2, y2): ${firstBox.x1}, ${firstBox.y1}, ${firstBox.x2}, ${firstBox.y2}")
            }

            if (finalBoxes.isEmpty()) detectorListener.onEmptyDetect()
            else detectorListener.onDetect(finalBoxes, inferenceTime)
        } catch (e: Exception) {
            Log.e(TAG, "Error processing model output", e)
            detectorListener.onEmptyDetect()
        } finally {
            inputTensor.close()
            results.close()
        }
    }

    // Extracts output into Array<FloatArray> where each row is features (4 + numClasses)
    private fun extractOutput(outputRaw: Any?, numClasses: Int): Array<FloatArray> {
        val expectedFeatureCount = 4 + numClasses

        val output2D: Array<FloatArray> = when (outputRaw) {
            is Array<*> -> {
                val first = outputRaw[0]
                if (first is Array<*>) {
                    // usually Array<Array<FloatArray>>
                    @Suppress("UNCHECKED_CAST")
                    first as? Array<FloatArray> ?: emptyArray()
                } else if (first is FloatArray) {
                    // case: first is flattened FloatArray, reshape
                    val arr = first
                    if (arr.size % expectedFeatureCount == 0) {
                        Array(arr.size / expectedFeatureCount) { i ->
                            FloatArray(expectedFeatureCount) { j -> arr[i * expectedFeatureCount + j] }
                        }
                    } else {
                        Log.w(TAG, "Flattened first.size=${arr.size} not divisible by expectedFeatureCount=$expectedFeatureCount")
                        emptyArray()
                    }
                } else {
                    Log.w(TAG, "Unhandled structure in outputRaw[0]: ${first?.javaClass}")
                    emptyArray()
                }
            }
            is FloatArray -> {
                val arr = outputRaw
                if (arr.size % expectedFeatureCount == 0) {
                    Array(arr.size / expectedFeatureCount) { i ->
                        FloatArray(expectedFeatureCount) { j -> arr[i * expectedFeatureCount + j] }
                    }
                } else {
                    Log.w(TAG, "Flattened output size ${arr.size} not divisible by expectedFeatureCount=$expectedFeatureCount")
                    emptyArray()
                }
            }
            else -> {
                Log.w(TAG, "Unexpected outputRaw type: ${outputRaw?.javaClass}")
                emptyArray()
            }
        }

        if (output2D.isEmpty()) return output2D

        // If transposed: rows == expectedFeatureCount and cols > expectedFeatureCount => transpose to [N, features]
        val rows = output2D.size
        val cols = output2D[0].size
        if (rows == expectedFeatureCount && cols > expectedFeatureCount) {
            val n = cols
            val f = rows
            return Array(n) { i -> FloatArray(f) { j -> output2D[j][i] } }
        }

        return output2D
    }

    // Helper: ensure we always return normalized coords [0..1]
    private fun normalizeAndCreateBoxes(kept: List<DetectionResult>): List<BoundingBox> {
        if (kept.isEmpty()) return emptyList()

        // Detect if outputs are pixel coords (e.g., 0..640) by checking max coordinate
        var maxCoord = 0f
        for (d in kept) {
            maxCoord = maxOf(maxCoord, d.boundingBox.left, d.boundingBox.top, d.boundingBox.right, d.boundingBox.bottom)
        }
        val outputsArePixels = maxCoord > 1.01f
        if (outputsArePixels) {
            Log.d(TAG, "Detector returned pixel coords; converting to normalized 0..1.")
        } else {
            Log.d(TAG, "Detector returned normalized coords 0..1.")
        }

        val outList = mutableListOf<BoundingBox>()
        for (d in kept) {
            // If outputs were pixels, map them to px; if normalized, map to px relative to inputWidth/inputHeight
            val leftPx = if (outputsArePixels) d.boundingBox.left else d.boundingBox.left * inputWidth
            val topPx = if (outputsArePixels) d.boundingBox.top else d.boundingBox.top * inputHeight
            val rightPx = if (outputsArePixels) d.boundingBox.right else d.boundingBox.right * inputWidth
            val bottomPx = if (outputsArePixels) d.boundingBox.bottom else d.boundingBox.bottom * inputHeight

            // Normalize to 0..1 relative to model input
            val normLeft = (leftPx / inputWidth.toFloat()).coerceIn(0f, 1f)
            val normTop = (topPx / inputHeight.toFloat()).coerceIn(0f, 1f)
            val normRight = (rightPx / inputWidth.toFloat()).coerceIn(0f, 1f)
            val normBottom = (bottomPx / inputHeight.toFloat()).coerceIn(0f, 1f)

            outList.add(
                BoundingBox(
                    x1 = normLeft,
                    y1 = normTop,
                    x2 = normRight,
                    y2 = normBottom,
                    cx = ((normLeft + normRight) / 2f).coerceIn(0f, 1f),
                    cy = ((normTop + normBottom) / 2f).coerceIn(0f, 1f),
                    w = (normRight - normLeft).coerceAtLeast(0f),
                    h = (normBottom - normTop).coerceAtLeast(0f),
                    cnf = d.confidence,
                    cls = d.classIndex,
                    clsName = d.label
                )
            )
        }
        return outList
    }


    // Per-class NMS
    private fun nonMaxSuppression(detections: List<DetectionResult>, iouThresh: Float): MutableList<DetectionResult> {
        val byClass = detections.groupBy { it.label }
        val out = mutableListOf<DetectionResult>()
        for ((_, list) in byClass) {
            val sorted = list.sortedByDescending { it.confidence }.toMutableList()
            while (sorted.isNotEmpty()) {
                val pick = sorted.removeAt(0)
                out.add(pick)
                val iter = sorted.iterator()
                while (iter.hasNext()) {
                    val other = iter.next()
                    if (iou(pick.boundingBox, other.boundingBox) > iouThresh) iter.remove()
                }
            }
        }
        return out
    }

    private fun iou(a: RectF, b: RectF): Float {
        val l = max(a.left, b.left)
        val t = max(a.top, b.top)
        val r = min(a.right, b.right)
        val bo = min(a.bottom, b.bottom)
        val inter = max(0f, r - l) * max(0f, bo - t)
        val union = (a.width() * a.height()) + (b.width() * b.height()) - inter
        return if (union > 0f) inter / union else 0f
    }

    fun clear() {
        try {
            session?.close(); session = null
            env?.close(); env = null
        } catch (_: Exception) {}
    }

    interface DetectorListener {
        fun onEmptyDetect()
        fun onDetect(boundingBoxes: List<BoundingBox>, inferenceTime: Long)
    }

    data class DetectionResult(val label: String, val confidence: Float, val boundingBox: RectF, val classIndex: Int)

    companion object {
        private const val TAG = "Detector"
        private const val CONF_THRESHOLD = 0.25f // tune this: 0.25–0.5 recommended
        private const val IOU_THRESHOLD = 0.45f
    }
}
