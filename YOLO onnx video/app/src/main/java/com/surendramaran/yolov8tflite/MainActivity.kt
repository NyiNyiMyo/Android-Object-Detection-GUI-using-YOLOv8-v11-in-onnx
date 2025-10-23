package com.surendramaran.yolov8tflite

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import android.util.Log
import android.view.View
import android.net.Uri
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.AspectRatio
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.surendramaran.yolov8tflite.Constants.LABELS_PATH
import com.surendramaran.yolov8tflite.Constants.MODEL_PATH
import com.surendramaran.yolov8tflite.databinding.ActivityMainBinding
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import androidx.camera.core.ImageProxy
import android.graphics.Canvas

class MainActivity : AppCompatActivity(), Detector.DetectorListener {
    private lateinit var binding: ActivityMainBinding
    private val isFrontCamera = false

    private var preview: Preview? = null
    private var imageAnalyzer: ImageAnalysis? = null
    private var camera: Camera? = null
    private var cameraProvider: ProcessCameraProvider? = null
    private lateinit var detector: Detector

    private var detectorRunning = false

    private lateinit var cameraExecutor: ExecutorService

    // add under other fields in MainActivity
    private var lastFrameWidth: Int = 0
    private var lastFrameHeight: Int = 0

    private var lastLetterboxOffsetX = 0f // offset in detector input
    private var lastLetterboxOffsetY = 0f
    private var lastLetterboxScale = 1f   // scale factor used in letterbox

    private var isVideoSource = false

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        isVideoSource = false
        cameraProviderFuture.addListener({
            cameraProvider  = cameraProviderFuture.get()
            bindCameraUseCases()
        }, ContextCompat.getMainExecutor(this))
    }

    private fun bindCameraUseCases() {
        val cameraProvider = cameraProvider ?: throw IllegalStateException("Camera initialization failed.")

        lastLetterboxScale = 1f
        lastLetterboxOffsetX = 0f
        lastLetterboxOffsetY = 0f

        val rotation = binding.viewFinder.display.rotation

        val cameraSelector = CameraSelector
            .Builder()
            .requireLensFacing(CameraSelector.LENS_FACING_BACK)
            .build()

        preview =  Preview.Builder()
            .setTargetAspectRatio(AspectRatio.RATIO_4_3)
            .setTargetRotation(rotation)
            .build()

        imageAnalyzer = ImageAnalysis.Builder()
            .setTargetAspectRatio(AspectRatio.RATIO_4_3)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setTargetRotation(binding.viewFinder.display.rotation)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .build()

        imageAnalyzer?.setAnalyzer(cameraExecutor) { imageProxy ->
            // capture rotation BEFORE closing imageProxy
            val rotationDegrees = imageProxy.imageInfo.rotationDegrees

            val bitmap = imageProxyToBitmap(imageProxy)
            // close imageProxy as soon as possible
            imageProxy.close()

            // rotate / flip as needed
            val matrix = Matrix().apply {
                postRotate(rotationDegrees.toFloat())
                if (isFrontCamera) {
                    postScale(-1f, 1f, bitmap.width.toFloat(), bitmap.height.toFloat())
                }
            }
            val rotatedBitmap = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)

            // store exact size that we pass to the detector (for correct scaling later)
            lastFrameWidth = rotatedBitmap.width
            lastFrameHeight = rotatedBitmap.height

            detector.detect(rotatedBitmap)
        }



        cameraProvider.unbindAll()

        try {
            camera = cameraProvider.bindToLifecycle(
                this,
                cameraSelector,
                preview,
                imageAnalyzer
            )

            preview?.setSurfaceProvider(binding.viewFinder.surfaceProvider)

            // ensure overlay matches preview view size once laid out
            binding.viewFinder.post {
                val w = binding.viewFinder.width.takeIf { it > 0 } ?: binding.overlay.width
                val h = binding.viewFinder.height.takeIf { it > 0 } ?: binding.overlay.height
                binding.overlay.layoutParams.width = w
                binding.overlay.layoutParams.height = h
                binding.overlay.requestLayout()
                binding.overlay.setOverlaySize(w, h)
            }

        } catch(exc: Exception) {
            Log.e(TAG, "Use case binding failed", exc)
        }
    }

    private fun allPermissionsGranted() = REQUIRED_PERMISSIONS.all {
        ContextCompat.checkSelfPermission(baseContext, it) == PackageManager.PERMISSION_GRANTED
    }
    private fun stopCamera() {
    try {
        cameraProvider?.unbindAll()
        Log.d(TAG, "Camera stopped successfully.")
    } catch (e: Exception) {
        Log.e(TAG, "Error stopping camera", e)
    }
}

    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()) {
        if (it[Manifest.permission.CAMERA] == true) { startCamera() }
    }

    private val pickVideoLauncher = registerForActivityResult(
    ActivityResultContracts.GetContent()
) { uri ->
    uri?.let {
        startVideoInference(uri)
        binding.btnStopVideo.visibility = View.VISIBLE
        binding.btnSelectVideo.visibility = View.GONE
    }
}


    private fun imageProxyToBitmap(imageProxy: ImageProxy): Bitmap {
        return if (imageProxy.format == android.graphics.ImageFormat.YUV_420_888) {
            val yBuffer = imageProxy.planes[0].buffer
            val uBuffer = imageProxy.planes[1].buffer
            val vBuffer = imageProxy.planes[2].buffer

            val ySize = yBuffer.remaining()
            val uSize = uBuffer.remaining()
            val vSize = vBuffer.remaining()

            val nv21 = ByteArray(ySize + uSize + vSize)
            yBuffer.get(nv21, 0, ySize)
            vBuffer.get(nv21, ySize, vSize)
            uBuffer.get(nv21, ySize + vSize, uSize)

            val yuvImage = android.graphics.YuvImage(
                nv21,
                android.graphics.ImageFormat.NV21,
                imageProxy.width,
                imageProxy.height,
                null
            )

            val out = java.io.ByteArrayOutputStream()
            yuvImage.compressToJpeg(android.graphics.Rect(0, 0, imageProxy.width, imageProxy.height), 100, out)
            val imageBytes = out.toByteArray()
            android.graphics.BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)
        } else {
            // RGBA_8888 or other formats — just copy the buffer
            val bitmap = Bitmap.createBitmap(imageProxy.width, imageProxy.height, Bitmap.Config.ARGB_8888)
            imageProxy.planes[0].buffer.rewind()
            bitmap.copyPixelsFromBuffer(imageProxy.planes[0].buffer)
            bitmap
        }
    }


    private var videoDecoderExecutor: ExecutorService? = null
    private var stopVideoFlag = false

    private fun startVideoInference(videoUri: Uri) {
        binding.viewFinder.visibility = View.GONE
        binding.videoPreview.visibility = View.VISIBLE
        binding.videoPreview.setImageBitmap(null)
        stopVideoFlag = false
        isVideoSource = true

        binding.videoPreview.post {
            val overlayWidth = binding.videoPreview.width.takeIf { it > 0 } ?: 1
            val overlayHeight = binding.videoPreview.height.takeIf { it > 0 } ?: 1

            // ✅ Ensure overlay knows video preview dimensions
            binding.overlay.setOverlaySize(overlayWidth, overlayHeight)
            binding.overlay.clear()

            videoDecoderExecutor = Executors.newSingleThreadExecutor()
            videoDecoderExecutor?.execute {
                decodeVideoFramesFast(videoUri)
            }
        }
    }

    private fun decodeVideoFramesFast(videoUri: Uri, frameSkip: Int = 1) {
        val retriever = android.media.MediaMetadataRetriever()
        try {
            retriever.setDataSource(this, videoUri)
            val durationMs = retriever.extractMetadata(android.media.MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLong() ?: 0L

            var timeUs = 0L
            val frameIntervalUs = 33_000L
            var frameCount = 0

            while (timeUs < durationMs * 1000 && !stopVideoFlag) {
                if (frameSkip > 0 && frameCount % (frameSkip + 1) != 0) {
                    timeUs += frameIntervalUs
                    frameCount++
                    continue
                }

                val frameBitmap = retriever.getFrameAtTime(timeUs, android.media.MediaMetadataRetriever.OPTION_CLOSEST)
                frameBitmap?.let { bitmap ->

                    // Keep original size for overlay mapping
                    lastFrameWidth = bitmap.width
                    lastFrameHeight = bitmap.height

                    // Letterbox to detector input size
                    val inputSize = 640
                    val scale = minOf(inputSize.toFloat() / bitmap.width, inputSize.toFloat() / bitmap.height)
                    val dx = (inputSize - bitmap.width * scale) / 2f
                    val dy = (inputSize - bitmap.height * scale) / 2f

                    lastLetterboxScale = scale // Scale factor from original to 640x640 letterbox
                    lastLetterboxOffsetX = dx   // Padding in 640x640 space
                    lastLetterboxOffsetY = dy

                    val preprocessed = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
                    val canvas = Canvas(preprocessed)
                    val matrix = Matrix().apply {
                        postScale(scale, scale)
                        postTranslate(dx, dy)
                    }
                    canvas.drawBitmap(bitmap, matrix, null)

                    detector.detect(preprocessed)

                    runOnUiThread {
                        binding.videoPreview.setImageBitmap(bitmap)
                        //binding.overlay.setOverlaySize(binding.videoPreview.width, binding.videoPreview.height)
                    }
                }

                timeUs += frameIntervalUs
                frameCount++
            }

        } catch (e: Exception) {
            Log.e(TAG, "Video inference error", e)
        } finally {
            retriever.release()
        }
    }


    override fun onDestroy() {
        super.onDestroy()
        detector.clear()
        cameraExecutor.shutdown()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    binding = ActivityMainBinding.inflate(layoutInflater)
    setContentView(binding.root)

    detector = Detector(baseContext, MODEL_PATH, LABELS_PATH, this)
    detector.setup()

    cameraExecutor = Executors.newSingleThreadExecutor()

    // Request permissions first
    if (!allPermissionsGranted()) {
        ActivityCompat.requestPermissions(this, REQUIRED_PERMISSIONS, REQUEST_CODE_PERMISSIONS)
    }

    // Start camera only when button clicked

    binding.btnStart.setOnClickListener {
    if (allPermissionsGranted()) {
        detectorRunning = true
        startCamera()
        binding.btnStart.visibility = View.GONE
        binding.btnStop.visibility = View.VISIBLE
    } else {
        ActivityCompat.requestPermissions(this, REQUIRED_PERMISSIONS, REQUEST_CODE_PERMISSIONS)
    }
}

    binding.btnSelectVideo.setOnClickListener {
    pickVideoLauncher.launch("video/*")
        detectorRunning = true
    binding.startSelectContainer.visibility = View.GONE
    binding.btnStopVideo.visibility = View.VISIBLE
}

binding.btnStop.setOnClickListener {
    detectorRunning = false
    stopCamera()

    // Clear overlay completely
    binding.overlay.apply {
        clear()
        setResults(emptyList())
        invalidate()
    }

    // Reset buttons
    binding.btnStart.visibility = View.VISIBLE
    binding.btnStop.visibility = View.GONE
}

binding.btnStopVideo.setOnClickListener {
    detectorRunning = false
    stopVideoFlag = true
    videoDecoderExecutor?.shutdownNow()
    videoDecoderExecutor = null

    // Hide video, show camera
    binding.videoPreview.visibility = View.GONE
    binding.viewFinder.visibility = View.VISIBLE

        // Clear last frame and bounding boxes
    binding.videoPreview.setImageBitmap(null)
    binding.overlay.apply {
        clear()           // clear any stored results
        setResults(emptyList())  // ensure no boxes remain
        invalidate()      // redraw
    }
    binding.overlay.clear()
    binding.overlay.setOverlaySize(0, 0)
    // Reset buttons
    binding.btnSelectVideo.visibility = View.VISIBLE
    binding.btnStopVideo.visibility = View.GONE
    binding.startSelectContainer.visibility = View.VISIBLE
}


}

    companion object {
        private const val TAG = "Camera"
        private const val REQUEST_CODE_PERMISSIONS = 10
        private val REQUIRED_PERMISSIONS = mutableListOf (
            Manifest.permission.CAMERA
        ).toTypedArray()
    }

    override fun onEmptyDetect() {
        binding.overlay.invalidate()
    }
    //Log.d(TAG, "Overlay size - W: ${overlayW}, H: ${overlayH}")

    //Log.d(TAG, "videopreview size - W: ${binding.videoPreview.width.toFloat()}, H: ${binding.videoPreview.height.toFloat()}")
    //Log.d(TAG, "lastframe size - W: ${lastFrameWidth.toFloat()}, H: ${lastFrameHeight.toFloat()}")

    //Log.d(TAG, "ori box - x1: ${box.x1}, y1: ${box.y1}, x2: ${box.x2}, y2: ${box.y2}")
    //Log.d(TAG, "orig box - x1: ${origX1}, y1: ${origY1}, x2: ${origX2}, y2: ${origY2}")


    override fun onDetect(boundingBoxes: List<BoundingBox>, inferenceTime: Long) {
        if (!detectorRunning) return

        if (isVideoSource) {
            // Video mode: compute actual displayed video size inside videoPreview
            val frameAspect = lastFrameWidth.toFloat() / lastFrameHeight
            val previewWidth = binding.videoPreview.width.toFloat()
            val previewHeight = binding.videoPreview.height.toFloat()
            val previewAspect = previewWidth / previewHeight

            val displayedWidth: Float
            val displayedHeight: Float
            val offsetX: Float
            val offsetY: Float

            if (frameAspect > previewAspect) {
                // Video is wider than preview → width fills, height letterboxed (top/bottom)
                displayedWidth = previewWidth
                displayedHeight = previewWidth / frameAspect
                offsetX = 0f
                offsetY = (previewHeight - displayedHeight) / 2f
            } else {
                // Video is taller than preview → height fills, width letterboxed (left/right)
                displayedHeight = previewHeight
                displayedWidth = previewHeight * frameAspect
                offsetY = 0f
                offsetX = (previewWidth - displayedWidth) / 2f
            }

            // Map detector 640x640 -> original frame -> displayed video
            val scaledBoxes = boundingBoxes.map { box ->
                val boxX1 = (box.x1 - lastLetterboxOffsetX) / lastLetterboxScale
                val boxY1 = (box.y1 - lastLetterboxOffsetY) / lastLetterboxScale
                val boxX2 = (box.x2 - lastLetterboxOffsetX) / lastLetterboxScale
                val boxY2 = (box.y2 - lastLetterboxOffsetY) / lastLetterboxScale

                Log.d(TAG, "ori box - x1: ${box.x1}, y1: ${box.y1}, x2: ${box.x2}, y2: ${box.y2}")
                Log.d(TAG, "scaled box - x1: ${boxX1}, y1: ${boxY1}, x2: ${boxX2}, y2: ${boxY2}")
                Log.d(TAG, "final boxes - x1: ${boxX1 * (displayedWidth / lastFrameWidth) + offsetX}, y1: ${boxY1 * (displayedHeight / lastFrameHeight) + offsetY}, x2: ${boxX2 * (displayedWidth / lastFrameWidth) + offsetX}, y2: ${boxY2 * (displayedHeight / lastFrameHeight) + offsetY}")
Log.d(TAG, "lastLetterboxOffsetX: $lastLetterboxOffsetX, lastLetterboxOffsetY: $lastLetterboxOffsetY, lastLetterboxScale: $lastLetterboxScale")

                BoundingBox(
                    x1 = boxX1 / lastFrameWidth * displayedWidth + offsetX,
                    y1 = boxY1 / lastFrameHeight * displayedHeight + offsetY,
                    x2 = boxX2 / lastFrameWidth * displayedWidth + offsetX,
                    y2 = boxY2 / lastFrameHeight * displayedHeight + offsetY,
                    w = (boxX2 - boxX1) / lastFrameWidth * displayedWidth,
                    h = (boxY2 - boxY1) / lastFrameHeight * displayedHeight,
                    cx = ((boxX1 + boxX2) / 2f) / lastFrameWidth * displayedWidth + offsetX,
                    cy = ((boxY1 + boxY2) / 2f) / lastFrameHeight * displayedHeight + offsetY,
                    cnf = box.cnf,
                    cls = box.cls,
                    clsName = box.clsName
                )
            }

            runOnUiThread {
                binding.overlay.setOverlaySize(binding.videoPreview.width, binding.videoPreview.height)
                binding.overlay.setResults(scaledBoxes)
            }

        } else {
            // CameraX mode: normalized 0-1 -> overlay size
            val overlayW = binding.overlay.width.takeIf { it > 0 } ?: 1
            val overlayH = binding.overlay.height.takeIf { it > 0 } ?: 1

            val scaledBoxes = boundingBoxes.map { box ->
                BoundingBox(
                    x1 = (box.x1 * overlayW).coerceIn(0f, overlayW.toFloat()),
                    y1 = (box.y1 * overlayH).coerceIn(0f, overlayH.toFloat()),
                    x2 = (box.x2 * overlayW).coerceIn(0f, overlayW.toFloat()),
                    y2 = (box.y2 * overlayH).coerceIn(0f, overlayH.toFloat()),
                    w = (box.x2 - box.x1) * overlayW,
                    h = (box.y2 - box.y1) * overlayH,
                    cx = ((box.x1 + box.x2)/2f * overlayW).coerceIn(0f, overlayW.toFloat()),
                    cy = ((box.y1 + box.y2)/2f * overlayH).coerceIn(0f, overlayH.toFloat()),
                    cnf = box.cnf,
                    cls = box.cls,
                    clsName = box.clsName
                )
            }

            runOnUiThread {
                binding.overlay.setOverlaySize(overlayW, overlayH)
                binding.overlay.setResults(scaledBoxes)
            }
        }

        Log.d(TAG, "onDetect: inferenceTime=${inferenceTime}ms, boxes=${boundingBoxes.size}")
    }


}
