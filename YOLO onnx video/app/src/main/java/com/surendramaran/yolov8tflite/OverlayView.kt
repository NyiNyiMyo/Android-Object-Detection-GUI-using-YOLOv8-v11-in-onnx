package com.surendramaran.yolov8tflite

import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.View
import androidx.core.content.ContextCompat
import android.util.Log

class OverlayView(context: Context?, attrs: AttributeSet?) : View(context, attrs) {

    private var results: MutableList<BoundingBox> = mutableListOf()

    private val boxPaint = Paint()
    private val textBackgroundPaint = Paint()
    private val textPaint = Paint()
    private val bounds = Rect()

    private var overlayWidth = 0
    private var overlayHeight = 0

    init {
        initPaints()
    }

    private fun initPaints() {
        textBackgroundPaint.color = Color.BLACK
        textBackgroundPaint.style = Paint.Style.FILL
        textBackgroundPaint.textSize = 25f

        textPaint.color = Color.WHITE
        textPaint.style = Paint.Style.FILL
        textPaint.textSize = 25f

        boxPaint.color = ContextCompat.getColor(context!!, R.color.bounding_box_color)
        boxPaint.strokeWidth = 6f
        boxPaint.style = Paint.Style.STROKE
        boxPaint.isAntiAlias = true
    }

    fun clear() {
        results.clear()
        invalidate()
    }

    fun setOverlaySize(width: Int, height: Int) {
        overlayWidth = width
        overlayHeight = height
    }

    fun setResults(boundingBoxes: List<BoundingBox>) {
        results.clear()
        results.addAll(boundingBoxes)
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (results.isEmpty()) return

        val scaleX = width.toFloat() / (overlayWidth.takeIf { it > 0 } ?: width)
        val scaleY = height.toFloat() / (overlayHeight.takeIf { it > 0 } ?: height)

        Log.d("1", "Overlay size - W: ${overlayWidth}, H: ${overlayHeight}")

        Log.d("2", "videopreview size - W: ${width.toFloat()}, H: ${height.toFloat()}")
        Log.d("3", "scaleX: ${scaleX}, scaleY: ${scaleY}")

        results.forEach { box ->
            // ✅ Use pixel coordinates directly, scale only if overlay and source differ
            val left = box.x1 * scaleX
            val top = box.y1 * scaleY
            val right = box.x2 * scaleX
            val bottom = box.y2 * scaleY
            Log.d("OverlayView", "Drawing bounding box: $left, $top, $right, $bottom")
            // Draw bounding box
            canvas.drawRect(left, top, right, bottom, boxPaint)

            // Draw label background
            val drawableText = "${box.clsName} %.2f".format(box.cnf)
            textBackgroundPaint.getTextBounds(drawableText, 0, drawableText.length, bounds)
            val textWidth = bounds.width().toFloat()
            val textHeight = bounds.height().toFloat()

            canvas.drawRect(
                left,
                top - textHeight - BOUNDING_RECT_TEXT_PADDING,
                left + textWidth + BOUNDING_RECT_TEXT_PADDING,
                top,
                textBackgroundPaint
            )

            // Draw label text
            canvas.drawText(drawableText, left + 4, top - 4, textPaint)
        }
    }

    companion object {
        private const val BOUNDING_RECT_TEXT_PADDING = 8f
    }
}
