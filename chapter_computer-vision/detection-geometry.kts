data class DetectionBox(val xmin: Float, val ymin: Float, val xmax: Float, val ymax: Float) {
    val width: Float get() = xmax - xmin
    val height: Float get() = ymax - ymin
    val area: Float get() = width.coerceAtLeast(0f) * height.coerceAtLeast(0f)

    fun iou(other: DetectionBox): Float {
        val intersection = intersect(other).area
        val union = area + other.area - intersection
        return if (union > 0f) intersection / union else 0f
    }

    fun intersect(other: DetectionBox) = DetectionBox(
        maxOf(xmin, other.xmin), maxOf(ymin, other.ymin), minOf(xmax, other.xmax), minOf(ymax, other.ymax)
    )

    fun relativeTo(window: DetectionBox): DetectionBox? {
        val visible = intersect(window)
        if (visible.area == 0f) return null
        return DetectionBox(
            (visible.xmin - window.xmin) / window.width, (visible.ymin - window.ymin) / window.height,
            (visible.xmax - window.xmin) / window.width, (visible.ymax - window.ymin) / window.height
        )
    }
}

data class BoxTarget(val label: Int, val box: DetectionBox)
data class EncodedAnchor(val label: Int, val offsets: FloatArray, val mask: FloatArray)

/** Assign threshold matches, then give every target its best remaining anchor. */
fun assignAnchors(anchors: kotlin.collections.List<DetectionBox>, boxes: kotlin.collections.List<DetectionBox>, threshold: Float = 0.5f): IntArray {
    require(anchors.size >= boxes.size && threshold in 0f..1f)
    val assignment = IntArray(anchors.size) { -1 }
    if (boxes.isEmpty()) return assignment

    val overlap = Array(anchors.size) { anchor -> FloatArray(boxes.size) { box -> anchors[anchor].iou(boxes[box]) } }
    for (anchor in anchors.indices) {
        val match = boxes.indices.maxByOrNull { overlap[anchor][it] }!!
        if (overlap[anchor][match] >= threshold) assignment[anchor] = match
    }

    val available = BooleanArray(anchors.size) { true }
    val pending = BooleanArray(boxes.size) { true }
    repeat(boxes.size) {
        var bestOverlap = -1f
        var bestAnchor = -1
        var bestTarget = -1
        for (anchor in anchors.indices) if (available[anchor]) {
            for (box in boxes.indices) if (pending[box] && overlap[anchor][box] > bestOverlap) {
                bestOverlap = overlap[anchor][box]
                bestAnchor = anchor
                bestTarget = box
            }
        }
        assignment[bestAnchor] = bestTarget
        available[bestAnchor] = false
        pending[bestTarget] = false
    }
    return assignment
}

fun encodeAnchor(anchor: DetectionBox, target: BoxTarget?): EncodedAnchor {
    if (target == null) return EncodedAnchor(0, FloatArray(4), FloatArray(4))
    val box = target.box
    require(anchor.width > 0 && anchor.height > 0 && box.width > 0 && box.height > 0)
    val centerDifferenceX = (box.xmin + box.xmax - anchor.xmin - anchor.xmax) / 2
    val centerDifferenceY = (box.ymin + box.ymax - anchor.ymin - anchor.ymax) / 2
    return EncodedAnchor(
        target.label + 1,
        floatArrayOf(
            10 * centerDifferenceX / anchor.width,
            10 * centerDifferenceY / anchor.height,
            5 * kotlin.math.ln(box.width / anchor.width),
            5 * kotlin.math.ln(box.height / anchor.height)
        ),
        FloatArray(4) { 1f }
    )
}

fun decodeAnchor(anchor: DetectionBox, offsets: FloatArray): DetectionBox {
    require(offsets.size == 4)
    val centerX = (anchor.xmin + anchor.xmax) / 2 + offsets[0] * anchor.width / 10
    val centerY = (anchor.ymin + anchor.ymax) / 2 + offsets[1] * anchor.height / 10
    val halfWidth = anchor.width * kotlin.math.exp(offsets[2] / 5) / 2
    val halfHeight = anchor.height * kotlin.math.exp(offsets[3] / 5) / 2
    return DetectionBox(centerX - halfWidth, centerY - halfHeight, centerX + halfWidth, centerY + halfHeight)
}

fun suppressOverlap(boxes: kotlin.collections.List<DetectionBox>, scores: kotlin.collections.List<Float>, threshold: Float): kotlin.collections.List<Int> {
    require(boxes.size == scores.size && threshold in 0f..1f)
    val kept = mutableListOf<Int>()
    for (index in scores.indices.sortedByDescending { scores[it] }) {
        if (kept.none { boxes[index].iou(boxes[it]) > threshold }) kept.add(index)
    }
    return kept
}
