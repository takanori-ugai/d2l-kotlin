import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import java.nio.file.Path
import java.util.Random
import java.util.zip.CRC32
import org.apache.hadoop.conf.Configuration
import org.apache.parquet.example.data.Group
import org.apache.parquet.hadoop.ParquetReader
import org.apache.parquet.hadoop.example.GroupReadSupport
import kotlin.math.*

fun <T> qualityParquet(path: Path, read: (Group) -> T): List<T> =
    ParquetReader.builder<Group>(GroupReadSupport(), org.apache.hadoop.fs.Path(path.toUri()))
        .withConf(Configuration()).build().use { reader ->
        buildList {
            while (true) add(read(reader.read() ?: break))
        }
    }

data class EducationLabel(
    val row: Long, val split: String, val text: String, val llama: Int, val qwen: Int,
    val expected: Double, val mass: Double, val justified: Int?
)

fun educationLabels(path: Path) = qualityParquet(path) { row ->
    val probabilities = row.getGroup("qwen_probs", 0)
    val mass = (0 until probabilities.getFieldRepetitionCount(0)).sumOf {
        probabilities.getGroup(0, it).getDouble(0, 0)
    }
    val justification = if (row.getFieldRepetitionCount("qwen_just_score") == 0) null
        else row.getLong("qwen_just_score", 0).toInt()
    EducationLabel(row.getLong("row", 0), row.getString("split", 0), row.getString("text", 0),
        row.getLong("llama_score", 0).toInt(), row.getLong("qwen_score", 0).toInt(),
        row.getDouble("qwen_expected", 0), mass, justification)
}

fun qualitySigmoid(x: Double) = 1 / (1 + exp(-x))
fun qualityPercentile(sorted: List<Double>, p: Double): Double {
    val index = p * sorted.lastIndex
    val low = index.toInt()
    return sorted[low] + (index - low) * (sorted[ceil(index).toInt()] - sorted[low])
}

fun qualityKappa(a: List<Int>, b: List<Int>, quadratic: Boolean = false): Double {
    require(a.size == b.size && a.isNotEmpty())
    val rows = a.groupingBy { it }.eachCount()
    val cols = b.groupingBy { it }.eachCount()
    fun distance(x: Int, y: Int) = if (quadratic) (x - y).toDouble().pow(2) else if (x == y) 0.0 else 1.0
    val actual = a.indices.sumOf { distance(a[it], b[it]) } / a.size
    val expected = rows.entries.sumOf { (x, n) -> cols.entries.sumOf { (y, m) ->
        distance(x, y) * n * m / (a.size.toDouble() * a.size)
    } }
    return 1 - actual / expected
}

fun averageRanks(values: List<Double>): DoubleArray {
    val order = values.indices.sortedBy { values[it] }
    val result = DoubleArray(values.size)
    var first = 0
    while (first < order.size) {
        var last = first + 1
        while (last < order.size && values[order[first]] == values[order[last]]) last++
        for (i in first until last) result[order[i]] = (first + last + 1) / 2.0
        first = last
    }
    return result
}

fun qualitySpearman(a: List<Double>, b: List<Double>): Double {
    val x = averageRanks(a)
    val y = averageRanks(b)
    val center = (x.size + 1) / 2.0
    return x.indices.sumOf { (x[it] - center) * (y[it] - center) } /
        sqrt(x.sumOf { (it - center).pow(2) } * y.sumOf { (it - center).pow(2) })
}

data class QualityMetrics(val precision: Double, val recall: Double, val f1: Double, val kept: Int)
fun qualityMetrics(truth: List<Boolean>, scores: List<Double>, cutoff: Double): QualityMetrics {
    val hits = truth.indices.count { truth[it] && scores[it] >= cutoff }
    val positives = truth.count { it }
    val kept = scores.count { it >= cutoff }
    return QualityMetrics(hits.toDouble() / max(1, kept), hits.toDouble() / max(1, positives),
        2.0 * hits / max(1, positives + kept), kept)
}
fun qualityThreshold(truth: List<Boolean>, scores: List<Double>): Double {
    val sorted = scores.sorted()
    return (0 until 400).map { qualityPercentile(sorted, 0.01 + 0.985 * it / 399) }
        .maxBy { qualityMetrics(truth, scores, it).f1 }
}
fun qualityAuc(truth: List<Boolean>, scores: List<Double>): Double {
    val ranks = averageRanks(scores)
    val n = truth.count { it }.toDouble()
    return (truth.indices.filter { truth[it] }.sumOf { ranks[it] } - n * (n + 1) / 2) / (n * (truth.size - n))
}

data class EducationHead(val weights: FloatArray, val bias: Float, val logistic: Boolean, val loss: Double) {
    fun predict(manager: NDManager, values: FloatArray): List<Double> = manager.newSubManager().use { scope ->
        val width = weights.size.toLong()
        val x = scope.create(values, Shape(values.size / width, width))
        val w = scope.create(weights, Shape(width, 1))
        x.matMul(w).add(bias).toFloatArray().map { if (logistic) qualitySigmoid(it.toDouble()) else it.toDouble() }
    }
}

fun fitEducationHead(
    manager: NDManager, values: FloatArray, labels: List<Double>, logistic: Boolean, epochs: Int
): EducationHead = manager.newSubManager().use { scope ->
    val width = values.size / labels.size
    val x = scope.create(values, Shape(labels.size.toLong(), width.toLong()))
    val transposed = x.transpose()
    val w = FloatArray(width + 1)
    val prior = labels.average().coerceIn(1e-6, 1 - 1e-6)
    w[width] = (if (logistic) ln(prior / (1 - prior)) else labels.average()).toFloat()
    val m = DoubleArray(w.size)
    val v = DoubleArray(w.size)
    var loss = 0.0
    for (epoch in 1..epochs) scope.newSubManager().use { step ->
        val weight = step.create(w.copyOf(width), Shape(width.toLong(), 1))
        val predictions = x.matMul(weight).also { it.attach(step) }.toFloatArray()
        var totalLoss = 0.0
        val residual = FloatArray(labels.size) { i ->
            val score = predictions[i].toDouble() + w[width]
            val difference = score - labels[i]
            if (logistic) {
                totalLoss += max(0.0, score) - score * labels[i] + ln1p(exp(-abs(score)))
                ((qualitySigmoid(score) - labels[i]) / labels.size).toFloat()
            } else {
                totalLoss += difference * difference
                (2 * difference / labels.size).toFloat()
            }
        }
        loss = totalLoss / labels.size
        val grad = transposed.matMul(step.create(residual, Shape(labels.size.toLong(), 1)))
            .also { it.attach(step) }.toFloatArray().copyOf(width + 1)
        grad[width] = residual.sum()
        for (i in w.indices) {
            val g = grad[i].toDouble()
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            w[i] -= (0.01 * (m[i] / (1 - 0.9.pow(epoch))) / (sqrt(v[i] / (1 - 0.999.pow(epoch))) + 1e-8)).toFloat()
        }
    }
    check(loss.isFinite())
    EducationHead(w.copyOf(width), w[width], logistic, loss)
}

class HashedEducationBag(private val buckets: Int = 1 shl 20, private val width: Int = 64) {
    private val seed = Random(0)
    private val embeddings = FloatArray(buckets * width) { (2 * seed.nextFloat() - 1) / width }
    private val head = FloatArray(width)
    private var bias = 0.0

    private fun features(text: String): IntArray {
        val words = text.lowercase().trim().split(Regex("""(?U)\s+""")).filter(String::isNotEmpty)
        val crc = CRC32()
        fun hash(value: String): Int {
            crc.reset()
            crc.update(value.toByteArray(Charsets.UTF_8))
            return (crc.value % buckets).toInt() * width
        }
        return IntArray(max(0, 2 * words.size - 1)) {
            if (it < words.size) hash(words[it]) else {
                val i = it - words.size
                hash(words[i] + " " + words[i + 1])
            }
        }
    }

    private fun mean(ids: IntArray): FloatArray {
        val result = FloatArray(width)
        for (id in ids) for (j in result.indices) result[j] += embeddings[id + j]
        if (ids.isNotEmpty()) for (j in result.indices) result[j] /= ids.size.toFloat()
        return result
    }

    private fun predict(mean: FloatArray) = qualitySigmoid(bias + head.indices.sumOf { (head[it] * mean[it]).toDouble() })
    fun score(text: String) = predict(mean(features(text)))

    fun fit(texts: List<String>, labels: List<Boolean>, epochs: Int) {
        val ids = texts.map(::features)
        val batches = (ids.size + 31) / 32
        var step = 0
        repeat(epochs) {
            for (batch in ids.indices.shuffled(seed).chunked(32)) {
                val rate = 0.5 * (1 - step++.toDouble() / (batches * epochs))
                val gradient = FloatArray(width)
                var db = 0.0
                val errors = batch.map { i ->
                    val mean = mean(ids[i])
                    val error = predict(mean) - if (labels[i]) 1 else 0
                    db += error
                    for (j in gradient.indices) gradient[j] += (error * mean[j]).toFloat()
                    error
                }
                for ((position, i) in batch.withIndex()) if (ids[i].isNotEmpty()) {
                    val scale = (rate * errors[position] / ids[i].size).toFloat()
                    for (id in ids[i]) for (j in head.indices) embeddings[id + j] -= scale * head[j]
                }
                for (j in head.indices) head[j] -= (rate * gradient[j]).toFloat()
                bias -= rate * db
            }
        }
    }
}
