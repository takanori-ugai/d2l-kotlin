import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import com.google.gson.JsonElement
import com.google.gson.JsonObject
import com.google.gson.JsonParser
import java.nio.file.Files
import java.nio.file.Path
import java.util.Locale
import java.util.Random
import kotlin.math.*

fun jsonLines(path: Path): List<JsonObject> = Files.newBufferedReader(path).useLines { lines ->
    lines.filter(String::isNotBlank).map { JsonParser.parseString(it).asJsonObject }.toList()
}

fun JsonObject.text(key: String): String? = get(key)?.takeIf { it.isJsonPrimitive }?.asString
fun JsonObject.number(key: String): Double? = text(key)?.toDoubleOrNull()?.takeIf(Double::isFinite)
fun JsonElement.records(): List<JsonObject> = when {
    isJsonArray && asJsonArray.all { it.isJsonObject } -> asJsonArray.map { it.asJsonObject }
    isJsonArray -> asJsonArray.flatMap { it.records() }
    isJsonObject -> asJsonObject.entrySet().flatMap { it.value.records() }
    else -> emptyList()
}

fun quantile(values: List<Double>, probability: Double): Double {
    require(values.isNotEmpty() && probability in 0.0..1.0)
    val sorted = values.sorted()
    val position = probability * sorted.lastIndex
    val low = position.toInt()
    return sorted[low] + (position - low) * (sorted[ceil(position).toInt()] - sorted[low])
}

fun bootstrapMeans(values: List<Double>, seed: Long = 0, samples: Int = 1000): List<Double> {
    require(values.isNotEmpty())
    val random = Random(seed)
    val means = List(samples) { values.indices.sumOf { values[random.nextInt(values.size)] } / values.size }
    return listOf(values.average(), quantile(means, 0.025), quantile(means, 0.975))
}

fun passAtK(draws: Int, correct: Int, k: Int): Double {
    require(correct in 0..draws && k in 1..draws)
    if (draws - correct < k) return 1.0
    return -expm1((0 until k).sumOf { ln1p(-correct.toDouble() / (draws - it)) })
}

fun finalNumber(reply: String): String? {
    val marked = reply.lineSequence().lastOrNull { it.trimStart().startsWith("####") }
    val body = (marked?.substringAfter("####") ?: reply).replace(",", "")
    val token = Regex("""[-+]?(?:\d+(?:\.\d+)?|\.\d+)""").findAll(body).lastOrNull()?.value ?: return null
    return token.toBigDecimalOrNull()?.stripTrailingZeros()?.toPlainString()
}

fun logSumExp(values: DoubleArray): Double {
    require(values.isNotEmpty())
    val peak = values.max()
    return if (peak == Double.NEGATIVE_INFINITY) peak else peak + ln(values.sumOf { exp(it - peak) })
}

fun continuationLogProb(logits: List<DoubleArray>, target: IntArray): Double {
    require(logits.size == target.size)
    return logits.indices.sumOf { i -> logits[i][target[i]] - logSumExp(logits[i]) }
}

fun bitsPerUtf8(nll: Double, text: String): Double {
    require(text.isNotEmpty())
    return nll / (ln(2.0) * text.toByteArray(Charsets.UTF_8).size)
}

fun cosine(left: FloatArray, right: FloatArray): Double {
    require(left.size == right.size)
    val norm = sqrt(left.sumOf { it.toDouble().pow(2) } * right.sumOf { it.toDouble().pow(2) })
    return if (norm == 0.0) 0.0 else left.indices.sumOf { left[it].toDouble() * right[it] } / norm
}

private val terms = Regex("""(?U)[\p{L}\p{N}]+""")
fun retrievalTerms(text: String): List<String> = terms.findAll(text.lowercase(Locale.ROOT)).map { it.value }.toList()

class LexicalIndex(val documents: List<String>, private val k1: Double = 1.2, private val b: Double = 0.75) {
    private val tokens = documents.map(::retrievalTerms)
    private val average = tokens.map { it.size }.average().coerceAtLeast(1.0)
    private val postings = hashMapOf<String, MutableList<kotlin.Pair<Int, Int>>>()
    init {
        require(documents.isNotEmpty() && k1 > 0 && b in 0.0..1.0)
        tokens.forEachIndexed { i, row ->
            row.groupingBy { it }.eachCount().forEach { (token, count) ->
                postings.getOrPut(token) { mutableListOf() }.add(i to count)
            }
        }
    }
    fun rank(query: String): List<Int> {
        val scores = DoubleArray(documents.size)
        for (word in retrievalTerms(query).distinct()) {
            val hits = postings[word] ?: continue
            val weight = ln1p((documents.size - hits.size + 0.5) / (hits.size + 0.5))
            for ((i, count) in hits) {
                val penalty = k1 * (1 - b + b * tokens[i].size / average)
                scores[i] += weight * count * (k1 + 1) / (count + penalty)
            }
        }
        return scores.indices.sortedByDescending { scores[it] }
    }
}

fun reciprocalFusion(ranks: List<List<Int>>, constant: Double = 60.0): List<Int> {
    val scores = linkedMapOf<Int, Double>()
    for (rank in ranks) rank.forEachIndexed { i, id -> scores.merge(id, 1 / (constant + i + 1), Double::plus) }
    return scores.keys.sortedByDescending(scores::getValue)
}

fun rankedMetrics(rank: List<Int>, gold: Set<Int>, k: Int): Triple<Double, Double, Double> {
    require(gold.isNotEmpty() && k > 0)
    val hits = rank.take(k).map { it in gold }
    val first = hits.indexOf(true)
    val ideal = (0 until min(k, gold.size)).sumOf { 1 / log2(it + 2.0) }
    return Triple(hits.count { it }.toDouble() / gold.size,
        if (first < 0) 0.0 else 1.0 / (first + 1),
        hits.indices.filter { hits[it] }.sumOf { 1 / log2(it + 2.0) } / ideal)
}

fun denseScores(manager: NDManager, queries: List<FloatArray>, documents: List<FloatArray>): List<FloatArray> =
    manager.newSubManager().use { scope ->
        val width = documents.first().size
        require((documents + queries).all { it.size == width })
        fun matrix(rows: List<FloatArray>): ai.djl.ndarray.NDArray {
            val flattened = FloatArray(rows.size * width) { rows[it / width][it % width] }
            val array = scope.create(flattened, Shape(rows.size.toLong(), width.toLong()))
            return array.div(array.square().sum(intArrayOf(1), true).maximum(1e-20).sqrt())
        }
        val values = matrix(queries).matMul(matrix(documents).transpose()).toFloatArray()
        List(queries.size) { i -> values.copyOfRange(i * documents.size, (i + 1) * documents.size) }
    }

fun hashVector(text: String, size: Int = 128): FloatArray {
    require(size > 0)
    val result = FloatArray(size)
    for (word in retrievalTerms(text)) {
        val hash = word.hashCode()
        result[Math.floorMod(hash, size)] += if (hash ushr 31 == 0) 1f else -1f
    }
    return result
}

fun byteChunks(text: String, words: Int, stride: Int): List<String> {
    require(stride in 1..words)
    val tokens = Regex("""\S+""").findAll(text).map { it.value }.toList()
    return (tokens.indices step stride).map { tokens.subList(it, min(it + words, tokens.size)).joinToString(" ") }
}

fun stableDigest(value: String): String = java.util.HexFormat.of().formatHex(
    java.security.MessageDigest.getInstance("SHA-256").digest(value.toByteArray(Charsets.UTF_8)))

fun zipText(path: Path, member: String): String = java.util.zip.ZipFile(path.toFile()).use { zip ->
    val entry = requireNotNull(zip.getEntry(member)) { "$member is missing from ${path.fileName}" }
    zip.getInputStream(entry).use { input ->
        val stream = if (member.endsWith(".gz")) java.util.zip.GZIPInputStream(input) else input
        stream.bufferedReader().use { it.readText() }
    }
}

fun archiveNames(path: Path): List<String> = java.util.zip.ZipFile(path.toFile()).use { zip ->
    zip.entries().asSequence().filterNot { it.isDirectory }.map { it.name }.toList()
}

fun parseJsonLines(text: String): List<JsonObject> = text.lineSequence().filter(String::isNotBlank)
    .map { JsonParser.parseString(it).asJsonObject }.toList()

fun numericSummary(records: List<JsonObject>, column: String): List<Double> {
    val values = records.mapNotNull { it.number(column) }
    return if (values.isEmpty()) emptyList() else listOf(values.min(), values.average(), values.max())
}

fun csvRecords(path: Path): List<Map<String, String>> = Files.newBufferedReader(path).use { input ->
    org.apache.commons.csv.CSVFormat.DEFAULT.builder().setHeader().setSkipHeaderRecord(true).build()
        .parse(input).use { csv -> csv.map { it.toMap() } }
}
