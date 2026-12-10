import com.google.gson.JsonObject
import com.google.gson.JsonParser
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.nio.file.Path
import java.security.MessageDigest
import java.util.HexFormat
import java.util.Random
import org.apache.commons.compress.archivers.tar.TarArchiveInputStream
import kotlin.math.*

data class SyntheticCorpus(val metadata: JsonObject, val rows: List<JsonObject>, val pools: Map<String, TokenPool>)

fun readSyntheticCorpus(archive: Path, published: JsonObject): SyntheticCorpus {
    val binaries = linkedMapOf<String, ByteArray>()
    var metadata: JsonObject? = null
    var rows = emptyList<JsonObject>()
    TarArchiveInputStream(Files.newInputStream(archive).buffered()).use { tar ->
        while (true) {
            val entry = tar.nextEntry ?: break
            if (!entry.isFile) continue
            when {
                entry.name == "meta.json" -> metadata = JsonParser.parseString(tar.readAllBytes().decodeToString()).asJsonObject
                entry.name == "rephrase.jsonl" -> rows = tar.readAllBytes().decodeToString().lineSequence()
                    .filter(String::isNotBlank).map { JsonParser.parseString(it).asJsonObject }.toList()
                entry.name in published.keySet() -> {
                    check(entry.size in 2..16_000_000L)
                    check(binaries.put(entry.name, tar.readAllBytes()) == null)
                }
            }
        }
    }
    val meta = requireNotNull(metadata)
    check(rows.isNotEmpty() && published.keySet() == binaries.keys && meta.keySet() == binaries.keys)
    val pools = binaries.mapValues { (name, bytes) ->
        val details = meta.getAsJsonObject(name)
        val digest = HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes))
        check(digest == details["sha256"].asString && digest == published[name].asString)
        check(bytes.size.toLong() == 2 * details["n_tokens"].asLong)
        val tokens = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        TokenPool(name, tokens, details)
    }
    return SyntheticCorpus(meta, rows, pools)
}

private val digitStrings = Regex("""(?U)\d+(?:[.,]\d+)*""")

data class RewriteMetrics(val copyRate: Double, val numericFidelity: Double, val lengthRatio: Double)

fun rewriteMetrics(source: String, rewrite: String): RewriteMetrics {
    val left = source.codePoints().toArray()
    val right = rewrite.codePoints().toArray()
    fun grams(points: IntArray) = (0..points.size - 5).mapTo(hashSetOf()) { String(points, it, 5) }
    val a = grams(left)
    val b = grams(right)
    val shared = a.count { it in b }
    val union = a.size + b.size - shared
    val numbers = digitStrings.findAll(source).map { it.value }.toSet()
    val rewrittenNumbers = digitStrings.findAll(rewrite).map { it.value }.toSet()
    return RewriteMetrics(
        if (union > 0) shared.toDouble() / union else if (source == rewrite) 1.0 else 0.0,
        if (numbers.isNotEmpty()) numbers.count { it in rewrittenNumbers }.toDouble() / numbers.size else 1.0,
        right.size.toDouble() / max(1, left.size)
    )
}

fun chunkTokens(ids: IntArray, pieces: (Int) -> String, limit: Int): List<IntArray> {
    require(limit > 0)
    val result = mutableListOf<IntArray>()
    var sentenceStart = 0
    var chunkStart = 0
    val closing = setOf('"', '\'', ')', ']', '”', '’', '»')
    for (i in ids.indices) {
        val piece = pieces(ids[i])
        val next = if (i == ids.lastIndex) " " else pieces(ids[i + 1])
        val trailing = piece.trimEnd().trimEnd { it in closing }.lastOrNull()
        val sentenceEnd = i == ids.lastIndex || '\n' in piece ||
            (trailing in setOf('.', '?', '!') && (piece.lastOrNull()?.isWhitespace() == true ||
                next.firstOrNull()?.isWhitespace() == true))
        if (!sentenceEnd) continue
        val end = i + 1
        if (end - chunkStart > limit && sentenceStart > chunkStart) {
            result.add(ids.copyOfRange(chunkStart, sentenceStart))
            chunkStart = sentenceStart
        }
        while (end - chunkStart > limit) {
            result.add(ids.copyOfRange(chunkStart, chunkStart + limit))
            chunkStart += limit
        }
        sentenceStart = end
    }
    if (chunkStart < ids.size) result.add(ids.copyOfRange(chunkStart, ids.size))
    return result
}

data class CollapsePoint(val generation: Int, val meanVariance: Double, val varianceOfMean: Double)
fun simulateCollapse(sampleSize: Int, generations: Int, replicas: Int, accumulate: Boolean): List<CollapsePoint> {
    require(sampleSize > 1 && replicas > 1 && generations >= 0)
    val random = Random(0)
    val mean = DoubleArray(replicas)
    val variance = DoubleArray(replicas) { 1.0 }
    val sums = DoubleArray(replicas)
    val squares = DoubleArray(replicas)
    return (0..generations).map { generation ->
        if (generation > 0) for (i in mean.indices) {
            var sum = 0.0
            var square = 0.0
            val scale = sqrt(variance[i])
            repeat(sampleSize) {
                val x = mean[i] + scale * random.nextGaussian()
                sum += x
                square += x * x
            }
            sums[i] = if (accumulate) sums[i] + sum else sum
            squares[i] = if (accumulate) squares[i] + square else square
            val count = if (accumulate) sampleSize * generation else sampleSize
            mean[i] = sums[i] / count
            variance[i] = max(0.0, squares[i] / count - mean[i] * mean[i])
        }
        val average = mean.average()
        CollapsePoint(generation, variance.average(), mean.sumOf { (it - average).pow(2) } / (replicas - 1))
    }
}

private data class WordDistribution(val words: IntArray, val cumulative: IntArray) {
    fun draw(random: Random): Int {
        val target = random.nextInt(cumulative.last()) + 1
        val index = cumulative.binarySearch(target)
        return words[if (index >= 0) index else -index - 1]
    }
}

private fun wordDistribution(counts: Map<Int, Int>): WordDistribution {
    val ids = counts.keys.sorted().toIntArray()
    var total = 0
    return WordDistribution(ids, IntArray(ids.size) { i ->
        total += counts.getValue(ids[i])
        total
    })
}

data class BigramPoint(val generation: Int, val types: Int, val tailAlive: Double, val tailMass: Double)

fun simulateBigramCollapse(words: List<String>, generations: Int, accumulate: Boolean): List<BigramPoint> {
    val frequencies = words.groupingBy { it }.eachCount()
    val vocabulary = frequencies.entries.sortedByDescending { it.value }.take(20000).map { it.key }
    val ids = vocabulary.withIndex().associate { it.value to it.index }
    val unknown = vocabulary.size
    val tail = vocabulary.indices.sortedBy { frequencies.getValue(vocabulary[it]) }.take(vocabulary.size / 10)
    val random = Random(0)
    val unigram = hashMapOf<Int, Int>()
    val transitions = hashMapOf<Int, MutableMap<Int, Int>>()
    fun observe(sequence: IntArray) {
        sequence.forEach { unigram.merge(it, 1, Int::plus) }
        for (i in 0 until sequence.lastIndex) {
            transitions.getOrPut(sequence[i]) { hashMapOf() }.merge(sequence[i + 1], 1, Int::plus)
        }
    }
    observe(words.map { ids[it] ?: unknown }.toIntArray())
    return (0..generations).map { generation ->
        val total = unigram.values.sum()
        val point = BigramPoint(generation, unigram.keys.count { it != unknown },
            tail.count { it in unigram }.toDouble() / tail.size,
            tail.sumOf { unigram.getOrDefault(it, 0) }.toDouble() / total)
        if (generation < generations) {
            val initial = wordDistribution(unigram)
            val conditional = transitions.mapValues { wordDistribution(it.value) }
            val sampled = IntArray(words.size)
            for (i in sampled.indices) {
                val distribution = if (i % 200 == 0) initial else conditional[sampled[i - 1]] ?: initial
                sampled[i] = distribution.draw(random)
            }
            if (!accumulate) {
                unigram.clear()
                transitions.clear()
            }
            observe(sampled)
        }
        point
    }
}
