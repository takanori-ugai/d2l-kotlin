import com.google.gson.JsonObject
import com.google.gson.JsonParser
import java.math.BigInteger
import java.net.URI
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.nio.file.Path
import java.security.MessageDigest
import java.text.Normalizer
import java.util.Collections
import java.util.HexFormat
import java.util.Locale
import java.util.Random
import java.util.zip.GZIPInputStream
import org.apache.hadoop.conf.Configuration
import org.apache.parquet.example.data.Group
import org.apache.parquet.hadoop.ParquetReader
import org.apache.parquet.hadoop.example.GroupReadSupport
import org.bouncycastle.crypto.digests.Blake2bDigest
import kotlin.math.pow
import kotlin.math.round

private val wordPattern = Regex("[\\p{L}\\p{M}\\p{N}\\p{Pc}\\u200C\\u200D]+")
fun words(text: String) = wordPattern.findAll(Normalizer.normalize(text, Normalizer.Form.NFC).lowercase(Locale.ROOT))
    .map { it.value }.toList()
fun shingles(text: String, n: Int = 5): Set<String> {
    require(n > 0)
    return words(text).asSequence().windowed(n).map { it.joinToString(" ") }.toHashSet()
}

fun jaccard(a: Set<String>, b: Set<String>): Double {
    val shared = if (a.size < b.size) a.count { it in b } else b.count { it in a }
    val total = a.size + b.size - shared
    return if (total == 0) 0.0 else shared.toDouble() / total
}
fun containment(a: Set<String>, b: Set<String>): Double {
    val (small, large) = if (a.size < b.size) a to b else b to a
    return if (small.isEmpty()) 0.0 else small.count { it in large }.toDouble() / small.size
}
fun textHash(text: String) = HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256")
    .digest(text.toByteArray(Charsets.UTF_8)))
fun nfcHash(text: String) = textHash(Normalizer.normalize(text, Normalizer.Form.NFC))

data class AuditPage(val id: String, val url: String, val role: String, val text: String) {
    val host get() = runCatching { URI.create(url).host?.lowercase(Locale.ROOT) }.getOrNull().orEmpty()
}
fun auditPages(path: Path): List<AuditPage> = ParquetReader.builder<Group>(GroupReadSupport(),
    org.apache.hadoop.fs.Path(path.toUri())).withConf(Configuration()).build().use { reader ->
    buildList {
        while (true) {
            val r = reader.read() ?: break
            add(AuditPage(r.getString("id", 0), r.getString("url", 0), r.getString("role", 0), r.getString("text", 0)))
        }
    }
}
fun dedupRows(path: Path): List<JsonObject> = Files.newInputStream(path).use { file ->
    val stream = if (path.fileName.toString().endsWith(".gz")) GZIPInputStream(file) else file
    stream.bufferedReader(Charsets.UTF_8).useLines { lines ->
        lines.filter(String::isNotBlank).map { JsonParser.parseString(it).asJsonObject }.toList()
    }
}

class MinHasher(val size: Int, seed: Long) {
    private val prime = (1L shl 61) - 1
    private val rng = Random(seed)
    private val a = LongArray(size) { 1L + rng.nextLong(prime - 1) }
    private val b = LongArray(size) { rng.nextLong(prime) }

    // Reduce the unsigned 122-bit product modulo the Mersenne prime.
    private fun linearHash(x: Long, row: Int): Long {
        val hi = Math.multiplyHigh(x, a[row])
        val lo = x * a[row]
        val folded = (lo and prime) + (lo ushr 61) + (hi shl 3)
        val withBias = folded + b[row]
        val out = (withBias and prime) + (withBias ushr 61)
        return if (out >= prime) out - prime else out
    }

    fun hash(tokens: Set<String>): LongArray? {
        if (tokens.isEmpty()) return null
        val digest = Blake2bDigest(64)
        val result = LongArray(size) { prime }
        val bytes = ByteArray(8)
        val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        for (token in tokens) {
            val encoded = token.toByteArray(Charsets.UTF_8)
            digest.update(encoded, 0, encoded.size)
            digest.doFinal(bytes, 0)
            val raw = buffer.getLong(0)
            val key = java.lang.Long.remainderUnsigned(raw, prime)
            for (row in result.indices) result[row] = minOf(result[row], linearHash(key, row))
        }
        return result
    }

    fun verifyArithmetic() {
        val p = BigInteger.valueOf(prime)
        val testRng = Random(5)
        repeat(1000) {
            val row = it % size
            val x = testRng.nextLong(prime)
            val expected = BigInteger.valueOf(x).multiply(BigInteger.valueOf(a[row])).add(BigInteger.valueOf(b[row])).mod(p).toLong()
            check(linearHash(x, row) == expected)
        }
    }
}

fun estimateJaccard(a: LongArray?, b: LongArray?) =
    if (a == null || b == null) 0.0 else a.indices.count { a[it] == b[it] }.toDouble() / a.size
fun bandCollision(similarity: Double, bands: Int, rows: Int) = -Math.expm1(bands * Math.log1p(-similarity.pow(rows)))
fun bandMatch(a: LongArray?, b: LongArray?, bands: Int, rows: Int) =
    a != null && b != null && (0 until bands).any { i -> (i * rows until (i + 1) * rows).all { a[it] == b[it] } }

private class BandKey(private val values: LongArray) {
    override fun equals(other: Any?) = other is BandKey && values.contentEquals(other.values)
    override fun hashCode() = values.contentHashCode()
}

data class LshResult(val edges: Set<Long>, val largestBucket: Int, val cut: Int)
fun lsh(signatures: List<LongArray?>, bands: Int, rows: Int, maxBucket: Int = 1000): LshResult {
    var largest = 0
    var truncated = 0
    val edges = linkedSetOf<Long>()
    for (band in 0 until bands) {
        val buckets = hashMapOf<BandKey, MutableList<Int>>()
        for ((row, signature) in signatures.withIndex()) {
            if (signature == null) continue
            val key = BandKey(signature.copyOfRange(band * rows, (band + 1) * rows))
            buckets.getOrPut(key) { mutableListOf() }.add(row)
        }
        for (bucket in buckets.values) {
            largest = maxOf(largest, bucket.size)
            if (bucket.size > maxBucket) truncated++
            val kept = bucket.take(maxBucket)
            for (j in kept.indices) for (i in 0 until j) edges.add((kept[i].toLong() shl 32) or kept[j].toLong())
        }
    }
    return LshResult(edges, largest, truncated)
}

fun minClusters(size: Int, edges: Set<Long>): IntArray {
    val parent = IntArray(size) { it }
    fun root(x: Int): Int {
        var a = x
        while (parent[a] != a) {
            parent[a] = parent[parent[a]]
            a = parent[a]
        }
        return a
    }
    for (entry in edges) {
        val a = root((entry ushr 32).toInt())
        val b = root(entry.toInt())
        parent[maxOf(a, b)] = minOf(a, b)
    }
    return IntArray(size, ::root)
}

fun perturb(text: String, operation: String, parameters: JsonObject, vocabulary: List<String>): String {
    val rng = Random(parameters["seed"].asLong)
    if (operation == "trunc") {
        val tokens = wordPattern.findAll(text).toList()
        if (tokens.isEmpty()) return text
        val count = round(parameters["frac"].asDouble * tokens.size).toInt().coerceIn(1, tokens.size)
        return text.substring(0, tokens[count - 1].range.last + 1)
    }
    if (operation == "sub" || operation == "del") {
        val pattern = if (operation == "sub") wordPattern else Regex(wordPattern.pattern + "[^\\S\\n]*")
        val spans = pattern.findAll(text).toList()
        if (spans.isEmpty()) return text
        val count = round(parameters["rate"].asDouble * spans.size).toInt().coerceIn(1, spans.size)
        val where = spans.indices.toMutableList().also { Collections.shuffle(it, rng) }.take(count).sorted()
        return buildString {
            var start = 0
            for (i in where) {
                val token = spans[i]
                append(text.substring(start, token.range.first))
                if (operation == "sub") append(vocabulary[rng.nextInt(vocabulary.size)])
                start = token.range.last + 1
            }
            append(text.substring(start))
        }
    }
    val paragraphs = text.split('\n').toMutableList()
    when (operation) {
        "shuffle" -> Collections.shuffle(paragraphs, rng)
        "boiler" -> {
            val sentence = "Follow our latest updates and browse the links to find other articles from this site."
            val count = parameters["words"].asInt
            val words = sentence.split(' ')
            val filler = List(count) { words[it % words.size] }.joinToString(" ")
            paragraphs.add(rng.nextInt(paragraphs.size + 1), filler)
        }
        else -> error("Unrecognized edit $operation")
    }
    return paragraphs.joinToString("\n")
}

class WordNgramIndex(private val length: Int) {
    private val keyed = hashMapOf<String, MutableSet<String>>()
    private val ids = hashSetOf<String>()
    val keys get() = keyed.size
    fun add(text: String, id: String) {
        require(ids.add(id))
        for (key in shingles(text, length)) keyed.getOrPut(key) { linkedSetOf() }.add(id)
    }
    fun query(text: String): Map<String, Int> {
        val counts = hashMapOf<String, Int>()
        for (key in shingles(text, length)) for (id in keyed[key].orEmpty()) counts.merge(id, 1, Int::plus)
        return counts
    }
}

fun contaminate(source: String, plant: JsonObject): String {
    check(textHash(source) == plant["source_hash"].asString)
    if (plant["form"].asString == "control") return source
    val offset = plant["char_start"].asInt - 1
    val index = source.offsetByCodePoints(0, offset)
    val text = plant["text"].asString
    val joined = source.substring(0, index) + "\n" + text + "\n" + source.substring(index)
    val end = joined.offsetByCodePoints(0, plant["char_end"].asInt)
    check(joined.substring(index + 1, end) == text)
    return joined
}

fun suffixArray(input: String): IntArray = suffixArray(input.codePoints().toArray())

private fun suffixArray(chars: IntArray): IntArray {
    var ranks = chars
    var order = chars.indices.toList()
    var step = 1
    while (step < chars.size) {
        fun following(i: Int) = if (i + step < ranks.size) ranks[i + step] else -1
        order = order.sortedWith(compareBy<Int> { ranks[it] }.thenBy { following(it) })
        val next = IntArray(chars.size)
        for (j in 1 until order.size) {
            val a = order[j - 1]
            val b = order[j]
            next[b] = next[a] + if (ranks[a] != ranks[b] || following(a) != following(b)) 1 else 0
        }
        ranks = next
        if (ranks[order.last()] == order.lastIndex) break
        step *= 2
    }
    return order.toIntArray()
}

fun longestRepeated(input: String): String = longestRepeated(listOf(input))

fun longestRepeated(documents: List<String>): String {
    val points = documents.flatMapIndexed { i, document ->
        document.codePoints().toArray().asList() + (Character.MAX_CODE_POINT + i + 1)
    }.toIntArray()
    val suffixes = suffixArray(points)
    val positions = IntArray(points.size)
    suffixes.forEachIndexed { rank, start -> positions[start] = rank }
    var longest = 0
    var start = 0
    var common = 0
    for (i in points.indices) {
        val rank = positions[i]
        if (rank == 0) {
            common = 0
            continue
        }
        val previous = suffixes[rank - 1]
        while (i + common < points.size && previous + common < points.size &&
            points[i + common] == points[previous + common]
        ) common++
        if (common > longest) {
            longest = common
            start = i
        }
        if (common > 0) common--
    }
    return String(points, start, longest)
}

data class BenchmarkItem(val id: String, val benchmark: String, val question: String, val answer: String) {
    val text get() = "$question\n$answer"
}

fun benchmarkRows(path: Path, benchmark: String): List<BenchmarkItem> {
    require(benchmark in listOf("gsm8k", "arc", "mmlu"))
    return ParquetReader.builder<Group>(GroupReadSupport(), org.apache.hadoop.fs.Path(path.toUri()))
        .withConf(Configuration()).build().use { reader ->
        buildList {
            while (true) {
                val row = reader.read() ?: break
                val question = row.getString("question", 0).trim()
                fun strings(group: Group): List<String> {
                    val field = group.type.getFieldName(0)
                    return List(group.getFieldRepetitionCount(0)) { i ->
                        if (group.type.getType(0).isPrimitive) group.getString(0, i)
                        else group.getGroup(field, i).getString(0, 0)
                    }
                }
                when (benchmark) {
                    "gsm8k" -> add(BenchmarkItem("gsm8k-$size", benchmark, question, row.getString("answer", 0)))
                    "arc" -> {
                        val choices = row.getGroup("choices", 0)
                        val labels = strings(choices.getGroup("label", 0))
                        val texts = strings(choices.getGroup("text", 0))
                        val answer = texts[labels.indexOf(row.getString("answerKey", 0))]
                        add(BenchmarkItem("arc-${row.getString("id", 0)}", benchmark, question, answer))
                    }
                    else -> {
                        val choices = strings(row.getGroup("choices", 0))
                        val indexType = row.type.getType("answer").asPrimitiveType().primitiveTypeName.name
                        val answer = if (indexType == "INT64") row.getLong("answer", 0).toInt() else row.getInteger("answer", 0)
                        add(BenchmarkItem("mmlu-$size", benchmark, question, choices[answer]))
                    }
                }
            }
        }
    }
}
