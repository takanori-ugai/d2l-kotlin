import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer
import com.google.gson.JsonArray
import com.google.gson.JsonObject
import com.google.gson.JsonParser
import java.io.ByteArrayInputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.nio.file.Files
import java.nio.file.Path
import org.apache.commons.compress.archivers.tar.TarArchiveInputStream
import kotlin.math.*

fun tarMembers(archive: Path, names: Set<String>, directory: Path): Map<String, Path> {
    require(names.all { it == Path.of(it).fileName.toString() })
    val found = linkedMapOf<String, Path>()
    TarArchiveInputStream(Files.newInputStream(archive).buffered()).use { tar ->
        while (true) {
            val member = tar.nextEntry ?: break
            if (member.name !in names) continue
            check(member.isFile && member.name !in found)
            val out = directory.resolve(member.name)
            Files.copy(tar, out)
            found[member.name] = out
        }
    }
    check(found.keys == names)
    return found
}

fun tokenizerJson(path: Path) = Files.newBufferedReader(path).use { JsonParser.parseReader(it).asJsonObject }

fun openByteTokenizer(json: JsonObject, extension: List<String> = emptyList()): HuggingFaceTokenizer {
    val content = json.deepCopy()
    val model = content.getAsJsonObject("model")
    val vocabulary = model.getAsJsonObject("vocab")
    val original = content.getAsJsonArray("added_tokens")
    val reserved = original.map { it.asJsonObject["id"].asInt }
    val added = JsonArray()
    var id = max(vocabulary.entrySet().maxOf { it.value.asInt }, reserved.maxOrNull() ?: -1) + 1
    for (piece in extension) {
        added.add(JsonObject().apply {
            addProperty("id", id++)
            addProperty("content", piece)
            for (key in listOf("single_word", "lstrip", "rstrip", "normalized", "special")) addProperty(key, false)
        })
    }
    content.add("added_tokens", added)
    return HuggingFaceTokenizer.newInstance(ByteArrayInputStream(content.toString().toByteArray()),
        mapOf("truncation" to "do_not_truncate", "padding" to "do_not_pad"))
}

fun HuggingFaceTokenizer.ids(text: String) = encode(text, false, false).ids.map(Long::toInt).toIntArray()

private fun logAdd(a: Double, b: Double): Double =
    if (a == Double.NEGATIVE_INFINITY) b else if (b == Double.NEGATIVE_INFINITY) a
    else max(a, b) + ln1p(exp(-abs(a - b)))

data class Segmentation(val pieces: List<String>, val score: Double, val logMass: Double)
private data class PieceEdge(val end: Int, val piece: String)
private data class PieceLattice(val length: Int, val edges: List<List<PieceEdge>>)

private fun pieceLattice(text: String, pieces: Set<String>, maxLength: Int): PieceLattice {
    val points = text.codePoints().toArray()
    return PieceLattice(points.size, points.indices.map { i ->
        (1..min(maxLength, points.size - i)).mapNotNull { n ->
            val piece = String(points, i, n)
            if (n == 1 || piece in pieces) PieceEdge(i + n, piece) else null
        }
    })
}

fun segmentUnigram(text: String, scores: Map<String, Double>, maxLength: Int = 8): Segmentation {
    val lattice = pieceLattice(text, scores.keys, maxLength)
    val best = DoubleArray(lattice.length + 1) { Double.NEGATIVE_INFINITY }
    val forward = best.copyOf()
    val previous = IntArray(best.size)
    val token = Array(best.size) { "" }
    best[0] = 0.0
    forward[0] = 0.0
    for ((i, edges) in lattice.edges.withIndex()) for ((end, piece) in edges) {
        val score = scores[piece] ?: -25.0
        val trial = best[i] + score
        if (trial > best[end]) {
            best[end] = trial
            previous[end] = i
            token[end] = piece
        }
        forward[end] = logAdd(forward[end], forward[i] + score)
    }
    val path = mutableListOf<String>()
    var position = lattice.length
    while (position > 0) {
        path.add(token[position])
        position = previous[position]
    }
    return Segmentation(path.asReversed(), best.last(), forward.last())
}

class TrainedUnigram(texts: List<String>, maxPieces: Int, private val maxLength: Int = 8) {
    private val lines = texts.filter(String::isNotBlank).map { "▁" + it.replace(' ', '▁') }
    private val counts = hashMapOf<String, Int>()
    init {
        for (line in lines) {
            val points = line.codePoints().toArray()
            for (i in points.indices) for (n in 1..min(points.size - i, maxLength)) {
                counts.merge(String(points, i, n), 1, Int::plus)
            }
        }
    }
    private val candidates = counts.filterKeys { it.codePointCount(0, it.length) == 1 } +
        counts.entries.filter { it.value > 1 && it.key.codePointCount(0, it.key.length) > 1 }
            .sortedWith(compareByDescending<Map.Entry<String, Int>> { it.value }.thenBy { it.key })
            .take(maxPieces).associate { it.key to it.value }
    private val lattices = lines.map { pieceLattice(it, candidates.keys, maxLength) }
    private fun normalize(c: Map<String, Double>): Map<String, Double> {
        val total = c.values.sum()
        return c.mapValues { ln(it.value / total) }
    }
    var scores = normalize(candidates.mapValues { it.value.toDouble() })
        private set
    fun epoch(): Double {
        val expected = scores.keys.associateWith { 1e-12 }.toMutableMap()
        var likelihood = 0.0
        for (lattice in lattices) {
            val forward = DoubleArray(lattice.length + 1) { Double.NEGATIVE_INFINITY }
            val backward = forward.copyOf()
            forward[0] = 0.0
            backward[lattice.length] = 0.0
            for ((i, edges) in lattice.edges.withIndex()) for ((end, piece) in edges) {
                forward[end] = logAdd(forward[end], forward[i] + scores.getValue(piece))
            }
            for (i in lattice.edges.indices.reversed()) for ((end, piece) in lattice.edges[i]) {
                backward[i] = logAdd(backward[i], backward[end] + scores.getValue(piece))
                expected.merge(piece, exp(forward[i] + scores.getValue(piece) + backward[end] - forward.last()), Double::plus)
            }
            likelihood += forward.last()
        }
        scores = normalize(expected)
        return likelihood
    }
    fun encode(text: String) = segmentUnigram("▁" + text.replace(' ', '▁'), scores, maxLength).pieces
}

data class LabShard(val binary: Path, val index: Path, val documents: Int, val tokens: Int, val wide: Boolean)
fun writeLabShards(documents: List<IntArray>, eos: Int, directory: Path, limit: Int, wide: Boolean): List<LabShard> {
    require(limit > 0 && documents.isNotEmpty())
    require(eos >= 0 && (wide || eos <= 65535))
    val batches = mutableListOf<MutableList<IntArray>>()
    var length = 0
    for (ids in documents) {
        require(ids.all { it >= 0 && it != eos && (wide || it <= 65535) })
        if (batches.isEmpty() || length + ids.size + 1 > limit) {
            batches.add(mutableListOf())
            length = 0
        }
        batches.last().add(ids)
        length += ids.size + 1
    }
    return batches.mapIndexed { i, batch ->
        val binary = directory.resolve("shard-$i.bin")
        val index = directory.resolve("shard-$i.idx")
        var offset = 0
        DataOutputStream(Files.newOutputStream(binary).buffered()).use { ids ->
            DataOutputStream(Files.newOutputStream(index).buffered()).use { offsets ->
                offsets.writeInt(0)
                fun write(value: Int) {
                    if (wide) ids.writeInt(Integer.reverseBytes(value))
                    else ids.writeShort(java.lang.Short.reverseBytes(value.toShort()).toInt())
                }
                for (document in batch) {
                    document.forEach(::write)
                    write(eos)
                    offset += document.size + 1
                    offsets.writeInt(Integer.reverseBytes(offset))
                }
            }
        }
        LabShard(binary, index, batch.size, offset, wide)
    }
}

fun readLabShard(shard: LabShard): List<IntArray> {
    val offsets = DataInputStream(Files.newInputStream(shard.index).buffered()).use { input ->
        IntArray(shard.documents + 1) { Integer.reverseBytes(input.readInt()) }.also { check(input.read() < 0) }
    }
    check(offsets.first() == 0 && offsets.last() == shard.tokens)
    return DataInputStream(Files.newInputStream(shard.binary).buffered()).use { input ->
        List(shard.documents) { i ->
            check(offsets[i + 1] > offsets[i])
            IntArray(offsets[i + 1] - offsets[i]) {
                if (shard.wide) Integer.reverseBytes(input.readInt())
                else java.lang.Short.toUnsignedInt(java.lang.Short.reverseBytes(input.readShort()))
            }
        }.also { check(input.read() < 0) }
    }
}

fun tokenOverlap(train: List<IntArray>, validation: List<IntArray>, width: Int): kotlin.Pair<Int, Int> {
    require(width > 0)
    val base = 1_000_003L
    var power = 1L
    repeat(width - 1) { power *= base }
    fun visit(docs: List<IntArray>, action: (Int, Int, Long) -> Unit) {
        for ((doc, ids) in docs.withIndex()) {
            if (ids.size < width) continue
            var hash = (0 until width).fold(0L) { acc, i -> acc * base + ids[i] }
            for (start in 0..ids.size - width) {
                action(doc, start, hash)
                if (start + width < ids.size) hash = (hash - ids[start] * power) * base + ids[start + width]
            }
        }
    }
    val index = hashMapOf<Long, MutableList<kotlin.Pair<Int, Int>>>()
    visit(train) { d, i, h -> index.getOrPut(h) { mutableListOf() }.add(d to i) }
    var hits = 0
    val affected = hashSetOf<Int>()
    visit(validation) { d, i, h ->
        if (index[h].orEmpty().any { (td, ti) -> (0 until width).all { train[td][ti + it] == validation[d][i + it] } }) {
            hits++
            affected.add(d)
        }
    }
    return hits to affected.size
}

data class TokenizerText(val language: String, val part: String, val text: String)
fun tokenizerTexts(path: Path, defaultLanguage: String = ""): List<TokenizerText> =
    org.apache.parquet.hadoop.ParquetReader.builder<org.apache.parquet.example.data.Group>(
        org.apache.parquet.hadoop.example.GroupReadSupport(), org.apache.hadoop.fs.Path(path.toUri()))
        .withConf(org.apache.hadoop.conf.Configuration()).build().use { reader ->
            buildList {
                while (true) {
                    val row = reader.read() ?: break
                    val language = if (row.type.containsField("lang")) row.getString("lang", 0) else defaultLanguage
                    add(TokenizerText(language, row.getString("part", 0), row.getString("text", 0)))
                }
            }
        }

fun readTokenPrefix(binary: Path, index: Path, documents: Int, eos: Int = 0): List<IntArray> =
    DataInputStream(Files.newInputStream(binary).buffered()).use { values ->
        DataInputStream(Files.newInputStream(index).buffered()).use { offsets ->
            var previous = Integer.reverseBytes(offsets.readInt())
            check(previous == 0)
            List(documents) {
                val end = Integer.reverseBytes(offsets.readInt())
                check(end > previous)
                val doc = IntArray(end - previous - 1) {
                    java.lang.Short.toUnsignedInt(java.lang.Short.reverseBytes(values.readShort()))
                }
                check(values.readShort().toInt() == eos)
                previous = end
                doc
            }
        }
    }

fun bytesPerToken(texts: List<String>, encode: (String) -> IntArray): Double =
    texts.sumOf { it.toByteArray().size }.toDouble() / texts.sumOf { encode(it).size }
