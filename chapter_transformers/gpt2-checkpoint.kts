import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import com.google.gson.JsonParser
import java.net.URI
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardOpenOption
import java.util.Random
import kotlin.math.exp

private val gpt2Root = "https://huggingface.co/openai-community/gpt2/resolve/main/"
private val gpt2Directory = Path.of(System.getenv("D2L_GPT2_DATA") ?: "../data/gpt2")

class Gpt2Tokenizer(vocabPath: Path, mergesPath: Path) {
    private val ids = Files.newBufferedReader(vocabPath).use { reader ->
        JsonParser.parseReader(reader).asJsonObject.entrySet().associate { (piece, index) -> piece to index.asInt }
    }
    private val pieces = ids.entries.associate { (piece, id) -> id to piece }
    private val ranks = Files.newBufferedReader(mergesPath).useLines { lines ->
        lines.filter { it.isNotBlank() && !it.startsWith("#version:") }
            .mapIndexed { index, line ->
                val parts = line.split(' ', limit = 2)
                (parts[0] to parts[1]) to index
            }.toMap()
    }
    private val direct = (33..126) + (161..172) + (174..255)
    private val charForByte = CharArray(256)
    private val byteForChar: Map<Char, Byte>
    private val pattern = Regex("'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+")
    private val cache = mutableMapOf<String, IntArray>()

    init {
        var extra = 256
        for (i in charForByte.indices) charForByte[i] = if (i in direct) i.toChar() else (extra++).toChar()
        byteForChar = charForByte.withIndex().associate { (i, char) -> char to i.toByte() }
    }

    private fun encodeChunk(chunk: String): IntArray {
        var tokens = chunk.toByteArray(Charsets.UTF_8).map { charForByte[it.toInt() and 255].toString() }
        while (tokens.size > 1) {
            val best = tokens.zipWithNext().filter { it in ranks }.minByOrNull { ranks.getValue(it) } ?: break
            val merged = mutableListOf<String>()
            var i = 0
            while (i < tokens.size) {
                if (i + 1 < tokens.size && tokens[i] == best.first && tokens[i + 1] == best.second) {
                    merged.add(tokens[i] + tokens[i + 1])
                    i += 2
                } else merged.add(tokens[i++])
            }
            tokens = merged
        }
        return tokens.map(ids::getValue).toIntArray()
    }

    fun encode(text: String) = pattern.findAll(text).flatMap { match ->
        cache.getOrPut(match.value) { encodeChunk(match.value) }.asSequence()
    }.toList().toIntArray()

    fun decode(tokens: IntArray): String = tokens.asSequence().filter { it != 50256 }
        .flatMap { id -> pieces.getValue(id).asSequence().map(byteForChar::getValue) }
        .toList().toByteArray().toString(Charsets.UTF_8)
}

fun gpt2Tokenizer() = Gpt2Tokenizer(
    languageAsset(URI.create(gpt2Root + "vocab.json"), gpt2Directory, "f0223209235343bc067d7da838328bced8085ae1"),
    languageAsset(URI.create(gpt2Root + "merges.txt"), gpt2Directory, "396d4d8ec90cb02f4d56e049e0e4add868bcd943"))

fun loadGpt2(scope: NDManager): ByteGPT {
    val path = languageAsset(URI.create(gpt2Root + "model.safetensors"), gpt2Directory, "89a76996d7c6ee89b86618a265483aab73e61d50")
    val model = ByteGPT(scope, 50257, 768, 12, 12, 1024, rotary = false, rms = false, swiglu = false, bias = true)
    FileChannel.open(path, StandardOpenOption.READ).use { file ->
        val headerSize = file.map(FileChannel.MapMode.READ_ONLY, 0, 8).order(ByteOrder.LITTLE_ENDIAN).long
        require(headerSize in 1..1_000_000)
        val headerBytes = ByteArray(headerSize.toInt())
        file.map(FileChannel.MapMode.READ_ONLY, 8, headerSize).get(headerBytes)
        val header = JsonParser.parseString(headerBytes.toString(Charsets.UTF_8)).asJsonObject
        fun assign(name: String, target: NDArray) {
            val entry = header.getAsJsonObject(name)
            require(entry.get("dtype").asString == "F32")
            require(entry.getAsJsonArray("shape").map { it.asLong }.toLongArray().contentEquals(target.shape.shape))
            val offsets = entry.getAsJsonArray("data_offsets")
            val start = offsets[0].asLong
            val length = offsets[1].asLong - start
            require(length == target.size() * 4)
            val buffer = file.map(FileChannel.MapMode.READ_ONLY, headerSize + 8 + start, length)
                .order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            val values = FloatArray(target.size().toInt())
            buffer.get(values)
            target.set(values)
        }
        fun norm(prefix: String, layer: StreamNorm) {
            assign("$prefix.weight", layer.parameters[0])
            assign("$prefix.bias", layer.parameters[1])
        }
        fun linear(prefix: String, layer: Projection) {
            assign("$prefix.weight", layer.weight)
            assign("$prefix.bias", requireNotNull(layer.offset))
        }
        assign("wte.weight", model.tokens.weight)
        assign("wpe.weight", requireNotNull(model.positions).weight)
        norm("ln_f", model.norm)
        for ((i, block) in model.blocks.withIndex()) {
            norm("h.$i.ln_1", block.norm1)
            norm("h.$i.ln_2", block.norm2)
            linear("h.$i.attn.c_attn", block.attention.fused)
            linear("h.$i.attn.c_proj", block.attention.output)
            val ff = block.mlp as TransformerFeedForward
            linear("h.$i.mlp.c_fc", ff.up)
            linear("h.$i.mlp.c_proj", ff.down)
        }
    }
    return model
}

fun sampleToken(logits: FloatArray, temperature: Double, topK: Int?, rng: Random): Int {
    require(temperature > 0.0 && (topK == null || topK in 1..logits.size))
    if (topK == 1) return logits.indices.maxBy { logits[it] }
    val maximum = logits.max()
    val cutoff = if (topK == null) Float.NEGATIVE_INFINITY else logits.copyOf().apply { sort() }[logits.size - topK]
    val weights = DoubleArray(logits.size) { if (logits[it] >= cutoff) exp((logits[it] - maximum) / temperature) else 0.0 }
    var point = rng.nextDouble() * weights.sum()
    return weights.indices.firstOrNull { point -= weights[it]; point < 0 } ?: logits.indices.maxBy { logits[it] }
}

fun generate(scope: NDManager, model: ByteGPT, prefix: IntArray, count: Int, temperature: Double = 1.0,
    topK: Int? = null, rng: Random = Random(0)): IntArray {
    require(prefix.isNotEmpty())
    val all = prefix.toMutableList()
    repeat(count) {
        scope.newSubManager().use { step ->
            val ids = all.takeLast(model.maxLength).toIntArray()
            val logits = model.forward(step.create(ids, Shape(1, ids.size.toLong())), lastOnly = true)
            all.add(sampleToken(logits.toFloatArray(), temperature, topK, rng))
        }
    }
    return all.toIntArray()
}
