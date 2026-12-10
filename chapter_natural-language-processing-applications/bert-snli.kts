import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Activation
import ai.djl.nn.Block
import ai.djl.training.dataset.ArrayDataset
import com.google.gson.JsonParser
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.nio.file.Path
import java.util.Locale
import java.util.Random
import java.util.zip.ZipFile

private val bertWidth = 256
private val bertLength = 512

private class BertLayer(scope: NDManager, rng: Random) {
    val attention = TransformerAttention(scope, bertWidth, 4, rng, bias = true, dropout = 0.1f)
    val first = StreamNorm(scope, bertWidth, false)
    val second = StreamNorm(scope, bertWidth, false)
    val up = Projection(scope, bertWidth, 512, rng, true)
    val down = Projection(scope, 512, bertWidth, rng, true)
    private val dropout = TransformerDropout(scope, 0.1f)
    val parameters = attention.parameters + first.parameters + second.parameters + up.parameters + down.parameters

    fun forward(x: NDArray, mask: NDArray, training: Boolean): NDArray {
        val attended = first(x.add(dropout.forward(attention.forward(x, x, x, mask, training), training)))
        return second(attended.add(dropout.forward(down(Activation.relu(up(attended))), training)))
    }
}

class BertClassifier(scope: NDManager, val vocab: Vocab) : TextClassifier {
    private val rng = Random(0)
    private val tokens = sentimentEmbedding(vocab, bertWidth)
    private val segments = sentimentEmbedding(Vocab(emptyList(), 1, listOf("1")), bertWidth)
    private val positions = scope.zeros(Shape(1, bertLength.toLong(), bertWidth.toLong())).apply { setRequiresGradient(true) }
    private val layers = List(2) { BertLayer(scope, rng) }
    private val pooler = Projection(scope, bertWidth, bertWidth, rng, true)
    private val classifier = Projection(scope, bertWidth, 3, rng, true)
    private val store = ai.djl.training.ParameterStore(scope, false)
    init {
        tokens.initialize(scope, DataType.FLOAT32, Shape(1, 1))
        segments.initialize(scope, DataType.FLOAT32, Shape(1, 1))
    }

    override val blocks: List<Block> = listOf(tokens, segments)
    override val trainableParameters = blocks.flatMap { it.parameters.values() }.map { it.array } +
        listOf(positions) + layers.flatMap { it.parameters } + pooler.parameters + classifier.parameters

    fun checkpointWeights(): Map<String, kotlin.Pair<NDArray, Boolean>> = buildMap {
        fun projection(prefix: String, layer: Projection) {
            put("$prefix.weight", layer.weight to true)
            put("$prefix.bias", requireNotNull(layer.offset) to false)
        }
        fun normalization(prefix: String, norm: StreamNorm) {
            put("$prefix.weight", norm.parameters[0] to false)
            put("$prefix.bias", norm.parameters[1] to false)
        }
        put("encoder.pos_embedding", positions to false)
        put("encoder.token_embedding.weight", tokens.parameters.values().single().array to false)
        put("encoder.segment_embedding.weight", segments.parameters.values().single().array to false)
        for ((index, layer) in layers.withIndex()) {
            val prefix = "encoder.blks.$index"
            projection("$prefix.attention.W_q", layer.attention.query)
            projection("$prefix.attention.W_k", layer.attention.key)
            projection("$prefix.attention.W_v", layer.attention.value)
            projection("$prefix.attention.W_o", layer.attention.output)
            projection("$prefix.ffn.dense1", layer.up)
            projection("$prefix.ffn.dense2", layer.down)
            normalization("$prefix.addnorm1.ln", layer.first)
            normalization("$prefix.addnorm2.ln", layer.second)
        }
        projection("hidden.0", pooler)
    }

    override fun predict(input: NDList, training: Boolean): NDArray {
        val (ids, segmentsIds, validLengths) = input
        val length = ids.shape[1]
        require(length in 3L..bertLength.toLong())
        val columns = ids.manager.create(IntArray(length.toInt()) { it }, Shape(1, length))
        val mask = columns.gte(validLengths.reshape(-1, 1)).toType(DataType.FLOAT32, false)
            .mul(-1e9f).reshape(ids.shape[0], 1, 1, length)
        var stream = tokens.value(store, ids, training).add(segments.value(store, segmentsIds, training))
            .add(positions.get(":, :$length, :").also { it.attach(ids.manager) })
        for (layer in layers) stream = layer.forward(stream, mask, training)
        return classifier(pooler(stream.get(":, 0, :")).tanh())
    }
}

private data class TensorLocation(val key: String, val offset: Long, val dimensions: List<Long>)

fun loadSmallBert(scope: NDManager, directory: Path, index: Path): BertClassifier {
    // The index describes the raw float storage in this exact, checksum-verified legacy checkpoint.
    val archive = downloadTextArchive(directory, "https://d2l-data.s3-accelerate.amazonaws.com/bert.small.torch.zip",
        "bert.small.torch.zip", "c72329e68a732bef0452e4b96a1c341c8910f81f")
    return ZipFile(archive.toFile()).use { zip ->
        val folder = "bert.small.torch/"
        val names = zip.getInputStream(zip.getEntry(folder + "vocab.json")).bufferedReader().use { reader ->
            JsonParser.parseReader(reader).asJsonArray.map { it.asString }
        }
        check(names.first() == "<unk>" && names.size == names.toSet().size)
        val vocab = Vocab(emptyList(), 1, names.drop(1))
        val model = BertClassifier(scope, vocab)
        val targets = model.checkpointWeights()
        val locations = Files.readAllLines(index).filter { it.isNotBlank() && !it.startsWith("#") }.map { line ->
            val (key, offset, shape) = line.split('\t')
            TensorLocation(key, offset.toLong(), shape.split(',').map(String::toLong))
        }.sortedBy(TensorLocation::offset)
        check(locations.map(TensorLocation::key).toSet() == targets.keys)
        zip.getInputStream(zip.getEntry(folder + "pretrained.params")).buffered().use { input ->
            var position = 0L
            for (location in locations) {
                val (target, transpose) = targets.getValue(location.key)
                val expected = if (transpose) location.dimensions.reversed() else location.dimensions
                check(target.shape.shape.toList() == expected)
                val bytes = Math.multiplyExact(target.size(), 4).toInt()
                input.skipNBytes(location.offset - position)
                val raw = input.readNBytes(bytes)
                check(raw.size == bytes)
                val values = FloatArray(bytes / 4)
                ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(values)
                if (transpose) {
                    val columns = location.dimensions.last().toInt()
                    val rows = location.dimensions.first().toInt()
                    target.set(FloatArray(values.size) { i -> values[i % rows * columns + i / rows] })
                } else target.set(values)
                position = location.offset + bytes
            }
        }
        model
    }
}

fun bertSnliData(scope: NDManager, rows: List<InferenceExample>, vocab: Vocab, length: Int, batch: Int, shuffle: Boolean): ArrayDataset {
    require(length in 3..bertLength && rows.isNotEmpty())
    val shape = Shape(rows.size.toLong(), length.toLong())
    val ids = IntArray(Math.multiplyExact(rows.size, length)) { vocab.getIdx("<pad>") }
    val segments = IntArray(ids.size)
    val valid = IntArray(rows.size)
    for ((rowIndex, row) in rows.withIndex()) {
        val first = wordTokens(row.premise.lowercase(Locale.ROOT))
        val second = wordTokens(row.hypothesis.lowercase(Locale.ROOT))
        var a = first.size
        var b = second.size
        while (a + b > length - 3) {
            if (a > b) a-- else b--
        }
        val tokens = listOf("<cls>") + first.take(a) + "<sep>" + second.take(b) + "<sep>"
        valid[rowIndex] = tokens.size
        for ((i, token) in tokens.withIndex()) {
            val offset = rowIndex * length + i
            ids[offset] = vocab.getIdx(token)
            segments[offset] = if (i < a + 2) 0 else 1
        }
    }
    return ArrayDataset.Builder().setData(scope.create(ids, shape), scope.create(segments, shape), scope.create(valid))
        .optLabels(scope.create(rows.map(InferenceExample::label).toIntArray())).setSampling(batch, shuffle).build()
}
