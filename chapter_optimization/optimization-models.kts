import ai.djl.basicdataset.cv.classification.FashionMnist
import blue.strategic.parquet.ParquetReader
import java.io.ByteArrayOutputStream
import java.security.MessageDigest
import kotlin.math.exp
import kotlin.math.sqrt
import kotlin.random.Random

private fun fileSha1(file: Path): String {
    val digest = MessageDigest.getInstance("SHA-1")
    Files.newInputStream(file).use { stream ->
        val buffer = ByteArray(65536)
        while (true) {
            val count = stream.read(buffer)
            if (count < 0) break
            digest.update(buffer, 0, count)
        }
    }
    return digest.digest().joinToString("") { "%02x".format(it) }
}

fun wikiText103(
    split: String, sha1: String, maxBytes: Int = Int.MAX_VALUE,
    cache: Path = Paths.get("data", "wikitext-103")
): ByteArray {
    val directory = Files.createDirectories(cache)
    val file = directory.resolve("$split.parquet")
    if (!Files.isRegularFile(file) || fileSha1(file) != sha1) {
        val staged = Files.createTempFile(directory, "$split-", ".tmp")
        try {
            val url = URI("https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/$split.parquet")
            val connection = url.toURL().openConnection()
            connection.connectTimeout = 20_000
            connection.readTimeout = 60_000
            connection.getInputStream().use { input ->
                Files.copy(input, staged, StandardCopyOption.REPLACE_EXISTING)
            }
            check(fileSha1(staged) == sha1) { "Unexpected checksum for $split" }
            Files.move(staged, file, StandardCopyOption.REPLACE_EXISTING)
        } finally {
            Files.deleteIfExists(staged)
        }
    }
    val output = ByteArrayOutputStream()
    ParquetReader.streamContentToStrings(file.toFile()).use { stream ->
        val iterator = stream.iterator()
        while (output.size() < maxBytes && iterator.hasNext()) {
            val row = iterator.next()
            val bytes = row.single().toByteArray()
            output.write(bytes, 0, minOf(bytes.size, maxBytes - output.size()))
        }
    }
    return output.toByteArray()
}

fun byteWindows(corpus: ByteArray, start: IntArray, steps: Int, manager: NDManager): kotlin.Pair<NDArray, NDArray> {
    val shape = Shape(start.size.toLong(), steps.toLong())
    fun convert(offset: Int): NDArray = manager.create(LongArray(start.size * steps) { index ->
        (corpus[start[index / steps] + index % steps + offset].toInt() and 255).toLong()
    }, shape)
    return convert(0) to convert(1)
}

class CausalLayer(val modelWidth: Long, val heads: Long) : AbstractBlock(1) {
    private val normAttention = addChildBlock("normAttention", LayerNorm.builder().axis(2).build())
    private val qkv = addChildBlock("qkv", Linear.builder().setUnits(modelWidth * 3).build())
    private val project = addChildBlock("project", Linear.builder().setUnits(modelWidth).build())
    private val normFeedForward = addChildBlock("normFeedForward", LayerNorm.builder().axis(2).build())
    private val feedForward = addChildBlock("feedForward", SequentialBlock()
        .add(Linear.builder().setUnits(modelWidth * 4).build()).add(Activation::gelu)
        .add(Linear.builder().setUnits(modelWidth).build()))

    override fun getOutputShapes(inputShapes: Array<Shape>): Array<Shape> = inputShapes

    override fun initializeChildBlocks(manager: NDManager, dataType: DataType, vararg inputShapes: Shape) {
        for (block in listOf(normAttention, qkv, project, normFeedForward, feedForward)) {
            block.initialize(manager, dataType, *inputShapes)
        }
    }

    override fun forwardInternal(
        store: ParameterStore, inputs: NDList, training: Boolean, params: PairList<String, Any>?
    ): NDList {
        val x = inputs.head()
        val (batch, steps) = x.shape.shape
        val size = modelWidth / heads
        fun apply(block: Block, value: NDArray): NDArray = block.forward(store, NDList(value), training).head()
        val projected = apply(qkv, apply(normAttention, x))
        fun split(start: Long): NDArray = projected.get(NDIndex(":,:,{}:{}", start, start + modelWidth))
            .reshape(batch, steps, heads, size).transpose(0, 2, 1, 3)
        val query = split(0)
        val key = split(modelWidth)
        val value = split(modelWidth * 2)
        val indices = x.manager.arange(steps.toInt())
        val mask = indices.reshape(1, steps).gt(indices.reshape(steps, 1)).toType(x.dataType, false).mul(-1e9f)
        val scores = query.matMul(key.transpose(0, 1, 3, 2)).div(sqrt(size.toDouble())).add(mask)
        val attended = scores.softmax(-1).matMul(value).transpose(0, 2, 1, 3).reshape(batch, steps, modelWidth)
        val hidden = x.add(apply(project, attended))
        return NDList(hidden.add(apply(feedForward, apply(normFeedForward, hidden))))
    }
}

class TinyByteLM(private val width: Long = 128, heads: Long = 2, layers: Int = 2, private val maxLength: Long = 64) : AbstractBlock(1) {
    private val embedding = addParameter(Parameter.builder().setName("tokenEmbedding").setType(Parameter.Type.WEIGHT)
        .optShape(Shape(256, width)).optInitializer(NormalInitializer(1f)).build())
    private val position = addParameter(Parameter.builder().setName("positionEmbedding").setType(Parameter.Type.WEIGHT)
        .optShape(Shape(maxLength, width)).optInitializer(NormalInitializer(1f)).build())
    private val core = addChildBlock("decoder", SequentialBlock().apply {
        repeat(layers) { add(CausalLayer(width, heads)) }
        add(LayerNorm.builder().axis(2).build())
        add(Linear.builder().setUnits(256).build())
    })

    override fun getOutputShapes(inputShapes: Array<Shape>): Array<Shape> = arrayOf(inputShapes[0].add(256))
    override fun initializeChildBlocks(manager: NDManager, dataType: DataType, vararg inputShapes: Shape) {
        core.initialize(manager, dataType, inputShapes[0].add(width))
    }
    override fun forwardInternal(
        store: ParameterStore, inputs: NDList, training: Boolean, params: PairList<String, Any>?
    ): NDList {
        val tokens = inputs.head()
        val steps = tokens.shape[1]
        require(steps <= maxLength)
        val values = Embedding.embedding(tokens, store.getValue(embedding, tokens.device, training), SparseFormat.DENSE).head()
        val positional = store.getValue(position, tokens.device, training).get(NDIndex("0:{},:", steps))
        return core.forward(store, NDList(values.add(positional)), training)
    }
}

fun fashionCnn(): SequentialBlock = SequentialBlock().apply {
    for (filters in listOf(32, 64)) {
        add(Conv2d.builder().setFilters(filters).setKernelShape(Shape(3, 3)).optPadding(Shape(1, 1)).build())
        add(Activation::relu)
        add(Pool.maxPool2dBlock(Shape(2, 2), Shape(2, 2)))
    }
    add(Blocks.batchFlattenBlock())
    add(Linear.builder().setUnits(128).build())
    add(Activation::relu)
    add(Linear.builder().setUnits(10).build())
}

fun logitsLoss(logits: NDArray, labels: NDArray): NDArray {
    val width = logits.shape.lastDimension
    val flattenedLabels = labels.reshape(-1)
    return Loss.softmaxCrossEntropyLoss().evaluate(NDList(flattenedLabels), NDList(logits.reshape(-1, width))).mean()
}

fun stepParameters(model: Block, optimizer: Optimizer, loss: () -> NDArray, scope: NDManager): Float {
    val value = scope.engine.newGradientCollector().use { collector ->
        val objective = loss()
        val scalar = objective.getFloat()
        collector.backward(objective)
        scalar
    }
    for (entry in model.parameters) {
        val parameter = entry.value
        parameter.array.gradient.use { gradient ->
            optimizer.update(entry.key, parameter.array, gradient)
            gradient.muli(0f)
        }
    }
    return value
}

fun lmPerplexity(model: Block, corpus: ByteArray, steps: Int, batchSize: Int, scope: NDManager): Double {
    var nll = 0.0
    var count = 0L
    for (ranges in (0 until corpus.size - steps step steps).chunked(batchSize)) {
        scope.newSubManager().use { batch ->
            val (x, y) = byteWindows(corpus, ranges.toIntArray(), steps, batch)
            val result = model.forward(ParameterStore(batch, false), NDList(x), false).head()
            nll += logitsLoss(result, y).getFloat() * y.size()
            count += y.size()
        }
    }
    return exp(nll / count)
}
