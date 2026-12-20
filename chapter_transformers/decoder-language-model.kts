import ai.djl.modality.nlp.DefaultVocabulary
import ai.djl.modality.nlp.embedding.TrainableWordEmbedding
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import java.util.Random
import kotlin.math.cos
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

fun causalBias(scope: NDManager, queryLength: Int, keyLength: Int = queryLength, offset: Int = 0): NDArray =
    scope.create(FloatArray(queryLength * keyLength) { index ->
        if (index % keyLength > index / keyLength + offset) -1e9f else 0f
    }, Shape(1, 1, queryLength.toLong(), keyLength.toLong()))

class TokenTable(scope: NDManager, size: Int, width: Int, rng: Random) {
    private val embedding = TrainableWordEmbedding.builder().optNumEmbeddings(size).setEmbeddingSize(width)
        .setVocabulary(DefaultVocabulary(List(size) { it.toString() })).build()
    private val store = ParameterStore(scope, false)
    init {
        embedding.initialize(scope, DataType.FLOAT32, Shape(1, 1))
        embedding.parameters.values().single().array.set(FloatArray(size * width) { (0.02 * rng.nextGaussian()).toFloat() })
    }
    val weight: NDArray get() = embedding.parameters.values().single().array
    operator fun invoke(ids: NDArray, training: Boolean = false) =
        embedding.forward(store, NDList(ids), training).head()
}

class RotaryTables(scope: NDManager, length: Int, width: Int, offset: Int = 0) {
    init { require(width % 2 == 0) }
    private val half = width / 2
    private val shape = Shape(1, 1, length.toLong(), half.toLong())
    private val angles = DoubleArray(length * half) { index ->
        (offset + index / half) * 10000.0.pow(-2.0 * (index % half) / width)
    }
    private val cosine = scope.create(FloatArray(angles.size) { cos(angles[it]).toFloat() }, shape)
    private val sine = scope.create(FloatArray(angles.size) { sin(angles[it]).toFloat() }, shape)

    fun rotate(x: NDArray): NDArray {
        val pair = x.reshape(Shape(x.shape[0], x.shape[1], x.shape[2], half.toLong(), 2))
        val even = pair.get("..., 0")
        val odd = pair.get("..., 1")
        val a = even.mul(cosine).sub(odd.mul(sine))
        val b = even.mul(sine).add(odd.mul(cosine))
        return a.expandDims(4).concat(b.expandDims(4), 4).reshape(x.shape)
    }
}

data class Qkv(val q: NDArray, val k: NDArray, val v: NDArray)
class CausalAttention(scope: NDManager, val width: Int, val heads: Int, val kvHeads: Int, rng: Random,
    bias: Boolean, outputStd: Double) {
    init { require(width % heads == 0 && heads % kvHeads == 0) }
    val headWidth = width / heads
    private val kvWidth = kvHeads * headWidth
    val fused = Projection(scope, width, width + 2 * kvWidth, rng, bias, 0.02)
    val output = Projection(scope, width, width, rng, bias, outputStd)
    val parameters = fused.parameters + output.parameters

    fun qkv(x: NDArray, tables: RotaryTables?): Qkv {
        val merged = fused(x)
        fun slice(start: Int, end: Int, count: Int) = merged.get(":, :, $start:$end")
            .reshape(Shape(x.shape[0], x.shape[1], count.toLong(), headWidth.toLong())).swapAxes(1, 2)
        val q = slice(0, width, heads)
        val k = slice(width, width + kvWidth, kvHeads)
        val v = slice(width + kvWidth, width + 2 * kvWidth, kvHeads)
        return Qkv(tables?.rotate(q) ?: q, tables?.rotate(k) ?: k, v)
    }
    fun attend(q: NDArray, k: NDArray, v: NDArray, mask: NDArray?): NDArray {
        val repeats = heads / kvHeads
        fun expand(x: NDArray) = if (repeats == 1) x else x.repeat(1, repeats.toLong())
        val logits = q.matMul(expand(k).swapAxes(2, 3)).div(sqrt(headWidth.toDouble()))
        val scores = mask?.let { logits.add(it) } ?: logits
        val merged = scores.softmax(3).matMul(expand(v)).swapAxes(1, 2)
        return output(merged.reshape(Shape(q.shape[0], q.shape[2], width.toLong())))
    }
}

class DecoderLayer(scope: NDManager, width: Int, heads: Int, kvHeads: Int, rng: Random, depth: Int,
    rms: Boolean, swiglu: Boolean, val preNorm: Boolean, bias: Boolean, dropout: Float, custom: TransformerMlp?) {
    val norm1 = StreamNorm(scope, width, rms)
    val norm2 = StreamNorm(scope, width, rms)
    val attention = CausalAttention(scope, width, heads, kvHeads, rng, bias, 0.02 / sqrt(2.0 * depth))
    val mlp = custom ?: TransformerFeedForward(scope, width, rng, swiglu, bias, 0.02, 0.02 / sqrt(2.0 * depth), approximateGelu = true)
    private val drop = TransformerDropout(scope, dropout)
    val parameters = norm1.parameters + norm2.parameters + attention.parameters + mlp.parameters

    fun forward(x: NDArray, mask: NDArray, tables: RotaryTables?, training: Boolean): NDArray {
        val input = if (preNorm) norm1(x) else x
        val (q, k, v) = attention.qkv(input, tables)
        return residual(x, attention.attend(q, k, v, mask), training)
    }
    fun residual(x: NDArray, attended: NDArray, training: Boolean): NDArray {
        val stream = x.add(drop.forward(attended, training))
        if (preNorm) return stream.add(drop.forward(mlp.forward(norm2(stream), training), training))
        val normalized = norm1(stream)
        return norm2(normalized.add(drop.forward(mlp.forward(normalized, training), training)))
    }
}

class ByteGPT(scope: NDManager, val vocabulary: Int = 256, val width: Int = 256, val heads: Int = 8,
    depth: Int = 6, val maxLength: Int = 1024, val rotary: Boolean = true, rms: Boolean = true,
    swiglu: Boolean = true, preNorm: Boolean = true, bias: Boolean = false, dropout: Float = 0f,
    val kvHeads: Int = heads, seed: Long = 0, mlpFactory: ((Random) -> TransformerMlp)? = null) {
    private val rng = Random(seed)
    val tokens = TokenTable(scope, vocabulary, width, rng)
    val positions = if (rotary) null else TokenTable(scope, maxLength, width, rng)
    val blocks = List(depth) {
        DecoderLayer(scope, width, heads, kvHeads, rng, depth, rms, swiglu, preNorm, bias, dropout, mlpFactory?.invoke(rng))
    }
    val norm = StreamNorm(scope, width, rms)
    val embeddings = listOfNotNull(tokens.weight, positions?.weight)
    val parameters = embeddings + blocks.flatMap(DecoderLayer::parameters) + norm.parameters

    fun embedding(ids: NDArray, training: Boolean = false, offset: Int = 0): NDArray {
        val length = ids.shape[1].toInt()
        require(length + offset <= maxLength)
        val base = tokens(ids, training)
        val p = positions ?: return base
        return base.add(p(ids.manager.create(IntArray(length) { offset + it }).reshape(1, length.toLong()), training))
    }
    fun logits(stream: NDArray) = norm(stream).matMul(tokens.weight.transpose().also { it.attach(stream.manager) })
    fun forward(ids: NDArray, training: Boolean = false, lastOnly: Boolean = false): NDArray {
        val length = ids.shape[1].toInt()
        val scope = ids.manager
        val mask = causalBias(scope, length)
        val tables = if (rotary) RotaryTables(scope, length, width / heads) else null
        var stream = embedding(ids, training).also { it.attach(scope) }
        for (block in blocks) {
            if (training) {
                stream = block.forward(stream, mask, tables, true)
            } else {
                val input = stream
                stream = scope.newSubManager().use { layer ->
                    layer.tempAttachAll(input)
                    layer.ret(block.forward(input, mask, tables, false))
                }
                input.close()
            }
        }
        return logits(if (lastOnly) stream.get(":, ${length - 1}, :") else stream)
    }
}

fun tokenLosses(logits: NDArray, labels: NDArray, vocabulary: Int): NDArray =
    logits.logSoftmax(logits.shape.dimension() - 1).mul(labels.oneHot(vocabulary))
        .sum(intArrayOf(logits.shape.dimension() - 1)).neg()

fun trainByteSteps(scope: NDManager, model: ByteGPT, data: WikiBytes, optimizer: LanguageOptimizer, steps: Int,
    rng: Random, auxiliary: (() -> NDArray?)? = null, afterStep: (() -> Unit)? = null): List<Double> = List(steps) {
    scope.newSubManager().use { batch ->
        val (inputs, targets) = data.training(batch, rng)
        val value = batch.engine.newGradientCollector().use { tape ->
            val loss = tokenLosses(model.forward(inputs, true), targets, model.vocabulary).mean()
            val extra = auxiliary?.invoke()
            tape.backward(extra?.let { loss.add(it) } ?: loss)
            loss.toFloatArray().single().toDouble()
        }
        optimizer.step()
        afterStep?.invoke()
        check(value.isFinite()) { "Non-finite training loss" }
        value
    }
}

fun byteValidation(scope: NDManager, data: WikiBytes, vocabulary: Int,
    forward: (NDArray) -> NDArray): DoubleArray {
    val totals = DoubleArray(data.length)
    var count = 0
    for (starts in data.validationStarts()) scope.newSubManager().use { batch ->
        val (inputs, targets) = data.windows(batch, data.validation, starts.toIntArray())
        val position = tokenLosses(forward(inputs), targets, vocabulary).sum(intArrayOf(0)).toFloatArray()
        for (i in totals.indices) totals[i] += position[i].toDouble()
        count += starts.size
    }
    return DoubleArray(totals.size) { totals[it] / count }
}
