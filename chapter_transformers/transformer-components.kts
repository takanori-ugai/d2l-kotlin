import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Activation
import ai.djl.nn.norm.Dropout
import ai.djl.training.ParameterStore
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import java.util.Random
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.roundToInt
import kotlin.math.sqrt

class Projection(scope: NDManager, val input: Int, val output: Int, rng: Random, bias: Boolean, std: Double? = null) {
    private val bound = sqrt(6.0 / (input + output))
    val weight = scope.create(FloatArray(input * output) {
        (if (std == null) (2 * rng.nextDouble() - 1) * bound else std * rng.nextGaussian()).toFloat()
    }, Shape(input.toLong(), output.toLong())).apply { setRequiresGradient(true) }
    val offset = if (bias) scope.zeros(Shape(output.toLong())).apply { setRequiresGradient(true) } else null
    val parameters = listOfNotNull(weight, offset)
    operator fun invoke(x: NDArray): NDArray {
        val projected = x.matMul(weight)
        return offset?.let { projected.add(it) } ?: projected
    }
}

fun rmsNorm(x: NDArray, axis: Int = x.shape.dimension() - 1): NDArray =
    x.div(x.square().mean(intArrayOf(axis), true).add(1e-5f).sqrt())

fun layerNorm(x: NDArray): NDArray {
    val axis = intArrayOf(x.shape.dimension() - 1)
    val centered = x.sub(x.mean(axis, true))
    return centered.div(centered.square().mean(axis, true).add(1e-5f).sqrt())
}

class StreamNorm(scope: NDManager, width: Int, private val rms: Boolean) {
    private val weight = scope.ones(Shape(width.toLong())).apply { setRequiresGradient(true) }
    private val bias = if (rms) null else scope.zeros(Shape(width.toLong())).apply { setRequiresGradient(true) }
    val parameters = listOfNotNull(weight, bias)
    operator fun invoke(x: NDArray): NDArray {
        val normalized = (if (rms) rmsNorm(x) else layerNorm(x)).mul(weight)
        return bias?.let { normalized.add(it) } ?: normalized
    }
}

class TransformerDropout(scope: NDManager, rate: Float) {
    private val layer = Dropout.builder().optRate(rate).build()
    private val store = ParameterStore(scope, false)
    init { layer.initialize(scope, DataType.FLOAT32, Shape(1, 1, 1)) }
    fun forward(x: NDArray, training: Boolean) = if (!training) x else layer.forward(store, NDList(x), true).head()
}

class TransformerAttention(scope: NDManager, width: Int, private val heads: Int, rng: Random,
    bias: Boolean = false, dropout: Float = 0f, std: Double? = null) {
    private val headWidth = width / heads
    init { require(width % heads == 0) }
    val query = Projection(scope, width, width, rng, bias, std)
    val key = Projection(scope, width, width, rng, bias, std)
    val value = Projection(scope, width, width, rng, bias, std)
    val output = Projection(scope, width, width, rng, bias, std)
    private val drop = TransformerDropout(scope, dropout)
    val parameters = listOf(query, key, value, output).flatMap(Projection::parameters)

    fun split(x: NDArray) = x.reshape(Shape(x.shape[0], x.shape[1], heads.toLong(), headWidth.toLong())).swapAxes(1, 2)
    fun merge(x: NDArray) = x.swapAxes(1, 2).reshape(Shape(x.shape[0], x.shape[2], (heads * headWidth).toLong()))

    fun forward(q: NDArray, k: NDArray, v: NDArray, mask: NDArray? = null, training: Boolean = false,
        rotate: ((NDArray) -> NDArray)? = null): NDArray {
        val queries = split(query(q)).let { rotate?.invoke(it) ?: it }
        val keys = split(key(k)).let { rotate?.invoke(it) ?: it }
        val raw = queries.matMul(keys.swapAxes(2, 3)).div(sqrt(headWidth.toDouble()))
        val scores = mask?.let { raw.add(it) } ?: raw
        return output(merge(drop.forward(scores.softmax(3), training).matMul(split(value(v)))))
    }
}

interface TransformerMlp {
    val parameters: List<NDArray>
    fun forward(x: NDArray, training: Boolean): NDArray
}

class TransformerFeedForward(scope: NDManager, width: Int, rng: Random, private val swiglu: Boolean,
    bias: Boolean = false, std: Double? = null, outputStd: Double? = std,
    private val approximateGelu: Boolean = false) : TransformerMlp {
    private val intermediate = if (swiglu) (8 * width / 3.0).roundToInt() else 4 * width
    val up = Projection(scope, width, intermediate, rng, bias, std)
    val down = Projection(scope, intermediate, width, rng, bias, outputStd)
    private val gate = if (swiglu) Projection(scope, width, intermediate, rng, bias, std) else null
    override val parameters = up.parameters + down.parameters + (gate?.parameters ?: emptyList())

    operator fun invoke(x: NDArray) = forward(x, false)
    override fun forward(x: NDArray, training: Boolean): NDArray {
        val a = up(x)
        val g = gate?.invoke(x)
        val activation = when {
            g != null -> Activation.sigmoid(g).mul(g).mul(a)
            approximateGelu -> a.mul(0.5f).mul(a.add(a.pow(3).mul(0.044715)).mul(sqrt(2 / PI)).tanh().add(1f))
            else -> Activation.gelu(a)
        }
        return down(activation)
    }
}

class TransformerBlock(scope: NDManager, width: Int, heads: Int, rng: Random,
    rms: Boolean = true, swiglu: Boolean = true, private val preNorm: Boolean = true,
    bias: Boolean = false, dropout: Float = 0f, std: Double? = null,
    attentionFactory: (() -> TransformerAttention)? = null,
    feedForwardFactory: (() -> TransformerMlp)? = null) {
    val attention = attentionFactory?.invoke() ?: TransformerAttention(scope, width, heads, rng, bias, dropout, std)
    val feedForward = feedForwardFactory?.invoke() ?: TransformerFeedForward(scope, width, rng, swiglu, bias, std)
    private val firstNorm = StreamNorm(scope, width, rms)
    private val secondNorm = StreamNorm(scope, width, rms)
    private val drop = TransformerDropout(scope, dropout)
    val parameters = attention.parameters + feedForward.parameters + firstNorm.parameters + secondNorm.parameters

    fun forward(x: NDArray, mask: NDArray? = null, training: Boolean = false, rotate: ((NDArray) -> NDArray)? = null): NDArray {
        val qkv = if (preNorm) firstNorm(x) else x
        val stream = x.add(drop.forward(attention.forward(qkv, qkv, qkv, mask, training, rotate), training))
        if (preNorm) return stream.add(drop.forward(feedForward.forward(secondNorm(stream), training), training))
        val normalized = firstNorm(stream)
        return secondNorm(normalized.add(drop.forward(feedForward.forward(normalized, training), training)))
    }
}

class LanguageOptimizer(parameters: List<NDArray>, embeddings: List<NDArray>, peak: Float, steps: Int,
    warmup: Int, weightDecay: Float = 0.1f, private val maxNorm: Double = 1.0) {
    private val trainable = parameters.withIndex().filter { it.value.hasGradient() }
    private val schedule = Tracker { step ->
        if (warmup > 0 && step < warmup) peak * (step + 1) / warmup
        else (peak * (1 + cos(PI * ((step - warmup).toDouble() / maxOf(1, steps - warmup)).coerceIn(0.0, 1.0))) / 2).toFloat()
    }
    private val regular = Optimizer.adamW().optWeightDecays(weightDecay).optLearningRateTracker(schedule).build()
    private val noDecay = Optimizer.adamW().optWeightDecays(0f).optLearningRateTracker(schedule).build()
    private val exclude = embeddings.toList()
    fun step() {
        val norm = sqrt(trainable.sumOf { (_, w) ->
            w.manager.newSubManager().use { scope ->
                val g = w.gradient
                scope.tempAttachAll(g)
                g.square().sum().toFloatArray().single().toDouble()
            }
        })
        for ((i, w) in trainable) {
            val g = w.gradient
            if (norm > maxNorm) g.muli((maxNorm / norm).toFloat())
            val optimizer = if (w.shape.dimension() >= 2 && exclude.none { it === w }) regular else noDecay
            optimizer.update("p$i", w, g)
            g.muli(0f)
        }
    }
}
