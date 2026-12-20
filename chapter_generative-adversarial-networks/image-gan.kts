import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Activation
import ai.djl.nn.convolutional.Conv2d
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import java.util.Random
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

fun imageGanSetting(name: String, fallback: Int) =
    (System.getenv("D2L_GAN_$name")?.toInt() ?: fallback).also { require(it > 0) }

fun imageNoise(scope: NDManager, batch: Int, latent: Int, rng: Random): NDArray =
    scope.create(FloatArray(batch * latent) { rng.nextGaussian().toFloat() }, Shape(batch.toLong(), latent.toLong()))

fun imageAdam(rate: Float, beta1: Float, beta2: Float) =
    Optimizer.adam().optLearningRateTracker(Tracker.fixed(rate)).optBeta1(beta1).optBeta2(beta2).build()

fun updateImageParameters(parameters: List<NDArray>, optimizer: Optimizer) {
    for ((i, weight) in parameters.withIndex()) {
        val gradient = weight.gradient
        optimizer.update("p$i", weight, gradient)
        gradient.muli(0f)
    }
}

fun leaky(x: NDArray): NDArray = x.maximum(x.mul(0.2f))

interface ImageGenerator {
    val latent: Int
    val parameters: List<NDArray>
    val buffers: List<NDArray>
        get() = emptyList()
    fun generate(z: NDArray, training: Boolean = false, labels: IntArray? = null): NDArray
}

interface ImageCritic {
    val parameters: List<NDArray>
    fun score(x: NDArray, training: Boolean = false, labels: IntArray? = null): NDArray
    fun gradientNorm(x: NDArray, labels: IntArray? = null): NDArray
}

// Writing the transposed convolution in terms of Conv2d keeps the input and output channel
// layout identical across engines, and leaves the weight derivative in the gradient graph.
private fun transposeConv(x: NDArray, weight: NDArray, stride: Int, padding: Int): NDArray {
    fun insertZeros(a: NDArray): NDArray {
        val (n, c, h, w) = a.shape.shape.toList()
        val data = a.expandDims(4)
        return data.concat(a.manager.zeros(data.shape), 4).reshape(n, c, h, 2 * w).get(":, :, :, :${2 * w - 1}")
    }
    val expanded = if (stride == 1) x else insertZeros(insertZeros(x).swapAxes(2, 3)).swapAxes(2, 3)
    val pad = weight.shape[2] - 1 - padding
    val kernel = weight.swapAxes(0, 1).also { it.attach(x.manager) }.flip(2, 3)
    return Conv2d.conv2d(expanded, kernel, null, Shape(1, 1), Shape(pad, pad)).head()
}

class AdversarialConv(scope: NDManager, input: Int, output: Int, rng: Random) {
    val weight = scope.create(FloatArray(output * input * 9) { (rng.nextGaussian() * sqrt(2.0 / (9 * input * 1.04))).toFloat() },
        Shape(output.toLong(), input.toLong(), 3, 3)).apply { setRequiresGradient(true) }
    val bias = scope.zeros(Shape(output.toLong())).apply { setRequiresGradient(true) }
    val parameters = listOf(weight, bias)
    operator fun invoke(x: NDArray) = Conv2d.conv2d(x, weight, bias, Shape(1, 1), Shape(1, 1)).head()
    // Unit-stride convolution's input adjoint swaps channels and reverses the kernel.
    fun adjoint(g: NDArray): NDArray {
        val reversed = weight.transpose(1, 0, 2, 3).flip(2, 3)
        return Conv2d.conv2d(g, reversed, null, Shape(1, 1), Shape(1, 1)).head()
    }
}

class BilinearResample(scope: NDManager, input: Int, output: Int) {
    private val ratio = input.toDouble() / output
    private val radius = max(1.0, ratio)
    private val values = DoubleArray(output * input) {
        val center = (it / input + 0.5) * ratio - 0.5
        max(0.0, 1 - abs(it % input - center) / radius)
    }
    private val sums = DoubleArray(output) { row -> (0 until input).sumOf { values[row * input + it] } }
    private val map = scope.create(FloatArray(values.size) { (values[it] / sums[it / input]).toFloat() },
        Shape(output.toLong(), input.toLong()))
    private val transpose = map.transpose()
    private val reverse = scope.create(transpose.toFloatArray(), Shape(input.toLong(), output.toLong()))
    init { transpose.close() }
    operator fun invoke(x: NDArray) = x.matMul(reverse).swapAxes(2, 3).matMul(reverse).swapAxes(2, 3)
    fun adjoint(x: NDArray) = x.matMul(map).swapAxes(2, 3).matMul(map).swapAxes(2, 3)
}

fun imageStages(resolution: Int): Int {
    require(resolution >= 8 && (resolution and (resolution - 1)) == 0)
    return Integer.numberOfTrailingZeros(resolution) - 2
}

open class ResizeGenerator(scope: NDManager, override val latent: Int, resolution: Int, channels: Int, rng: Random,
    constantChannels: Int = 128, extraChannels: Int = 0) : ImageGenerator {
    private val constant = scope.create(FloatArray(constantChannels * 16) { rng.nextGaussian().toFloat() },
        Shape(1, constantChannels.toLong(), 4, 4)).apply { setRequiresGradient(true) }
    private val projected = Projection(scope, latent, 16 * latent, rng, true, sqrt(2.0 / (latent * 1.04)))
    private val mix = AdversarialConv(scope, constantChannels + latent + extraChannels, channels, rng)
    private val stages = List(imageStages(resolution)) { i ->
        AdversarialConv(scope, max(1, channels shr i), max(1, channels shr (i + 1)), rng)
    }
    private val resizes = List(stages.size) { BilinearResample(scope, 4 shl it, 8 shl it) }
    private val rgb = AdversarialConv(scope, max(1, channels shr stages.size), 3, rng)
    protected val baseParameters = listOf(constant) + projected.parameters + mix.parameters + stages.flatMap { it.parameters } + rgb.parameters
    override val parameters get() = baseParameters

    protected fun synthesize(z: NDArray, extra: NDArray? = null, modulate: ((Int, NDArray) -> NDArray)? = null): NDArray {
        val batch = z.shape[0]
        val noise = projected(z).reshape(batch, latent.toLong(), 4, 4)
        val maps = constant.broadcast(Shape(batch, constant.shape[1], 4, 4)).concat(noise, 1)
        var x = leaky(mix(if (extra == null) maps else maps.concat(extra, 1)))
        for ((i, conv) in stages.withIndex()) {
            val pre = conv(resizes[i](x))
            x = leaky(modulate?.invoke(i, pre) ?: pre)
        }
        return rgb(x)
    }
    override fun generate(z: NDArray, training: Boolean, labels: IntArray?) = synthesize(z)
}

open class ResizeCritic(scope: NDManager, resolution: Int, base: Int, rng: Random, private val pooled: Boolean = false) : ImageCritic {
    private val depth = imageStages(resolution)
    private val stages = List(depth) { i -> AdversarialConv(scope, if (i == 0) 3 else base shl (i - 1), base shl i, rng) }
    private val resize = List(depth) { i -> BilinearResample(scope, resolution shr i, resolution shr (i + 1)) }
    val featureWidth = base shl depth
    private val mix = AdversarialConv(scope, base shl (depth - 1), featureWidth, rng)
    private val headWidth = if (pooled) featureWidth else featureWidth * 16
    private val head = Projection(scope, headWidth, 1, rng, true, sqrt(2.0 / (headWidth * 1.04)))
    protected val baseParameters = stages.flatMap { it.parameters } + mix.parameters + head.parameters
    override val parameters get() = baseParameters
    private data class Trace(val features: NDArray, val pre: List<NDArray>)

    private fun trace(x: NDArray): Trace {
        var h = x
        val pre = mutableListOf<NDArray>()
        for ((i, conv) in stages.withIndex()) {
            val activation = conv(h)
            pre.add(activation)
            h = resize[i](leaky(activation))
        }
        val final = mix(h)
        pre.add(final)
        return Trace(leaky(final), pre)
    }

    protected open fun projection(features: NDArray, labels: IntArray?): NDArray? = null
    protected open fun projectionGradient(features: NDArray, labels: IntArray?): NDArray? = null

    override fun score(x: NDArray, training: Boolean, labels: IntArray?): NDArray {
        val features = trace(x).features
        val vector = if (pooled) features.sum(intArrayOf(2, 3)) else features.reshape(x.shape[0], -1)
        val logit = head(vector)
        return projection(features, labels)?.let { logit.add(it) } ?: logit
    }

    override fun gradientNorm(x: NDArray, labels: IntArray?): NDArray {
        val (features, pre) = trace(x)
        val batch = x.shape[0]
        fun gate(a: NDArray) = a.gt(0f).toType(DataType.FLOAT32, false).mul(0.8f).add(0.2f)
        val side = if (pooled) 1L else 4L
        val direct = head.weight.reshape(Shape(1, featureWidth.toLong(), side, side)).also { it.attach(x.manager) }
            .broadcast(Shape(batch, featureWidth.toLong(), 4, 4))
        val total = projectionGradient(features, labels)?.let { direct.add(it) } ?: direct
        var grad = mix.adjoint(total.mul(gate(pre.last())))
        for (i in stages.indices.reversed()) grad = stages[i].adjoint(resize[i].adjoint(grad).mul(gate(pre[i])))
        return grad.reshape(batch, -1).square().sum(intArrayOf(1))
    }
}

data class ImagePair(val real: NDArray, val labels: IntArray?)
data class GanPoint(val step: Int, val critic: Double, val generator: Double, val r1: Double, val r2: Double,
    val accuracy: Double, val rankWeight: Double)

fun criticLoss(real: NDArray, fake: NDArray, pairing: Boolean): NDArray =
    if (pairing) Activation.softPlus(fake.sub(real)).mean()
    else Activation.softPlus(real.neg()).mean().add(Activation.softPlus(fake).mean())

fun generatorLoss(real: NDArray, fake: NDArray, pairing: Boolean): NDArray =
    Activation.softPlus(if (pairing) real.sub(fake) else fake.neg()).mean()

class ImageEMA(private val average: ImageGenerator, current: ImageGenerator, halfLife: Double) {
    private val retain = Math.pow(0.5, 1 / halfLife).toFloat()
    init {
        require(average.parameters.size == current.parameters.size && average.buffers.size == current.buffers.size)
        current.parameters.zip(average.parameters).forEach { (from, to) -> from.copyTo(to) }
        current.buffers.zip(average.buffers).forEach { (from, to) -> from.copyTo(to) }
    }
    fun update(current: ImageGenerator) {
        for ((from, to) in current.parameters.zip(average.parameters)) {
            to.manager.newSubManager().use { scratch ->
                val weight = from.mul(1 - retain).also { it.attach(scratch) }
                to.muli(retain).addi(weight)
            }
        }
        current.buffers.zip(average.buffers).forEach { (from, to) -> from.copyTo(to) }
    }
}

fun trainAdversarialImages(scope: NDManager, generator: ImageGenerator, critic: ImageCritic, average: ImageGenerator,
    realBatch: (NDManager, Random, Int) -> ImagePair, evalBatch: (NDManager, Random, Int) -> ImagePair,
    pairing: Boolean, gamma: Float, steps: Int, batchSize: Int, logEvery: Int, seed: Long = 1): List<GanPoint> {
    val rng = Random(seed)
    val optG = imageAdam(0.0002f, 0f, 0.99f)
    val optD = imageAdam(0.0002f, 0f, 0.99f)
    val ema = ImageEMA(average, generator, 500.0)
    fun NDArray.scalar() = toFloatArray().single().toDouble()
    val log = mutableListOf<GanPoint>()
    for (i in 1..steps) {
        scope.newSubManager().use { scratch ->
            val (real, labels) = realBatch(scratch, rng, batchSize)
            val fake = generator.generate(imageNoise(scratch, batchSize, generator.latent, rng), labels = labels)
            val (dLoss, r1, r2) = scratch.engine.newGradientCollector().use { tape ->
                val loss = criticLoss(critic.score(real, true, labels), critic.score(fake, true, labels), pairing)
                val g1 = critic.gradientNorm(real, labels).mean()
                val g2 = critic.gradientNorm(fake, labels).mean()
                tape.backward(if (gamma == 0f) loss else loss.add(g1.add(g2).mul(gamma / 2)))
                Triple(loss.scalar(), g1.scalar(), g2.scalar())
            }
            updateImageParameters(critic.parameters, optD)
            val (nextReal, nextLabels) = realBatch(scratch, rng, batchSize)
            val realScores = critic.score(nextReal, labels = nextLabels)
            val gLoss = scratch.engine.newGradientCollector().use { tape ->
                val nextFake = generator.generate(imageNoise(scratch, batchSize, generator.latent, rng), true, nextLabels)
                val loss = generatorLoss(realScores, critic.score(nextFake, true, nextLabels), pairing)
                tape.backward(loss)
                loss.scalar()
            }
            updateImageParameters(generator.parameters, optG)
            critic.parameters.forEach { it.gradient.muli(0f) }
            ema.update(generator)
            if (i % logEvery == 0 || i == steps) {
                val n = imageGanSetting("EVAL_BATCH", 256)
                val (x, y) = evalBatch(scratch, rng, n)
                val generated = generator.generate(imageNoise(scratch, n, generator.latent, rng), labels = y)
                val difference = critic.score(generated, labels = y).sub(critic.score(x, labels = y))
                val accuracy = difference.lt(0f).toType(DataType.FLOAT32, false).mean().scalar()
                val rankWeight = Activation.sigmoid(difference).mean().scalar()
                check(listOf(dLoss, gLoss, r1, r2, accuracy).all(Double::isFinite))
                log.add(GanPoint(i, dLoss, gLoss, r1, r2, accuracy, rankWeight))
            }
        }
    }
    return log
}

private class DcUpStage(scope: NDManager, input: Int, output: Int, rng: Random, first: Boolean, final: Boolean) {
    private val stride = if (first) 1 else 2
    private val padding = if (first) 0 else 1
    private val weight = scope.create(FloatArray(input * output * 16) { (0.02 * rng.nextGaussian()).toFloat() },
        Shape(input.toLong(), output.toLong(), 4, 4)).apply { setRequiresGradient(true) }
    private val norm = if (final) null else ai.djl.nn.norm.BatchNorm.builder().build().also {
        it.initialize(scope, DataType.FLOAT32, Shape(1, output.toLong(), 4, 4))
        initializeDcgan(it, rng.nextLong())
    }
    private val store = ai.djl.training.ParameterStore(scope, false)
    val parameters = listOf(weight) + (norm?.parameters?.values()?.filter { it.requiresGradient() }?.map { it.array } ?: emptyList())
    val buffers = norm?.parameters?.values()?.filterNot { it.requiresGradient() }?.map { it.array } ?: emptyList()

    fun forward(x: NDArray, training: Boolean): NDArray {
        val result = transposeConv(x, weight, stride, padding)
        return if (norm == null) result.tanh()
            else Activation.relu(norm.forward(store, ai.djl.ndarray.NDList(result), training).head())
    }
}

class DcgGenerator(scope: NDManager, override val latent: Int, resolution: Int, base: Int, seed: Long) : ImageGenerator {
    private val rng = Random(seed)
    private val depth = imageStages(resolution)
    private val channels = listOf(latent) + List(depth) { base shl (depth - it - 1) } + 3
    private val stages = channels.zipWithNext().mapIndexed { i, (input, output) ->
        DcUpStage(scope, input, output, rng, first = i == 0, final = i == depth)
    }
    override val parameters = stages.flatMap { it.parameters }
    override val buffers = stages.flatMap { it.buffers }
    override fun generate(z: NDArray, training: Boolean, labels: IntArray?): NDArray =
        stages.fold(z.reshape(z.shape[0], latent.toLong(), 1, 1)) { h, stage -> stage.forward(h, training) }
}

class DcgCritic(scope: NDManager, resolution: Int, base: Int, seed: Long) : ImageCritic {
    private val block = ai.djl.nn.SequentialBlock()
    private val store = ai.djl.training.ParameterStore(scope, false)
    init {
        for (i in 0 until imageStages(resolution)) {
            block.add(Conv2d.builder().setFilters(base shl i).setKernelShape(Shape(4, 4))
                .optStride(Shape(2, 2)).optPadding(Shape(1, 1)).optBias(false).build())
            if (i != 0) block.add(ai.djl.nn.norm.BatchNorm.builder().build())
            block.add(ai.djl.nn.LambdaBlock { tensors -> ai.djl.ndarray.NDList(leaky(tensors.head())) })
        }
        block.add(Conv2d.builder().setFilters(1).setKernelShape(Shape(4, 4)).optBias(false).build())
        block.initialize(scope, DataType.FLOAT32, Shape(1, 3, resolution.toLong(), resolution.toLong()))
        initializeDcgan(block, seed)
    }
    override val parameters = block.parameters.values().filter { it.requiresGradient() }.map { it.array }
    override fun score(x: NDArray, training: Boolean, labels: IntArray?) =
        block.forward(store, ai.djl.ndarray.NDList(x), training).head().reshape(x.shape[0], 1)
    override fun gradientNorm(x: NDArray, labels: IntArray?): NDArray = error("DCGAN baseline uses only the logistic loss")
}

private fun initializeDcgan(block: ai.djl.nn.Block, seed: Long) {
    val rng = Random(seed)
    for (parameter in block.parameters.values()) {
        if (parameter.name == "weight" || parameter.name == "gamma") {
            val mean = if (parameter.name == "gamma") 1f else 0f
            parameter.array.set(FloatArray(parameter.array.size().toInt()) { mean + (0.02 * rng.nextGaussian()).toFloat() })
        }
    }
}
