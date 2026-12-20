import ai.djl.basicdataset.cv.classification.FashionMnist
import jp.live.ugai.d2j.util.StopWatch
import jp.live.ugai.d2j.resnetBlock
import kotlin.math.cos
import kotlin.random.Random
import org.apache.commons.math3.distribution.BetaDistribution

fun conv(filters: Int, kernel: Long, stride: Long = 1, pad: Long = 0, groups: Int = 1, bias: Boolean = true): Conv2d =
    Conv2d.builder().setFilters(filters).setKernelShape(Shape(kernel, kernel))
        .optStride(Shape(stride, stride)).optPadding(Shape(pad, pad)).optGroups(groups).optBias(bias).build()

fun maxPool(kernel: Long, stride: Long, pad: Long = 0): Block =
    Pool.maxPool2dBlock(Shape(kernel, kernel), Shape(stride, stride), Shape(pad, pad))

fun compactResNet(base: Int, largeStem: Boolean = true): Block = SequentialBlock().apply {
    add(conv(base, if (largeStem) 7 else 3, 2, if (largeStem) 3 else 1, bias = false))
    add(BatchNorm.builder().build()).add(Activation::relu)
    if (largeStem) add(maxPool(3, 2, 1))
    for (stage in 0..3) add(resnetBlock(base shl stage, 2, stage == 0))
    add(Pool.globalAvgPool2dBlock()).add(Blocks.batchFlattenBlock()).add(Linear.builder().setUnits(10).build())
    setInitializer(XavierInitializer(XavierInitializer.RandomType.GAUSSIAN, XavierInitializer.FactorType.IN, 2f), Parameter.Type.WEIGHT)
}

fun fashionDataset(usage: Dataset.Usage, resolution: Int, batchSize: Int, limit: Long): FashionMnist =
    FashionMnist.builder().optUsage(usage).setSampling(batchSize, usage == Dataset.Usage.TRAIN)
        .optLimit(limit).optPipeline(Pipeline(Resize(resolution, resolution), ToTensor()))
        .build().also { it.prepare() }

fun smoothLabels(labels: NDArray, classes: Int, epsilon: Float): NDArray =
    labels.toType(DataType.INT64, false).reshape(-1).oneHot(classes).mul(1f - epsilon).add(epsilon / classes)

fun softCrossEntropy(logits: NDArray, targets: NDArray): NDArray =
    logits.logSoftmax(-1).mul(targets).sum(intArrayOf(-1)).neg().mean()

fun dropPath(input: NDArray, probability: Float, training: Boolean): NDArray {
    if (!training || probability == 0f) return input
    val axes = LongArray(input.shape.dimension()) { if (it == 0) input.shape[0] else 1 }
    val keep = input.manager.randomUniform(0f, 1f, Shape(*axes)).gt(probability).toType(input.dataType, false)
    return input.mul(keep).div(1f - probability)
}

fun cosineWarmup(rate: Float, steps: Int, warmup: Int = steps / 10): Tracker = Tracker { index ->
    val step = index.coerceIn(0, steps)
    if (step < warmup) rate * (step + 1) / warmup
    else (rate * (1 + cos(Math.PI * (step - warmup) / (steps - warmup))) / 2).toFloat()
}

data class FashionResult(val parameters: Long, val accuracy: List<Double>, val milliseconds: Double)

fun fitFashion(
    make: () -> Block, resolution: Int, epochs: Int, rate: Float, device: Device,
    modern: Boolean = false, batchSize: Int = 128, trainLimit: Long = Long.MAX_VALUE, emaDecay: Float? = null,
    classicSchedule: Boolean = false, measureLatency: Boolean = false
): FashionResult = NDManager.newBaseManager(device).use { manager ->
    require(epochs > 0 && trainLimit > 0)
    val limit = java.lang.Long.getLong("DATASET_LIMIT", Long.MAX_VALUE)
    val smoke = limit < Long.MAX_VALUE
    val size = if (smoke) minOf(16, batchSize) else batchSize
    val train = fashionDataset(Dataset.Usage.TRAIN, resolution, size, minOf(limit, trainLimit))
    val test = fashionDataset(Dataset.Usage.TEST, resolution, size, limit)
    val steps = (((train.size() + size - 1) / size) * epochs).toInt()
    val tracker = if (classicSchedule) Tracker { step ->
        val warmup = (steps / 10).coerceAtLeast(1)
        val factor = when { step >= steps * 0.85 -> 0.01f; step >= steps * 0.60 -> 0.1f; else -> 1f }
        rate * minOf((step + 1f) / warmup, 1f) * factor
    } else cosineWarmup(rate, steps.coerceAtLeast(1))
    val optimizer = if (modern) Optimizer.adamW().optLearningRateTracker(tracker).optWeightDecays(0.05f).build()
        else Optimizer.sgd().setLearningRateTracker(tracker)
            .optMomentum(if (classicSchedule) 0.9f else 0f).optWeightDecays(if (classicSchedule) 0.001f else 0f).build()
    val model = make()
    model.initialize(manager, DataType.FLOAT32, Shape(1, 1, resolution.toLong(), resolution.toLong()))
    val beta = BetaDistribution(0.2, 0.2).apply { reseedRandomGenerator(17L) }
    val rng = Random(17)
    val trainable = model.parameters.filter { it.value.requiresGradient() }
    val average = if (emaDecay != null) trainable.associate { it.key to it.value.array.duplicate() } else emptyMap()

    fun accuracy(): Double {
        var correct = 0L
        var count = 0L
        for (batch in test.getData(manager)) batch.use {
            val store = ParameterStore(batch.manager, false)
            val logits = model.forward(store, batch.data, false).head()
            val labels = batch.labels.head().toType(DataType.INT64, false).reshape(-1)
            correct += logits.argMax(1).eq(labels).sum().getLong()
            count += labels.size()
        }
        return correct.toDouble() / count
    }
    val history = (1..epochs).map { epoch ->
        for (batch in train.getData(manager)) batch.use {
            val scope = batch.manager
            val source = batch.data.head()
            val labels = batch.labels.head().toType(DataType.INT64, false).reshape(-1)
            val prepared = smoothLabels(labels, 10, if (modern) 0.1f else 0f)
            val x: NDArray
            val y: NDArray
            if (modern) {
                val indices = scope.create((0 until labels.size().toInt()).shuffled(rng).map(Int::toLong).toLongArray())
                val xIndex = indices.reshape(-1, 1, 1, 1).broadcast(source.shape)
                val yIndex = indices.expandDims(1).broadcast(prepared.shape)
                val mix = beta.sample().toFloat()
                x = source.mul(mix).add(source.gather(xIndex, 0).mul(1f - mix))
                y = prepared.mul(mix).add(prepared.gather(yIndex, 0).mul(1f - mix))
            } else {
                x = source
                y = prepared
            }
            scope.engine.newGradientCollector().use { collector ->
                val scores = model.forward(ParameterStore(scope, false), NDList(x), true).head()
                collector.backward(softCrossEntropy(scores, y))
            }
            for (entry in trainable) {
                val param = entry.value.array
                param.gradient.use { gradient ->
                    optimizer.update(entry.key, param, gradient)
                    gradient.muli(0f)
                }
                if (emaDecay != null) {
                    param.mul(1f - emaDecay).use { contribution ->
                        average.getValue(entry.key).muli(emaDecay).addi(contribution)
                    }
                }
            }
        }
        val score = if (emaDecay == null) accuracy() else manager.newSubManager().use { saved ->
            val live = trainable.associate { it.key to it.value.array.duplicate().also { array -> array.attach(saved) } }
            try {
                for (entry in trainable) average.getValue(entry.key).copyTo(entry.value.array)
                accuracy()
            } finally {
                for (entry in trainable) live.getValue(entry.key).copyTo(entry.value.array)
            }
        }
        check(score in 0.0..1.0)
        println("Epoch $epoch validation accuracy %.3f".format(score))
        score
    }
    var seconds = Double.NaN
    if (measureLatency) {
        val timer = StopWatch()
        val sample = manager.zeros(Shape((if (smoke) size else 128).toLong(), 1, resolution.toLong(), resolution.toLong()))
        repeat(if (smoke) 3 else 51) { iteration ->
            manager.newSubManager().use { sub ->
                timer.start()
                val x = sample.duplicate().also { it.attach(sub) }
                model.forward(ParameterStore(sub, false), NDList(x), false).head().getFloat(0, 0)
                val elapsed = timer.stop()
                if (iteration > 0) seconds = (if (seconds.isNaN()) 0.0 else seconds) + elapsed
            }
        }
        seconds /= if (smoke) 2 else 50
    }
    FashionResult(trainable.sumOf { it.value.array.size() }, history, seconds * 1000)
}
