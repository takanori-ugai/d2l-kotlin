import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Activation
import ai.djl.nn.SequentialBlock
import ai.djl.nn.convolutional.Conv2d
import ai.djl.nn.norm.BatchNorm
import ai.djl.nn.pooling.Pool
import ai.djl.training.ParameterStore
import jp.live.ugai.d2j.Residual
import java.util.Random

class PatchEmbedding(scope: NDManager, size: Int, patch: Int, width: Int, channels: Int) {
    init { require(size % patch == 0) { "Patches must tile the image" } }
    val count = (size / patch) * (size / patch)
    private val convolution = Conv2d.builder().setFilters(width).setKernelShape(Shape(patch.toLong(), patch.toLong()))
        .optStride(Shape(patch.toLong(), patch.toLong())).build()
    private val store = ParameterStore(scope, false)
    init { convolution.initialize(scope, DataType.FLOAT32, Shape(1, channels.toLong(), size.toLong(), size.toLong())) }
    val parameters = convolution.parameters.values().filter { it.requiresGradient() }.map { it.array }
    fun forward(x: NDArray, training: Boolean = false): NDArray {
        val patches = convolution.forward(store, NDList(x), training).head()
        return patches.reshape(Shape(patches.shape[0], patches.shape[1], count.toLong())).swapAxes(1, 2)
    }
}

interface VisionClassifier {
    val parameters: List<NDArray>
    val exemptFromDecay: List<NDArray>
    fun forward(x: NDArray, training: Boolean): NDArray
}

class VisionMlp(scope: NDManager, width: Int, intermediate: Int, dropout: Float, rng: Random) : TransformerMlp {
    private val up = Projection(scope, width, intermediate, rng, true)
    private val down = Projection(scope, intermediate, width, rng, true)
    private val drop = TransformerDropout(scope, dropout)
    override val parameters = up.parameters + down.parameters
    override fun forward(x: NDArray, training: Boolean) = down(drop.forward(Activation.gelu(up(x)), training))
}

class VisionTransformer(scope: NDManager, size: Int, patch: Int, width: Int, intermediate: Int, heads: Int,
    depth: Int, seed: Long, embeddingDrop: Float = 0.1f, blockDrop: Float = 0.1f) : VisionClassifier {
    private val rng = Random(seed)
    private val patchEmbedding = PatchEmbedding(scope, size, patch, width, 1)
    private val cls = scope.zeros(Shape(1, 1, width.toLong())).apply { setRequiresGradient(true) }
    val positions = scope.create(FloatArray((1 + patchEmbedding.count) * width) { (0.02 * rng.nextGaussian()).toFloat() },
        Shape(1, patchEmbedding.count + 1L, width.toLong())).apply { setRequiresGradient(true) }
    private val drop = TransformerDropout(scope, embeddingDrop)
    private val blocks = List(depth) {
        TransformerBlock(scope, width, heads, rng, rms = false, dropout = blockDrop,
            feedForwardFactory = { VisionMlp(scope, width, intermediate, blockDrop, rng) })
    }
    private val norm = StreamNorm(scope, width, false)
    private val output = Projection(scope, width, 10, rng, true)
    override val parameters = patchEmbedding.parameters + listOf(cls, positions) + blocks.flatMap(TransformerBlock::parameters) +
        norm.parameters + output.parameters
    override val exemptFromDecay = listOf(cls, positions)

    override fun forward(x: NDArray, training: Boolean): NDArray {
        val patches = patchEmbedding.forward(x, training)
        val prefix = cls.broadcast(Shape(x.shape[0], 1, cls.shape[2]))
        var hidden = drop.forward(prefix.concat(patches, 1).add(positions), training)
        for (block in blocks) hidden = block.forward(hidden, training = training)
        return output(norm(hidden.get(":, 0, :")))
    }
}

class CompactResNet(scope: NDManager, imageSize: Int, stem: Int) : VisionClassifier {
    private val stemBlock = Conv2d.builder().setFilters(stem).setKernelShape(Shape(7, 7))
        .optStride(Shape(2, 2)).optPadding(Shape(3, 3)).optBias(false).build()
    private val body = SequentialBlock().add(stemBlock)
        .add(BatchNorm.builder().build()).add(Activation::relu)
        .add(Pool.maxPool2dBlock(Shape(3, 3), Shape(2, 2), Shape(1, 1)))
        .add(Residual(stem, false, Shape(1, 1))).add(Residual(stem, false, Shape(1, 1)))
        .add(Residual(2 * stem, true, Shape(2, 2))).add(Residual(2 * stem, false, Shape(1, 1)))
        .add(Residual(4 * stem, true, Shape(2, 2))).add(Residual(4 * stem, false, Shape(1, 1)))
        .add(Residual(8 * stem, true, Shape(2, 2)))
    private val store = ParameterStore(scope, false)
    private val output = Projection(scope, 8 * stem, 10, Random(0), true)
    init {
        body.initialize(scope, DataType.FLOAT32, Shape(1, 1, imageSize.toLong(), imageSize.toLong()))
        // He normal for each convolution weight, leaving normalization scale and offsets intact.
        for (p in body.parameters.values()) {
            val w = p.array
            if (w.shape.dimension() == 4) {
                val fanIn = w.shape[1] * w.shape[2] * w.shape[3]
                val rng = Random(0)
                val std = kotlin.math.sqrt(2.0 / fanIn)
                w.set(FloatArray(w.size().toInt()) { (std * rng.nextGaussian()).toFloat() })
            }
        }
    }
    override val parameters = body.parameters.values().filter { it.requiresGradient() }.map { it.array } + output.parameters
    override val exemptFromDecay = emptyList<NDArray>()
    override fun forward(x: NDArray, training: Boolean): NDArray =
        output(body.forward(store, NDList(x), training).head().mean(intArrayOf(2, 3)))
}
