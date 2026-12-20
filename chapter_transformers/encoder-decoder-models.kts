import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import java.util.Random
import kotlin.math.sqrt

class BidirectionalEncoder(scope: NDManager, vocabulary: Int, width: Int, heads: Int, depth: Int,
    length: Int, rng: Random) {
    val tokens = TokenTable(scope, vocabulary, width, rng)
    val positions = TokenTable(scope, length, width, rng)
    private val blocks = List(depth) { TransformerBlock(scope, width, heads, rng) }
    private val norm = StreamNorm(scope, width, true)
    val embeddings = listOf(tokens.weight, positions.weight)
    val parameters = embeddings + blocks.flatMap(TransformerBlock::parameters) + norm.parameters

    fun forward(ids: NDArray, training: Boolean = false): NDArray {
        val location = ids.manager.arange(ids.shape[1].toInt()).toType(DataType.INT32, false).reshape(1, ids.shape[1])
        var stream = tokens(ids, training).add(positions(location, training))
        for (block in blocks) stream = block.forward(stream, training = training)
        return norm(stream)
    }

    fun logits(ids: NDArray, training: Boolean = false): NDArray =
        forward(ids, training).matMul(tokens.weight.transpose().also { it.attach(ids.manager) })
}

class ReversalDecoderBlock(scope: NDManager, width: Int, heads: Int, rng: Random) {
    private val first = StreamNorm(scope, width, true)
    private val second = StreamNorm(scope, width, true)
    private val third = StreamNorm(scope, width, true)
    private val self = TransformerAttention(scope, width, heads, rng)
    private val cross = TransformerAttention(scope, width, heads, rng)
    private val mlp = TransformerFeedForward(scope, width, rng, true)
    val parameters = first.parameters + second.parameters + third.parameters + self.parameters + cross.parameters + mlp.parameters
    var attention: NDArray? = null
        private set

    fun forward(x: NDArray, context: NDArray, bias: NDArray, training: Boolean, record: Boolean): NDArray {
        val y = first(x)
        val selfContext = x.add(self.forward(y, y, y, bias, training))
        val q = cross.split(cross.query(second(selfContext)))
        val k = cross.split(cross.key(context))
        val weights = q.matMul(k.swapAxes(2, 3)).div(sqrt(q.shape[3].toDouble())).softmax(3)
        if (record) attention = weights
        val crossed = cross.output(cross.merge(weights.matMul(cross.split(cross.value(context)))))
        val hidden = selfContext.add(crossed)
        return hidden.add(mlp(third(hidden)))
    }
}

class ReversalModel(scope: NDManager, width: Int, heads: Int, vocabulary: Int, maxLength: Int, seed: Long,
    selfAttention: Boolean = true) {
    private val rng = Random(seed)
    val encoder = BidirectionalEncoder(scope, vocabulary, width, heads, if (selfAttention) 1 else 0, maxLength, rng)
    private val tokens = TokenTable(scope, vocabulary, width, rng)
    private val positions = TokenTable(scope, maxLength, width, rng)
    val decoder = ReversalDecoderBlock(scope, width, heads, rng)
    private val norm = StreamNorm(scope, width, true)
    private val head = Projection(scope, width, vocabulary, rng, false)
    val embeddings = encoder.embeddings + listOf(tokens.weight, positions.weight)
    val parameters = encoder.parameters + listOf(tokens.weight, positions.weight) + decoder.parameters + norm.parameters + head.parameters

    fun decode(ids: NDArray, context: NDArray, training: Boolean = false, record: Boolean = false): NDArray {
        val length = ids.shape[1].toInt()
        val locations = ids.manager.create(IntArray(length) { it }, Shape(1, length.toLong()))
        val x = tokens(ids, training).add(positions(locations, training))
        return head(norm(decoder.forward(x, context, causalBias(ids.manager, length), training, record)))
    }
    fun forward(src: NDArray, ids: NDArray, training: Boolean = false, record: Boolean = false): NDArray =
        decode(ids, encoder.forward(src, training), training, record)
}

class PerceiverEncoder(scope: NDManager, latents: Int, width: Int, heads: Int, depth: Int, rng: Random) {
    private val z = scope.create(FloatArray(latents * width) { (0.02 * rng.nextGaussian()).toFloat() },
        Shape(1, latents.toLong(), width.toLong())).apply { setRequiresGradient(true) }
    private val inputNorm = StreamNorm(scope, width, true)
    private val cross = TransformerAttention(scope, width, heads, rng)
    private val blocks = List(depth) { TransformerBlock(scope, width, heads, rng) }
    private val outputNorm = StreamNorm(scope, width, true)
    fun forward(input: NDArray): NDArray {
        val base = z.broadcast(Shape(input.shape[0], z.shape[1], z.shape[2]))
        var stream = base.add(cross.forward(inputNorm(base), input, input))
        for (block in blocks) stream = block.forward(stream)
        return outputNorm(stream)
    }
}
