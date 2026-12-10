import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.NDArrays
import ai.djl.ndarray.types.Shape
import com.google.gson.JsonObject
import java.io.Closeable
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.nio.file.Path
import java.nio.file.StandardOpenOption
import kotlin.math.*

class Qwen3Checkpoint(private val path: Path, config: JsonObject) : Closeable {
    private val width = config["hidden_size"].asInt
    private val layers = config["num_hidden_layers"].asInt
    private val heads = config["num_attention_heads"].asInt
    private val kvHeads = config["num_key_value_heads"].asInt
    private val headWidth = config["head_dim"].asInt
    private val inner = config["intermediate_size"].asInt
    private val theta = config["rope_theta"].asDouble
    private val epsilon = config["rms_norm_eps"].asDouble
    val vocabulary = config["vocab_size"].asInt
    val contextLength = config["max_position_embeddings"].asInt
    private val header = tensorHeader(path)
    private val entries = header.entries.associateBy { it.name }
    private val embeddingName = "model.embed_tokens.weight"
    private val finalNorm = "model.norm.weight"
    private val file: FileChannel
    val parameters = entries.values.filterNot { it.name == "lm_head.weight" }.sumOf { it.elements }

    init {
        require(config["model_type"].asString == "qwen3" && config["tie_word_embeddings"].asBoolean)
        require(!config["attention_bias"].asBoolean && !config["use_sliding_window"].asBoolean)
        require(config["rope_scaling"].isJsonNull && config["hidden_act"].asString == "silu")
        require(heads % kvHeads == 0 && headWidth % 2 == 0)
        val shapes = linkedMapOf(embeddingName to longArrayOf(vocabulary.toLong(), width.toLong()),
            finalNorm to longArrayOf(width.toLong()))
        for (i in 0 until layers) {
            val start = "model.layers.$i."
            fun shape(key: String, vararg dimensions: Int) {
                shapes[start + key + ".weight"] = dimensions.map(Int::toLong).toLongArray()
            }
            shape("input_layernorm", width)
            shape("post_attention_layernorm", width)
            shape("self_attn.q_norm", headWidth)
            shape("self_attn.k_norm", headWidth)
            shape("self_attn.q_proj", heads * headWidth, width)
            shape("self_attn.k_proj", kvHeads * headWidth, width)
            shape("self_attn.v_proj", kvHeads * headWidth, width)
            shape("self_attn.o_proj", width, heads * headWidth)
            shape("mlp.gate_proj", inner, width)
            shape("mlp.up_proj", inner, width)
            shape("mlp.down_proj", width, inner)
        }
        val head = entries["lm_head.weight"]
        if (head != null) shapes[head.name] = shapes.getValue(embeddingName)
        require(shapes.keys == entries.keys)
        for ((key, shape) in shapes) {
            val entry = entries.getValue(key)
            require(entry.dtype in setOf("BF16", "F32") && entry.shape.contentEquals(shape)) { "Bad shape or dtype for $key" }
        }
        file = FileChannel.open(path, StandardOpenOption.READ)
        try {
            if (head != null) {
                val embedding = entries.getValue(embeddingName)
                require(head.dtype == embedding.dtype)
                val length = head.end - head.begin
                val input = file.map(FileChannel.MapMode.READ_ONLY, header.dataStart + embedding.begin, length)
                val output = file.map(FileChannel.MapMode.READ_ONLY, header.dataStart + head.begin, length)
                require(input.mismatch(output) == -1) { "The stored input and output tables must be tied" }
            }
        } catch (e: Exception) {
            file.close()
            throw e
        }
    }

    private fun read(entry: TensorEntry, offset: Long, size: Int): FloatArray {
        val elementBytes = if (entry.dtype == "BF16") 2 else 4
        val buffer = file.map(FileChannel.MapMode.READ_ONLY, header.dataStart + entry.begin + offset * elementBytes,
            size.toLong() * elementBytes).order(ByteOrder.LITTLE_ENDIAN)
        return if (entry.dtype == "BF16") FloatArray(size) { Float.fromBits(buffer.short.toInt() shl 16) }
            else FloatArray(size).also { buffer.asFloatBuffer().get(it) }
    }

    fun embeddingRows(ids: IntArray): List<FloatArray> {
        require(ids.all { it in 0 until vocabulary })
        val entry = entries.getValue(embeddingName)
        return ids.map { id -> read(entry, id.toLong() * width, width) }
    }

    private fun weight(scope: NDManager, key: String): NDArray {
        val entry = entries.getValue(key)
        return scope.create(read(entry, 0, Math.toIntExact(entry.elements)), Shape(*entry.shape))
    }

    private fun normalized(x: NDArray, weight: NDArray): NDArray =
        x.div(x.square().mean(intArrayOf(x.shape.dimension() - 1), true).add(epsilon).sqrt()).mul(weight)

    fun logits(manager: NDManager, ids: IntArray, observe: ((Int, FloatArray) -> Unit)? = null): FloatArray {
        require(ids.isNotEmpty() && ids.size <= contextLength)
        return manager.newSubManager().use { scope ->
            val length = ids.size
            val half = headWidth / 2
            val positions = FloatArray(length * headWidth) { index ->
                ((index / headWidth) / theta.pow(((index % headWidth) % half).toDouble() / half)).toFloat()
            }
            val positionTensor = scope.create(positions, Shape(1, length.toLong(), headWidth.toLong()))
            val sine = positionTensor.sin()
            val cosine = positionTensor.cos()
            val mask = scope.create(FloatArray(length * length) { i -> if (i % length > i / length) -1e9f else 0f },
                Shape(1,length.toLong(),length.toLong()))
            fun rope(x: NDArray): NDArray {
                val first = x.get(":, :, 0:$half")
                val second = x.get(":, :, $half:$headWidth")
                return x.mul(cosine).add(NDArrays.concat(NDList(second.neg(), first), 2).mul(sine))
            }
            var stream = scope.create(embeddingRows(ids).flatMap(FloatArray::asList).toFloatArray(), Shape(length.toLong(),width.toLong()))
            for (i in 0 until layers) {
                val previous = stream
                stream = scope.newSubManager().use { layer ->
                    layer.tempAttachAll(previous, sine, cosine, mask)
                    val prefix = "model.layers.$i."
                    fun w(name: String) = weight(layer, prefix + name + ".weight")
                    fun projection(x: NDArray,name: String) = x.matMul(w(name).transpose())
                    fun split(x: NDArray,count: Int) = x.reshape(Shape(length.toLong(),count.toLong(),headWidth.toLong()))
                        .swapAxes(0,1)
                    val x = normalized(previous,w("input_layernorm"))
                    val q = rope(normalized(split(projection(x,"self_attn.q_proj"),heads),w("self_attn.q_norm")))
                    val k = rope(normalized(split(projection(x,"self_attn.k_proj"),kvHeads),w("self_attn.k_norm")))
                    val v = split(projection(x,"self_attn.v_proj"),kvHeads)
                    val grouped = heads / kvHeads
                    fun repeated(t: NDArray): NDArray {
                        val expanded = NDList()
                        for (group in 0 until kvHeads) repeat(grouped) { expanded.add(t.get(group.toLong())) }
                        return NDArrays.stack(expanded)
                    }
                    val logits = q.matMul(repeated(k).swapAxes(1,2)).div(sqrt(headWidth.toDouble())).add(mask)
                    val attention = logits.softmax(2).matMul(repeated(v)).swapAxes(0,1)
                        .reshape(Shape(length.toLong(), (heads * headWidth).toLong()))
                    val residual = previous.add(projection(attention,"self_attn.o_proj"))
                    val mid = normalized(residual,w("post_attention_layernorm"))
                    val gate = projection(mid,"mlp.gate_proj")
                    val activated = gate.div(gate.neg().exp().add(1))
                    val feedforward = projection(activated.mul(projection(mid,"mlp.up_proj")),"mlp.down_proj")
                    layer.ret(residual.add(feedforward))
                }
                previous.close()
                observe?.invoke(i,stream.get((length - 1).toLong()).toFloatArray())
            }
            val last = normalized(stream.get((length-1).toLong()).reshape(1,width.toLong()),weight(scope,finalNorm))
            val embedding = weight(scope,embeddingName)
            last.matMul(embedding.transpose()).toFloatArray()
        }
    }

    override fun close() = file.close()
}

fun pinnedQwen3(): Qwen3Checkpoint {
    val base = "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca"
    val config = checkedLmAsset("qwen3-instruct-config.json", java.net.URI.create("$base/config.json"),
        "2b8726fa310af6d54527900062b9b68208e8ab00")
    val path = checkedLmAsset("qwen3-instruct.safetensors", java.net.URI.create("$base/model.safetensors"),
        "15661d92a3f76cea3a8a114fd3adf848f6d35794")
    val properties = java.nio.file.Files.newBufferedReader(config).use { com.google.gson.JsonParser.parseReader(it).asJsonObject }
    return Qwen3Checkpoint(path, properties)
}
