import com.google.gson.JsonParser
import java.nio.ByteOrder
import java.security.MessageDigest
import java.nio.channels.FileChannel
import java.nio.MappedByteBuffer

fun cachedDownload(url: String, target: Path, expected: String, algorithm: String): Path {
    if (Files.isRegularFile(target)) return target
    val directory = Files.createDirectories(target.toAbsolutePath().parent)
    val staged = Files.createTempFile(directory, ".download-", ".part")
    try {
        val connection = URI(url).toURL().openConnection().apply {
            connectTimeout = 20_000
            readTimeout = 60_000
        }
        val digest = MessageDigest.getInstance(algorithm)
        java.security.DigestInputStream(connection.getInputStream(), digest).use { stream ->
            Files.copy(stream, staged, StandardCopyOption.REPLACE_EXISTING)
        }
        val hash = digest.digest().joinToString("") { "%02x".format(it) }
        check(hash == expected) { "Unexpected checksum for ${target.fileName}" }
        Files.move(staged,target,StandardCopyOption.REPLACE_EXISTING,StandardCopyOption.ATOMIC_MOVE)
        return target
    } finally {
        Files.deleteIfExists(staged)
    }
}

class ResNetWeights(path: Path) {
    private val file: MappedByteBuffer = FileChannel.open(path, StandardOpenOption.READ).use {
        it.map(FileChannel.MapMode.READ_ONLY, 0, it.size())
    }
    private val entries: com.google.gson.JsonObject
    private val dataStart: Int

    init {
        file.order(ByteOrder.LITTLE_ENDIAN)
        val length = file.long
        require(length in 2..1_000_000)
        val header = ByteArray(length.toInt()).also { file.get(it) }
        entries = JsonParser.parseString(header.toString(Charsets.UTF_8)).asJsonObject
        dataStart = file.position()
    }

    fun load(key: String, output: NDArray) {
        val tensor = entries.getAsJsonObject(key) ?: error("Missing tensor $key")
        require(tensor["dtype"].asString == "F32")
        val shape = Shape(*tensor.getAsJsonArray("shape").map { it.asLong }.toLongArray())
        require(shape == output.shape) { "$key: checkpoint shape $shape, DJL shape ${output.shape}" }
        val offsets = tensor.getAsJsonArray("data_offsets")
        val start = offsets[0].asLong
        val end = offsets[1].asLong
        check(start >= 0 && end - start == 4L * shape.size() && dataStart + end <= file.limit())
        val view = file.duplicate().order(ByteOrder.LITTLE_ENDIAN)
        view.position(dataStart + start.toInt())
        val array = FloatArray(shape.size().toInt())
        view.asFloatBuffer().get(array)
        output.set(array)
    }
}

fun loadResNetWeights(): ResNetWeights = ResNetWeights(cachedDownload(
    "https://huggingface.co/timm/resnet18.a1_in1k/resolve/491b427b45c94c7fb0e78b5474cc919aff584bbf/model.safetensors",
    Paths.get("data","resnet18.safetensors"),
    "80c49dee3da4822c009c5a7fe591e9223c5a2cfcf95a4067ca4dfb5a7b89c612", "SHA-256"
))

class ResNet18Features(private val depths: List<Int> = listOf(2,2,2,2), private val largeStem: Boolean = true) : AbstractBlock(1) {
    private val mappings = linkedMapOf<String,Block>()
    private val network = addChildBlock("network", SequentialBlock().apply {
        add(convolution("conv1",64,if (largeStem) 7 else 3,if (largeStem) 2 else 1,if (largeStem) 3 else 1)).add(normalization("bn1")).add(Activation::relu)
        if (largeStem) add(Pool.maxPool2dBlock(Shape(3,3),Shape(2,2),Shape(1,1)))
        for (stage in 1..4) {
            val width = 64 shl (stage-1)
            for (unit in 0 until depths[stage-1]) {
                val prefix = "layer$stage.$unit"
                val stride = if (stage > 1 && unit == 0) 2L else 1L
                val path = SequentialBlock().add(convolution("$prefix.conv1",width,3,stride,1))
                    .add(normalization("$prefix.bn1")).add(Activation::relu)
                    .add(convolution("$prefix.conv2",width,3,1,1)).add(normalization("$prefix.bn2"))
                val skip = if (stride == 2L) SequentialBlock()
                    .add(convolution("$prefix.downsample.0",width,1,stride,0))
                    .add(normalization("$prefix.downsample.1")) else LambdaBlock { it }
                add(ParallelBlock({ output -> NDList(output[0].head().add(output[1].head())) },listOf(path,skip)))
                add(Activation::relu)
            }
        }
    })

    private fun convolution(key: String, width: Int, kernel: Long, stride: Long, pad: Long): Block =
        Conv2d.builder().setFilters(width).setKernelShape(Shape(kernel,kernel)).optStride(Shape(stride,stride))
            .optPadding(Shape(pad,pad)).optBias(false).build().also { mappings[key] = it }

    private fun normalization(key: String): Block =
        BatchNorm.builder().optEpsilon(1e-5f).build().also { mappings[key] = it }

    override fun getOutputShapes(inputShapes: Array<Shape>): Array<Shape> {
        val (n,_,h,w) = inputShapes[0].shape
        val stride = if (largeStem) 32 else 8
        return arrayOf(Shape(n,512,(h+stride-1)/stride,(w+stride-1)/stride))
    }

    override fun initializeChildBlocks(manager: NDManager, dataType: DataType, vararg inputShapes: Shape) {
        network.initialize(manager,dataType,*inputShapes)
    }

    override fun forwardInternal(store: ParameterStore, inputs: NDList, training: Boolean, params: PairList<String,Any>?): NDList =
        network.forward(store,inputs,training)

    fun load(weights: ResNetWeights) {
        for ((name,layer) in mappings) {
            for (entry in layer.parameters) {
                val key = when (entry.key) {
                    "gamma" -> "weight"
                    "beta" -> "bias"
                    "runningMean" -> "running_mean"
                    "runningVar" -> "running_var"
                    else -> entry.key
                }
                weights.load("$name.$key", entry.value.array)
            }
        }
    }
}

class TransferClassifier(val classes: Int, largeStem: Boolean = true) {
    val features = ResNet18Features(largeStem=largeStem)
    val head = Linear.builder().setUnits(classes.toLong()).build().apply {
        setInitializer(XavierInitializer(),Parameter.Type.WEIGHT)
    }
    val network: Block = SequentialBlock().add(features).add(Pool.globalAvgPool2dBlock())
        .add(Blocks.batchFlattenBlock()).add(head)
}
