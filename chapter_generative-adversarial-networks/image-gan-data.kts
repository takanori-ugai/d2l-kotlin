import ai.djl.basicdataset.cv.classification.Cifar10
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Activation
import ai.djl.nn.SequentialBlock
import ai.djl.nn.convolutional.Conv2d
import ai.djl.nn.core.Linear
import ai.djl.nn.norm.BatchNorm
import ai.djl.nn.pooling.Pool
import ai.djl.training.ParameterStore
import ai.djl.training.dataset.Dataset
import ai.djl.training.loss.Loss
import java.awt.RenderingHints
import java.awt.image.BufferedImage
import java.net.URI
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.HexFormat
import java.util.Random
import java.util.zip.ZipFile
import javax.imageio.ImageIO
import kotlin.math.min
import kotlin.math.sqrt
import org.apache.commons.math3.linear.Array2DRowRealMatrix
import org.apache.commons.math3.linear.SingularValueDecomposition

data class RgbImage(val pixels: FloatArray, val label: Int = -1)
val imageGanData: Path = Path.of(System.getenv("D2L_GAN_DATA") ?: "../data")

private fun archiveHash(path: Path): String {
    val hash = MessageDigest.getInstance("SHA-1")
    Files.newInputStream(path).use { input ->
        val buffer = ByteArray(65536)
        while (true) {
            val n = input.read(buffer)
            if (n < 0) break
            hash.update(buffer, 0, n)
        }
    }
    return HexFormat.of().formatHex(hash.digest())
}

fun pokemonImages(size: Int, limit: Int): List<RgbImage> {
    Files.createDirectories(imageGanData)
    val target = imageGanData.resolve("pokemon.zip")
    val checksum = "c065c0e2593b8b161a2d7873e42418bf6a21106c"
    if (!Files.isRegularFile(target) || archiveHash(target) != checksum) {
        val staging = Files.createTempFile(imageGanData, ".pokemon-", ".part")
        try {
            val connection = URI.create("https://d2l-data.s3-accelerate.amazonaws.com/pokemon.zip").toURL().openConnection()
            connection.connectTimeout = 15000
            connection.readTimeout = 60000
            connection.getInputStream().use { Files.copy(it, staging, StandardCopyOption.REPLACE_EXISTING) }
            check(archiveHash(staging) == checksum)
            Files.move(staging, target, StandardCopyOption.REPLACE_EXISTING)
        } finally {
            Files.deleteIfExists(staging)
        }
    }
    return ZipFile(target.toFile()).use { zip ->
        zip.entries().asSequence().filter { !it.isDirectory && it.name.endsWith(".png", ignoreCase = true) }
            .sortedBy { it.name }.take(limit).map { entry ->
                val source = zip.getInputStream(entry).use { ImageIO.read(it) }
                checkNotNull(source) { "Could not decode ${entry.name}" }
                val rgb = BufferedImage(source.width, source.height, BufferedImage.TYPE_INT_RGB)
                rgb.setRGB(0, 0, source.width, source.height, source.getRGB(0, 0, source.width, source.height, null, 0, source.width),
                    0, source.width)
                val scaled = BufferedImage(size, size, BufferedImage.TYPE_INT_RGB)
                val graphics = scaled.createGraphics()
                try {
                    graphics.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR)
                    graphics.drawImage(rgb, 0, 0, size, size, null)
                } finally { graphics.dispose() }
                val flat = scaled.getRGB(0, 0, size, size, null, 0, size)
                val cells = size * size
                RgbImage(FloatArray(3 * cells) { i -> ((flat[i % cells] shr (16 - 8 * (i / cells))) and 255) / 127.5f - 1f })
            }.toList()
    }
}

fun imageArray(scope: NDManager, images: List<RgbImage>, size: Int, flips: BooleanArray? = null): NDArray {
    val stride = 3 * size * size
    val data = FloatArray(images.size * stride)
    for ((i, image) in images.withIndex()) {
        if (flips == null || !flips[i]) image.pixels.copyInto(data, i * stride)
        else for (j in 0 until stride) data[i * stride + j] = image.pixels[j / size * size + size - 1 - j % size]
    }
    return scope.create(data, Shape(images.size.toLong(), 3, size.toLong(), size.toLong()))
}

fun fromImageArray(x: NDArray): List<RgbImage> {
    val data = x.toFloatArray()
    val rows = x.shape[0].toInt()
    val stride = data.size / rows
    return List(rows) { i -> RgbImage(data.copyOfRange(i * stride, (i + 1) * stride)) }
}

fun randomImages(scope: NDManager, rows: List<RgbImage>, size: Int, count: Int, rng: Random,
    flip: Boolean = true, includeLabels: Boolean = false): ImagePair {
    val chosen = List(count) { rows[rng.nextInt(rows.size)] }
    val transforms = if (flip) BooleanArray(count) { rng.nextBoolean() } else null
    return ImagePair(imageArray(scope, chosen, size, transforms), if (includeLabels) chosen.map(RgbImage::label).toIntArray() else null)
}

fun gallery(rows: List<RgbImage>, size: Int, columns: Int, scale: Int = 1): BufferedImage {
    require(rows.isNotEmpty() && columns > 0)
    val tile = size * scale
    val canvas = BufferedImage(columns * tile, ((rows.size + columns - 1) / columns) * tile, BufferedImage.TYPE_INT_RGB)
    for ((i, row) in rows.withIndex()) {
        for (y in 0 until tile) for (x in 0 until tile) {
            val index = y / scale * size + x / scale
            fun channel(c: Int) = ((row.pixels[c * size * size + index].coerceIn(-1f, 1f) + 1) * 127.5f).toInt()
            canvas.setRGB(i % columns * tile + x, i / columns * tile + y, (channel(0) shl 16) or (channel(1) shl 8) or channel(2))
        }
    }
    return canvas
}

fun cifarImages(scope: NDManager, split: Dataset.Usage, limit: Int): List<RgbImage> {
    val dataset = Cifar10.builder().optUsage(split).setSampling(256, false).optLimit(limit.toLong()).build()
    dataset.prepare()
    val output = mutableListOf<RgbImage>()
    for (batch in dataset.getData(scope)) batch.use { b ->
        val pixels = b.data.head().toFloatArray()
        val labels = b.labels.head().toType(DataType.INT32, false).toIntArray()
        val stride = 3 * 32 * 32
        for (i in labels.indices) {
            output.add(RgbImage(FloatArray(stride) { j -> pixels[i * stride + j] * 2 - 1 }, labels[i]))
        }
    }
    return output
}

class CifarFeatures(scope: NDManager, width: Int) {
    private val features = SequentialBlock()
    private val head = Linear.builder().setUnits(10).build()
    private val store = ParameterStore(scope, false)
    init {
        for (channels in listOf(width, 2 * width, 4 * width)) {
            features.add(Conv2d.builder().setFilters(channels).setKernelShape(Shape(3, 3)).optPadding(Shape(1, 1)).build())
                .add(BatchNorm.builder().build()).add(Activation::relu)
                .add(Pool.maxPool2dBlock(Shape(2, 2), Shape(2, 2), Shape(0, 0)))
        }
        features.initialize(scope, DataType.FLOAT32, Shape(1, 3, 32, 32))
        head.initialize(scope, DataType.FLOAT32, Shape(1, 4L * width))
    }
    private val weights = (features.parameters.values() + head.parameters.values())
        .filter { it.requiresGradient() }.map { it.array }
    fun extract(x: NDArray, training: Boolean = false) =
        features.forward(store, NDList(x), training).head().mean(intArrayOf(2, 3))

    fun classify(x: NDArray, training: Boolean = false) = head.forward(store, NDList(extract(x, training)), training).head()

    fun fit(scope: NDManager, images: List<RgbImage>, epochs: Int, size: Int, shift: Int = 4) {
        val optimizer = imageAdam(0.001f, 0.9f, 0.999f)
        val objective = Loss.softmaxCrossEntropyLoss()
        val rng = Random(2)
        repeat(epochs) {
            val order = images.indices.toMutableList().also { java.util.Collections.shuffle(it, rng) }
            for (chunk in order.chunked(size)) scope.newSubManager().use { step ->
                val rows = chunk.map { images[it] }
                val augmented = rows.map { image ->
                    val dx = rng.nextInt(2 * shift + 1) - shift
                    val dy = rng.nextInt(2 * shift + 1) - shift
                    RgbImage(FloatArray(image.pixels.size) { i ->
                        val x = (i % 32 + dx).coerceIn(0, 31)
                        val y = (i / 32 % 32 + dy).coerceIn(0, 31)
                        image.pixels[i / 1024 * 1024 + y * 32 + x]
                    }, image.label)
                }
                val x = imageArray(step, augmented, 32, BooleanArray(rows.size) { rng.nextBoolean() })
                val y = step.create(rows.map(RgbImage::label).toIntArray())
                step.engine.newGradientCollector().use { tape ->
                    tape.backward(objective.evaluate(NDList(y), NDList(classify(x, true))).mean())
                }
                updateImageParameters(weights, optimizer)
            }
        }
    }
}

fun imageFeatures(scope: NDManager, model: CifarFeatures, rows: List<RgbImage>, size: Int): List<DoubleArray> =
    rows.chunked(64).flatMap { chunk -> scope.newSubManager().use { step ->
        val x = imageArray(step, chunk, size).clip(-1f, 1f)
        val scaled = if (size == 32) x else if (size == 64) Pool.avgPool2d(x, Shape(2, 2), Shape(2, 2), Shape(0, 0), false, false)
            else BilinearResample(step, size, 32)(x)
        val values = model.extract(scaled).toFloatArray()
        val width = values.size / chunk.size
        List(chunk.size) { row -> DoubleArray(width) { values[row * width + it].toDouble() } }
    } }

fun squaredDistance(x: DoubleArray, y: DoubleArray) = x.indices.sumOf { (x[it] - y[it]) * (x[it] - y[it]) }
fun featureFd(p: List<DoubleArray>, q: List<DoubleArray>): Double {
    require(p.size >= 2 && q.size >= 2)
    fun factor(rows: List<DoubleArray>): kotlin.Pair<DoubleArray, org.apache.commons.math3.linear.RealMatrix> {
        val width = rows.first().size
        val mean = DoubleArray(width) { i -> rows.sumOf { it[i] } / rows.size }
        val centered = Array(rows.size) { i -> DoubleArray(width) { j -> (rows[i][j] - mean[j]) / sqrt(rows.size - 1.0) } }
        val a = Array2DRowRealMatrix(centered, false)
        val covariance = a.transpose().multiply(a)
        val svd = SingularValueDecomposition(covariance)
        val root = svd.v.multiply(org.apache.commons.math3.linear.MatrixUtils.createRealDiagonalMatrix(
            svd.singularValues.map(::sqrt).toDoubleArray())).multiply(svd.v.transpose())
        return mean to root
    }
    val (mp, fp) = factor(p)
    val (mq, fq) = factor(q)
    val cross = SingularValueDecomposition(fp.multiply(fq)).singularValues.sum()
    return (squaredDistance(mp, mq) + fp.frobeniusNorm * fp.frobeniusNorm + fq.frobeniusNorm * fq.frobeniusNorm - 2 * cross)
        .coerceAtLeast(0.0)
}

fun featureKid(p: List<DoubleArray>, q: List<DoubleArray>): Double {
    fun kernel(x: DoubleArray, y: DoubleArray): Double {
        val value = 1 + x.indices.sumOf { x[it] * y[it] } / x.size
        return value * value * value
    }
    fun within(rows: List<DoubleArray>) =
        2 * rows.indices.sumOf { i -> (0 until i).sumOf { j -> kernel(rows[i], rows[j]) } } / (rows.size.toDouble() * (rows.size - 1))
    return within(p) + within(q) - 2 * p.sumOf { x -> q.sumOf { y -> kernel(x, y) } } / (p.size.toDouble() * q.size)
}

fun featureCoverage(real: List<DoubleArray>, fake: List<DoubleArray>, k: Int = 3): kotlin.Pair<Double, Double> {
    fun coverage(a: List<DoubleArray>, b: List<DoubleArray>): Double {
        val radii = b.map { center -> b.map { squaredDistance(center, it) }.sorted()[min(k, b.lastIndex)] }
        return a.count { row -> b.indices.any { i -> squaredDistance(row, b[i]) <= radii[i] } }.toDouble() / a.size
    }
    return coverage(fake, real) to coverage(real, fake)
}
