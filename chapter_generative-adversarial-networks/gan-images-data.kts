import ai.djl.basicdataset.cv.classification.Cifar10
import ai.djl.training.dataset.Dataset
import java.awt.RenderingHints
import java.awt.image.BufferedImage
import javax.imageio.ImageIO

data class ImageRows(val data: List<FloatArray>, val labels: IntArray? = null) {
    init {
        require(data.isNotEmpty() && (labels == null || labels.size == data.size))
    }
    fun select(indices: List<Int>) = ImageRows(indices.map(data::get), labels?.let { ids ->
        IntArray(indices.size) { ids[indices[it]] }
    })
    fun draw(manager: NDManager, random: Random, count: Int, resolution: Int, flip: Boolean = false): ImagePair {
        val indices = List(count) { random.nextInt(data.size) }
        val values = FloatArray(count * 3 * resolution * resolution)
        val length = values.size / count
        for ((i, index) in indices.withIndex()) {
            val row = data[index]
            if (flip && random.nextBoolean()) {
                for (k in row.indices) {
                    val x = k % resolution
                    values[i * length + k] = row[k - x + resolution - 1 - x]
                }
            } else {
                row.copyInto(values, i * length)
            }
        }
        return ImagePair(manager.create(values, Shape(count.toLong(), 3, resolution.toLong(), resolution.toLong())),
            labels?.let { ids -> IntArray(count) { ids[indices[it]] } })
    }
}

fun rgbPixels(image: BufferedImage, resolution: Int): FloatArray {
    val scaled = BufferedImage(resolution, resolution, BufferedImage.TYPE_INT_RGB)
    val graphics = scaled.createGraphics()
    try {
        graphics.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR)
        graphics.drawImage(image, 0, 0, resolution, resolution, null)
    } finally {
        graphics.dispose()
    }
    val pixels = scaled.getRGB(0, 0, resolution, resolution, null, 0, resolution)
    return FloatArray(pixels.size * 3) { i ->
        val channel = i / pixels.size
        ((pixels[i % pixels.size] shr (16 - 8 * channel)) and 255) / 127.5f - 1f
    }
}

fun imageGrid(images: NDArray, cols: Int): BufferedImage {
    val (count, _, height, width) = images.shape.shape.map { it.toInt() }
    val grid = BufferedImage(width * cols, height * ((count + cols - 1) / cols), BufferedImage.TYPE_INT_RGB)
    val pixels = images.toFloatArray()
    val plane = height * width
    for (i in 0 until count) {
        for (y in 0 until height) for (x in 0 until width) {
            val index = 3 * i * plane + y * width + x
            fun channel(c: Int) = ((pixels[index + c * plane].coerceIn(-1f, 1f) + 1) * 127.5).toInt()
            grid.setRGB(i % cols * width + x, i / cols * height + y, (channel(0) shl 16) or (channel(1) shl 8) or channel(2))
        }
    }
    return grid
}

val cifarClasses = listOf("airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck")

fun cifarTeachingData(manager: NDManager, smoke: Boolean): kotlin.Pair<ImageRows, ImageRows> {
    if (!smoke) {
        fun load(usage: Dataset.Usage): ImageRows {
            val dataset = Cifar10.builder().optUsage(usage).setSampling(128, false).build().apply { prepare() }
            val images = mutableListOf<FloatArray>()
            val labels = mutableListOf<Int>()
            for (batch in dataset.getData(manager)) batch.use {
                val values = batch.data.head().toFloatArray()
                for (start in values.indices step 3072) images.add(FloatArray(3072) { i -> values[start + i] * 2 - 1 })
                labels.addAll(batch.labels.head().toType(DataType.INT32, false).toIntArray().asList())
            }
            return ImageRows(images, labels.toIntArray())
        }
        return load(Dataset.Usage.TRAIN) to load(Dataset.Usage.TEST)
    }
    val directory = Paths.get("../chapter_computer-vision/data/kaggle_cifar10_tiny")
    if (!Files.isDirectory(directory)) {
        Files.createDirectories(directory.parent)
        val uri = URI("https://d2l-data.s3-accelerate.amazonaws.com/kaggle_cifar10_tiny.zip")
        uri.toURL().openStream().use { ai.djl.util.ZipUtils.unzip(it, directory.parent) }
    }
    val records = Files.readAllLines(directory.resolve("trainLabels.csv")).drop(1)
        .map { it.trim().split(',') }.groupBy { it[1] }
    fun subset(start: Int, end: Int): ImageRows {
        val rows = cifarClasses.flatMap { label -> records.getValue(label).subList(start, end) }
        val images = rows.map { (id, _) -> rgbPixels(ImageIO.read(directory.resolve("train/$id.png").toFile()), 32) }
        return ImageRows(images, rows.map { cifarClasses.indexOf(it[1]) }.toIntArray())
    }
    return subset(0, 8) to subset(8, 12)
}
