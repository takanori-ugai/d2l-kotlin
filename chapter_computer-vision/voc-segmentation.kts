import org.apache.commons.compress.archivers.tar.TarArchiveInputStream
import java.awt.image.BufferedImage
import java.security.MessageDigest
import javax.imageio.ImageIO
import kotlin.random.Random

val vocNames = listOf("background","aeroplane","bicycle","bird","boat","bottle","bus","car","cat","chair",
    "cow","diningtable","dog","horse","motorbike","person","pottedplant","sheep","sofa","train","tvmonitor")
val vocColors = IntArray(vocNames.size) { id ->
    var value = id
    var rgb = 0
    for (shift in 0..7) {
        rgb = rgb or ((value and 1) shl (23-shift)) or (((value shr 1) and 1) shl (15-shift)) or
            (((value shr 2) and 1) shl (7-shift))
        value = value shr 3
    }
    rgb
}
val vocColorToClass = vocColors.withIndex().associate { it.value to it.index }

fun prepareVoc(): Path {
    val data = Files.createDirectories(Paths.get("data"))
    val target = data.resolve("VOC2012")
    val lock = data.resolve(".voc.lock")
    java.nio.channels.FileChannel.open(lock,StandardOpenOption.CREATE,StandardOpenOption.WRITE).use { channel ->
        channel.lock().use {
            if (Files.isRegularFile(target.resolve(".ready"))) return target
            val archive = data.resolve("VOCtrainval_11-May-2012.tar")
            if (!Files.isRegularFile(archive)) {
                val staged = Files.createTempFile(data,"voc-",".tar")
                try {
                    val uri = URI("https://d2l-data.s3-accelerate.amazonaws.com/VOCtrainval_11-May-2012.tar")
                    val connection = uri.toURL().openConnection().apply {
                        connectTimeout = 20000
                        readTimeout = 60000
                    }
                    val digest = MessageDigest.getInstance("SHA-1")
                    java.security.DigestInputStream(connection.getInputStream(),digest).use { input ->
                        Files.copy(input,staged,StandardCopyOption.REPLACE_EXISTING)
                    }
                    val hash = digest.digest().joinToString("") { "%02x".format(it) }
                    check(hash == "4e443f8a2eca6b1dac8a6c57641b67dd40621a49") { "VOC2012 archive checksum mismatch." }
                    Files.move(staged,archive,StandardCopyOption.REPLACE_EXISTING)
                } finally {
                    Files.deleteIfExists(staged)
                }
            }
            val extracted = Files.createTempDirectory(data,"voc-extract-")
            try {
                TarArchiveInputStream(Files.newInputStream(archive).buffered()).use { tar ->
                    while (true) {
                        val entry = tar.nextEntry ?: break
                        val relative = entry.name.removePrefix("VOCdevkit/VOC2012/")
                        if (entry.isFile && (relative.startsWith("JPEGImages/") ||
                            relative.startsWith("SegmentationClass/") || relative.startsWith("ImageSets/Segmentation/"))) {
                            val path = extracted.resolve(relative).normalize()
                            require(path.startsWith(extracted))
                            Files.createDirectories(path.parent)
                            Files.copy(tar,path)
                        }
                    }
                }
                check(Files.isRegularFile(extracted.resolve("ImageSets/Segmentation/train.txt")))
                check(Files.isRegularFile(extracted.resolve("ImageSets/Segmentation/val.txt")))
                Files.createFile(extracted.resolve(".ready"))
                Files.move(extracted,target,StandardCopyOption.ATOMIC_MOVE)
            } finally {
                if (Files.exists(extracted)) Utils.deleteQuietly(extracted)
            }
        }
    }
    return target
}

data class VocImage(val feature: BufferedImage, val label: BufferedImage)

fun vocIds(root: Path, train: Boolean): List<String> =
    Files.readAllLines(root.resolve("ImageSets/Segmentation/${if (train) "train" else "val"}.txt"))
        .map { it.trim() }.filter { it.isNotEmpty() }

fun readVocImage(root: Path,id: String): VocImage = VocImage(
    ImageIO.read(root.resolve("JPEGImages/$id.jpg").toFile()), ImageIO.read(root.resolve("SegmentationClass/$id.png").toFile())
)

fun vocCrop(sample: VocImage, height: Int, width: Int, rng: Random?): VocImage {
    val image = sample.feature
    require(image.width >= width && image.height >= height)
    val x = rng?.nextInt(image.width-width+1) ?: (image.width-width)/2
    val y = rng?.nextInt(image.height-height+1) ?: (image.height-height)/2
    return VocImage(image.getSubimage(x,y,width,height),sample.label.getSubimage(x,y,width,height))
}

fun vocLabelTensor(image: BufferedImage, manager: NDManager): NDArray {
    val pixels = image.getRGB(0,0,image.width,image.height,null,0,image.width)
    val labels = IntArray(pixels.size) { vocColorToClass[pixels[it] and 0xffffff] ?: 255 }
    return manager.create(labels,Shape(image.height.toLong(),image.width.toLong()))
}

fun vocFeatureTensor(image: BufferedImage, manager: NDManager): NDArray {
    val raw = ImageFactory.getInstance().fromImage(image).toNDArray(manager)
    return Normalize(floatArrayOf(0.485f,0.456f,0.406f),floatArrayOf(0.229f,0.224f,0.225f))
        .transform(ToTensor().transform(raw))
}

class VocDataset(
    builder: VocBuilder, val root: Path, val train: Boolean, val height: Int, val width: Int
) : RandomAccessDataset(builder) {
    private var ids = emptyList<String>()
    private val random = Random(182)

    override fun prepare(progress: Progress?) {
        ids = vocIds(root,train).filter { id ->
            ImageIO.createImageInputStream(root.resolve("JPEGImages/$id.jpg").toFile()).use { input ->
                val reader = ImageIO.getImageReaders(input).next()
                try {
                    reader.input = input
                    reader.getWidth(0) >= width && reader.getHeight(0) >= height
                } finally {
                    reader.dispose()
                }
            }
        }
        check(ids.isNotEmpty()) { "No VOC images fit the requested crop." }
    }

    override fun availableSize(): Long = ids.size.toLong()

    override fun get(manager: NDManager, index: Long): ai.djl.training.dataset.Record {
        val image = vocCrop(readVocImage(root,ids[index.toInt()]),height,width,if (train) random else null)
        return ai.djl.training.dataset.Record(NDList(vocFeatureTensor(image.feature,manager)),NDList(vocLabelTensor(image.label,manager)))
    }

}

class VocBuilder(val root: Path,val train: Boolean,val height: Int,val width: Int) : RandomAccessDataset.BaseBuilder<VocBuilder>() {
    override fun self(): VocBuilder = this
    fun build(): VocDataset = VocDataset(this,root,train,height,width)
}

fun vocDataset(root: Path, train: Boolean, height: Int, width: Int, batch: Int, limit: Long): VocDataset =
    VocBuilder(root,train,height,width).setSampling(batch,train).optLimit(limit).build().also { it.prepare() }
