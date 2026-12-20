import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import java.io.ByteArrayOutputStream
import java.net.URI
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.HexFormat
import java.util.Random
import org.apache.hadoop.conf.Configuration
import org.apache.parquet.example.data.Group
import org.apache.parquet.hadoop.ParquetReader
import org.apache.parquet.hadoop.example.GroupReadSupport

fun transformerSetting(name: String, default: Int): Int =
    (System.getenv("D2L_TRANSFORMER_$name")?.toInt() ?: default).also { require(it > 0) }

private fun sha1(path: Path): String {
    val digest = MessageDigest.getInstance("SHA-1")
    Files.newInputStream(path).use { input ->
        val bytes = ByteArray(64 * 1024)
        while (true) {
            val count = input.read(bytes)
            if (count < 0) break
            digest.update(bytes, 0, count)
        }
    }
    return HexFormat.of().formatHex(digest.digest())
}

fun languageAsset(uri: URI, directory: Path, expectedSha1: String): Path {
    Files.createDirectories(directory)
    val target = directory.resolve(Path.of(uri.path).fileName)
    if (Files.isRegularFile(target) && sha1(target) == expectedSha1) return target
    val temporary = Files.createTempFile(directory, ".download-", ".part")
    try {
        val connection = uri.toURL().openConnection().apply { connectTimeout = 30_000; readTimeout = 60_000 }
        connection.getInputStream().use { Files.copy(it, temporary, StandardCopyOption.REPLACE_EXISTING) }
        check(sha1(temporary) == expectedSha1) { "Checksum mismatch for $uri" }
        Files.move(temporary, target, StandardCopyOption.REPLACE_EXISTING)
        return target
    } finally {
        Files.deleteIfExists(temporary)
    }
}

private fun wikiText(split: String, checksum: String, limit: Int): ByteArray {
    val directory = Path.of(System.getenv("D2L_WIKITEXT_DATA") ?: "../data/wikitext-103")
    val path = languageAsset(URI.create(
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/$split.parquet"), directory, checksum)
    val bytes = ByteArrayOutputStream()
    val source = org.apache.hadoop.fs.Path(path.toUri())
    ParquetReader.builder<Group>(GroupReadSupport(), source).withConf(Configuration()).build().use { reader ->
        while (bytes.size() < limit) {
            val line = reader.read()?.getString("text", 0)?.toByteArray(Charsets.UTF_8) ?: break
            bytes.write(line, 0, minOf(line.size, limit - bytes.size()))
        }
    }
    return bytes.toByteArray()
}

data class ByteBatch(val inputs: NDArray, val targets: NDArray)
class WikiBytes(
    val batchSize: Int,
    val length: Int,
    trainLimit: Int = transformerSetting("TRAIN_BYTES", Int.MAX_VALUE),
    validationLimit: Int = transformerSetting("VALIDATION_BYTES", Int.MAX_VALUE)
) {
    val vocabulary = 256
    val train = wikiText("train-00000-of-00002", "3cbc792dfc0eeedf8d7333acdc15a9f536032d9a",
        trainLimit)
    val validation = wikiText("validation-00000-of-00001", "49d15019b0476afc752bd5f010b5a2aab2de89ca",
        validationLimit)
    init { require(train.size > length && validation.size > length && batchSize > 0) }

    fun windows(scope: NDManager, corpus: ByteArray, starts: IntArray, windowLength: Int = length): ByteBatch {
        require(windowLength > 0 && starts.all { it in 0 until corpus.size - windowLength })
        val shape = Shape(starts.size.toLong(), windowLength.toLong())
        fun tensor(shift: Int) = scope.create(IntArray(starts.size * windowLength) { i ->
            corpus[starts[i / windowLength] + i % windowLength + shift].toInt() and 255
        }, shape)
        return ByteBatch(tensor(0), tensor(1))
    }
    fun training(scope: NDManager, rng: Random): ByteBatch =
        windows(scope, train, IntArray(batchSize) { rng.nextInt(train.size - length) })
    fun validationStarts() = (0 until validation.size - length step length).chunked(batchSize)
    fun encode(text: String) = text.toByteArray(Charsets.UTF_8).map { it.toInt() and 255 }.toIntArray()
    fun decode(ids: IntArray) = ByteArray(ids.size) { ids[it].toByte() }.toString(Charsets.UTF_8)
}
