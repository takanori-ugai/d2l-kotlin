import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import ai.djl.training.dataset.ArrayDataset
import jp.live.ugai.d2j.timemachine.Vocab
import java.net.URI
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.HexFormat
import java.util.zip.GZIPInputStream
import java.util.zip.ZipFile
import org.apache.commons.compress.archivers.tar.TarArchiveInputStream

val textDataDirectory: Path = Path.of(System.getenv("D2L_NLP_DATA") ?: "../data")
val textLimit: Int = (System.getenv("D2L_NLP_LIMIT")?.toInt() ?: Int.MAX_VALUE).also { require(it >= 3) }

data class Review(val text: String, val label: Int)
data class InferenceExample(val premise: String, val hypothesis: String, val label: Int)
data class TextClassificationData(val train: ArrayDataset, val test: ArrayDataset, val vocab: Vocab)

private fun sha1(path: Path): String {
    val digest = MessageDigest.getInstance("SHA-1")
    Files.newInputStream(path).use { input ->
        val buffer = ByteArray(64 * 1024)
        while (true) {
            val count = input.read(buffer)
            if (count < 0) break
            digest.update(buffer, 0, count)
        }
    }
    return HexFormat.of().formatHex(digest.digest())
}

private fun downloadTextArchive(directory: Path, url: String, fileName: String, expected: String): Path {
    val target = directory.resolve(fileName)
    if (Files.isRegularFile(target) && sha1(target) == expected) return target
    Files.createDirectories(directory)
    val temporary = Files.createTempFile(directory, ".$fileName-", ".part")
    try {
        val connection = URI.create(url).toURL().openConnection()
        connection.connectTimeout = 15_000
        connection.readTimeout = 30_000
        connection.getInputStream().use { Files.copy(it, temporary, StandardCopyOption.REPLACE_EXISTING) }
        check(sha1(temporary) == expected) { "Unexpected checksum for $url" }
        Files.move(temporary, target, StandardCopyOption.REPLACE_EXISTING)
        return target
    } finally {
        Files.deleteIfExists(temporary)
    }
}

private val words = Regex("\\s+")
fun wordTokens(text: String): List<String> = text.trim().split(words).filter(String::isNotEmpty)

fun readImdb(directory: Path, training: Boolean, limit: Int = textLimit): List<Review> {
    val split = if (training) "train" else "test"
    val root = directory.resolve("aclImdb").resolve(split)
    val classes = listOf("pos" to 1, "neg" to 0)
    val positiveLimit = limit / 2 + limit % 2
    if (classes.all { Files.isDirectory(root.resolve(it.first)) }) {
        return classes.flatMap { (label, index) ->
            val maximum = if (index == 1) positiveLimit else limit / 2
            Files.list(root.resolve(label)).use { paths ->
                paths.filter { Files.isRegularFile(it) && it.fileName.toString().endsWith(".txt") }
                    .sorted().limit(maximum.toLong()).map { Review(Files.readString(it).replace("\n", ""), index) }.toList()
            }
        }
    }

    val archive = downloadTextArchive(directory, "https://d2l-data.s3-accelerate.amazonaws.com/aclImdb_v1.tar.gz",
        "aclImdb_v1.tar.gz", "01ada507287d82875905620988597833ad4e0903")
    val positive = mutableListOf<Review>()
    val negative = mutableListOf<Review>()
    TarArchiveInputStream(GZIPInputStream(Files.newInputStream(archive))).use { tar ->
        val positivePrefix = "aclImdb/$split/pos/"
        val negativePrefix = "aclImdb/$split/neg/"
        while (positive.size < positiveLimit || negative.size < limit / 2) {
            val entry = tar.nextTarEntry ?: break
            if (!entry.isFile || !entry.name.endsWith(".txt")) continue
            when {
                positive.size < positiveLimit && entry.name.startsWith(positivePrefix) ->
                    positive.add(Review(tar.readBytes().toString(Charsets.UTF_8).replace("\n", ""), 1))
                negative.size < limit / 2 && entry.name.startsWith(negativePrefix) ->
                    negative.add(Review(tar.readBytes().toString(Charsets.UTF_8).replace("\n", ""), 0))
            }
        }
    }
    return positive + negative
}

private val snliLabels = mapOf("entailment" to 0, "contradiction" to 1, "neutral" to 2)
fun readSnli(directory: Path, training: Boolean, limit: Int = textLimit): List<InferenceExample> {
    val name = if (training) "snli_1.0_train.txt" else "snli_1.0_test.txt"
    fun clean(text: String) = text.replace("(", "").replace(")", "").replace(words, " ").trim()
    fun parse(rows: Sequence<String>) = rows.drop(1).mapNotNull { line ->
        val fields = line.split('\t', limit = 4)
        val label = snliLabels[fields.first()]
        if (label == null || fields.size < 3) null else InferenceExample(clean(fields[1]), clean(fields[2]), label)
    }.take(limit).toList()

    val file = directory.resolve("snli_1.0").resolve(name)
    if (Files.isRegularFile(file)) return Files.newBufferedReader(file).use { parse(it.lineSequence()) }

    val archive = downloadTextArchive(directory, "https://nlp.stanford.edu/projects/snli/snli_1.0.zip",
        "snli_1.0.zip", "9fcde07509c7e87ec61c640c1b2753d9041758e4")
    return ZipFile(archive.toFile()).use { zip ->
        val entry = checkNotNull(zip.getEntry("snli_1.0/$name")) { "Missing SNLI split $name" }
        zip.getInputStream(entry).bufferedReader().use { parse(it.lineSequence()) }
    }
}

fun paddedTokens(scope: NDManager, tokens: List<List<String>>, vocab: Vocab, steps: Int) = run {
    require(tokens.isNotEmpty() && steps > 0)
    val pad = vocab.getIdx("<pad>")
    val ids = IntArray(Math.multiplyExact(tokens.size, steps)) { pad }
    for ((row, words) in tokens.withIndex()) {
        for (i in 0 until minOf(words.size, steps)) ids[row * steps + i] = vocab.getIdx(words[i])
    }
    scope.create(ids, Shape(tokens.size.toLong(), steps.toLong()))
}

fun imdbDataset(scope: NDManager, tokens: List<List<String>>, labels: IntArray, vocab: Vocab,
    batchSize: Int, steps: Int, training: Boolean): ArrayDataset =
    ArrayDataset.Builder().setData(paddedTokens(scope, tokens, vocab, steps)).optLabels(scope.create(labels))
        .setSampling(batchSize, training).build()

fun loadImdb(scope: NDManager, batchSize: Int, steps: Int = 500, directory: Path = textDataDirectory): TextClassificationData {
    val training = readImdb(directory, true)
    val test = readImdb(directory, false)
    val trainingTokens = training.map { wordTokens(it.text) }
    val vocab = Vocab(trainingTokens, 5, listOf("<pad>"))
    val trainIterator = imdbDataset(scope, trainingTokens, training.map(Review::label).toIntArray(), vocab, batchSize, steps, true)
    val testIterator = imdbDataset(scope, test.map { wordTokens(it.text) }, test.map(Review::label).toIntArray(),
        vocab, batchSize, steps, false)
    return TextClassificationData(trainIterator, testIterator, vocab)
}

class SnliDataset(scope: NDManager, rows: List<InferenceExample>, steps: Int, batchSize: Int, training: Boolean,
    trainingVocab: Vocab? = null) {
    private val premises = rows.map { wordTokens(it.premise) }
    private val hypotheses = rows.map { wordTokens(it.hypothesis) }
    val vocab = trainingVocab ?: Vocab(premises + hypotheses, 5, listOf("<pad>"))
    val data: ArrayDataset = ArrayDataset.Builder()
        .setData(paddedTokens(scope, premises, vocab, steps), paddedTokens(scope, hypotheses, vocab, steps))
        .optLabels(scope.create(rows.map(InferenceExample::label).toIntArray()))
        .setSampling(batchSize, training).build()
}

fun loadSnli(scope: NDManager, batchSize: Int, steps: Int = 50, directory: Path = textDataDirectory): TextClassificationData {
    val training = SnliDataset(scope, readSnli(directory, true), steps, batchSize, true)
    val test = SnliDataset(scope, readSnli(directory, false), steps, batchSize, false, training.vocab)
    return TextClassificationData(training.data, test.data, training.vocab)
}

fun loadGlove100(scope: NDManager, vocab: Vocab, directory: Path = textDataDirectory): ai.djl.ndarray.NDArray {
    val file = "glove.6B.100d.zip"
    val archive = downloadTextArchive(directory, "https://d2l-data.s3-accelerate.amazonaws.com/$file",
        file, "cd43bfb07e44e6f27cbcc7bc9ae3d80284fdaf5a")
    val values = FloatArray(vocab.length() * 100)
    ZipFile(archive.toFile()).use { zip ->
        val entry = zip.entries().asSequence().single { it.name.substringAfterLast('/') == "vec.txt" }
        zip.getInputStream(entry).bufferedReader().useLines { lines ->
            for (line in lines) {
                val boundary = line.indexOf(' ')
                if (boundary < 0) continue
                val token = line.substring(0, boundary)
                val index = vocab.tokenToIdx[token] ?: continue
                if (index == vocab.unk || token == "<pad>") continue
                val components = wordTokens(line.substring(boundary + 1))
                require(components.size == 100) { "GloVe vector for $token has ${components.size} components" }
                for ((i, value) in components.withIndex()) values[index * 100 + i] = value.toFloat()
            }
        }
    }
    return scope.create(values, Shape(vocab.length().toLong(), 100))
}
