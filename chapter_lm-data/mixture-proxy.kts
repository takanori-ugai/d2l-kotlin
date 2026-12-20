import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import com.google.gson.JsonObject
import com.google.gson.JsonParser
import java.nio.ByteOrder
import java.nio.ShortBuffer
import java.nio.channels.FileChannel
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.nio.file.StandardOpenOption
import java.util.Random
import org.apache.commons.compress.archivers.tar.TarArchiveInputStream
import kotlin.math.ln

data class TokenPool(val name: String, val binary: ShortBuffer, val metadata: JsonObject) {
    val count get() = binary.capacity()
    fun tokens(start: Int, n: Int) = IntArray(n) { binary.get(start + it).toInt() and 0xffff }
}

fun loadTokenPool(domain: String, archiveName: String, checksum: String, expected: JsonObject): TokenPool {
    require(domain in listOf("web", "math"))
    val path = lmArtifact(archiveName, checksum)
    val name = "$domain-20m.bin"
    val target = path.resolveSibling(name)
    if (!Files.isRegularFile(target) || fileDigest(target, "SHA-256") != expected["sha256"].asString) {
        val staging = Files.createTempFile(target.parent, ".pool-", ".part")
        try {
            TarArchiveInputStream(Files.newInputStream(path).buffered()).use { tar ->
                var found = false
                while (true) {
                    val entry = tar.nextEntry ?: break
                    if (entry.name == name && entry.isFile) {
                        Files.copy(tar, staging, StandardCopyOption.REPLACE_EXISTING)
                        found = true
                        break
                    }
                }
                check(found) { "$name is missing from $archiveName" }
            }
            check(fileDigest(staging, "SHA-256") == expected["sha256"].asString)
            Files.move(staging, target, StandardCopyOption.REPLACE_EXISTING)
        } finally {
            Files.deleteIfExists(staging)
        }
    }
    val buffer = FileChannel.open(target, StandardOpenOption.READ).use {
        check(it.size() == 2L * expected["n_tokens"].asLong)
        it.map(FileChannel.MapMode.READ_ONLY, 0, it.size()).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
    }
    return TokenPool(domain, buffer, expected)
}

class MixtureStream(private val pools: List<TokenPool>, private val weights: DoubleArray, private val length: Int, seed: Long) {
    private val rng = Random(seed)
    private val windows = pools.map { it.count / (length + 1) }
    private val starts = windows.map { rng.nextInt(it) }
    private val strides = windows.map { size ->
        fun gcd(a: Int, b: Int): Int = if (b == 0) a else gcd(b, a % b)
        (1..size).asSequence().map { 1 + rng.nextInt(size) }.firstOrNull { gcd(it, size) == 1 } ?: 1
    }
    val emitted = IntArray(pools.size)
    private var total = 0
    init {
        require(pools.size == weights.size && length > 0 && weights.all { it >= 0 } && kotlin.math.abs(weights.sum() - 1) < 1e-10)
    }
    fun next(): IntArray {
        val d = weights.indices.filter { weights[it] > 0 }.maxBy { weights[it] * (total + 1) - emitted[it] }
        check(emitted[d] < windows[d]) { "Token budget exceeded for ${pools[d].name}" }
        val offset = ((starts[d] + emitted[d].toLong() * strides[d]) % windows[d]).toInt()
        total++
        emitted[d]++
        return pools[d].tokens(offset * (length + 1), length + 1)
    }
    fun batch(scope: NDManager, batch: Int): ByteBatch {
        val rows = List(batch) { next() }
        val shape = Shape(batch.toLong(), length.toLong())
        fun tensor(shift: Int) = scope.create(IntArray(batch * length) { i ->
            rows[i / length][i % length + shift]
        }, shape)
        return ByteBatch(tensor(0), tensor(1))
    }
}

fun bitsPerByte(sumNll: Double, bytes: Long): Double {
    require(bytes > 0)
    return sumNll / (ln(2.0) * bytes)
}

fun trainMixtureProxy(scope: NDManager, pools: List<TokenPool>, weights: DoubleArray, steps: Int,
    length: Int, batch: Int, seed: Long): List<Double> = scope.newSubManager().use { run ->
    val stream = MixtureStream(pools, weights, length, seed)
    val model = ByteGPT(run, 32768, 32, 2, 2, length, seed = seed)
    val optimizer = LanguageOptimizer(model.parameters, model.embeddings, 0.001f, steps, minOf(steps / 10, 2))
    List(steps) {
        run.newSubManager().use { step ->
            val (x, y) = stream.batch(step, batch)
            val value = step.engine.newGradientCollector().use { tape ->
                val loss = tokenLosses(model.forward(x, true), y, model.vocabulary).mean()
                tape.backward(loss)
                loss.toFloatArray().single().toDouble()
            }
            optimizer.step()
            check(value.isFinite())
            value
        }
    }
}
