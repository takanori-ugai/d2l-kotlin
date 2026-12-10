import com.google.gson.JsonObject
import com.google.gson.JsonParser
import java.io.DataInputStream
import java.io.DataOutputStream
import java.nio.file.Files
import java.nio.file.Path
import kotlin.math.*

data class TensorEntry(val name: String, val dtype: String, val shape: LongArray, val begin: Long, val end: Long) {
    val elements get() = shape.fold(1L, Math::multiplyExact)
}

data class TensorHeader(val dataStart: Long, val entries: List<TensorEntry>)
fun tensorHeader(path: Path): TensorHeader = DataInputStream(Files.newInputStream(path).buffered()).use { input ->
    val length = java.lang.Long.reverseBytes(input.readLong())
    require(length in 2..100_000_000)
    val bytes = input.readNBytes(length.toInt())
    require(bytes.size.toLong() == length)
    val header = JsonParser.parseString(bytes.toString(Charsets.UTF_8)).asJsonObject
    val widths = mapOf("F32" to 4, "F16" to 2, "BF16" to 2, "F64" to 8,
        "I64" to 8, "I32" to 4, "I16" to 2, "I8" to 1, "U8" to 1, "BOOL" to 1)
    val entries = header.entrySet().filter { it.key != "__metadata__" }.map { (name, value) ->
        val v = value.asJsonObject
        val offsets = v.getAsJsonArray("data_offsets")
        val shape = v.getAsJsonArray("shape").map { it.asLong }.toLongArray()
        val dtype = v["dtype"].asString
        require(shape.all { it >= 0 } && offsets.size() == 2)
        TensorEntry(name, dtype, shape, offsets[0].asLong, offsets[1].asLong).also { tensor ->
            require(tensor.begin >= 0 && tensor.end >= tensor.begin)
            require(tensor.end - tensor.begin == Math.multiplyExact(tensor.elements, widths.getValue(dtype).toLong()))
        }
    }.sortedWith(compareBy<TensorEntry> { it.begin }.thenBy { it.end })
    var end = 0L
    for (tensor in entries) {
        require(tensor.begin == end)
        end = tensor.end
    }
    require(8 + length + end == Files.size(path))
    TensorHeader(8 + length, entries)
}

fun writeFloatCheckpoint(path: Path, parameters: Map<String, ai.djl.ndarray.NDArray>) {
    val header = JsonObject()
    var offset = 0L
    for ((name, parameter) in parameters) {
        val end = offset + parameter.size() * 4
        header.add(name, JsonParser.parseString("""{"dtype":"F32","shape":${parameter.shape.shape.toList()},"data_offsets":[$offset,$end]}"""))
        offset = end
    }
    val json = header.toString().toByteArray(Charsets.UTF_8)
    val alignment = (8 - json.size % 8) % 8
    DataOutputStream(Files.newOutputStream(path).buffered()).use { output ->
        output.writeLong(java.lang.Long.reverseBytes((json.size + alignment).toLong()))
        output.write(json)
        repeat(alignment) { output.writeByte(32) }
        for (parameter in parameters.values) for (value in parameter.toFloatArray()) {
            output.writeInt(Integer.reverseBytes(value.toRawBits()))
        }
    }
}

fun loadFloatCheckpoint(path: Path, parameters: Map<String, ai.djl.ndarray.NDArray>): Int {
    val header = tensorHeader(path)
    require(header.entries.map { it.name }.toSet() == parameters.keys)
    for (entry in header.entries) {
        val parameter = parameters.getValue(entry.name)
        require(entry.dtype == "F32" && entry.shape.contentEquals(parameter.shape.shape))
    }
    DataInputStream(Files.newInputStream(path).buffered()).use { input ->
        input.skipNBytes(header.dataStart)
        for (entry in header.entries) {
            val values = FloatArray(entry.elements.toInt()) { Float.fromBits(Integer.reverseBytes(input.readInt())) }
            parameters.getValue(entry.name).set(values)
        }
    }
    return header.entries.size
}

fun kvBytes(batch: Long, sequence: Long, layers: Long, heads: Long, headWidth: Long, elementBytes: Long): Long {
    require(listOf(batch, sequence, layers, heads, headWidth, elementBytes).all { it > 0 })
    return listOf(batch, sequence, layers, heads, headWidth, elementBytes).fold(2L, Math::multiplyExact)
}

fun sampleLogits(logits: FloatArray, temperature: Double, topP: Double, random: java.util.Random): Int {
    require(logits.isNotEmpty() && temperature >= 0 && topP > 0 && topP <= 1)
    val order = logits.indices.sortedByDescending { logits[it] }
    if (temperature == 0.0) return order.first()
    val weights = order.map { exp((logits[it] - logits[order.first()]) / temperature) }
    val total = weights.sum()
    var mass = 0.0
    var prefix = 0
    while (prefix < weights.size && mass < total * topP) mass += weights[prefix++]
    var draw = random.nextDouble() * mass
    for (j in 0 until prefix) {
        draw -= weights[j]
        if (draw <= 0) return order[j]
    }
    return order[prefix - 1]
}
