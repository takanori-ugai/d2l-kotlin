import java.io.DataInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Path
import java.util.zip.ZipFile

private data class NpyLayout(val dtype: String, val shape: List<Int>)

private fun DataInputStream.layout(): NpyLayout {
    check(readUnsignedByte() == 0x93 && readNBytes(5).toString(Charsets.US_ASCII) == "NUMPY")
    val major = readUnsignedByte()
    readUnsignedByte()
    val length = when (major) {
        1 -> java.lang.Short.toUnsignedInt(java.lang.Short.reverseBytes(readShort()))
        2, 3 -> Integer.reverseBytes(readInt())
        else -> error("Unsupported NumPy format version $major")
    }
    require(length in 1..65536)
    val header = readNBytes(length).toString(Charsets.UTF_8)
    check("'fortran_order': False" in header)
    val dtype = requireNotNull(Regex("'descr': '([^']+)'").find(header)).groupValues[1]
    val shape = requireNotNull(Regex("'shape': \\(([^)]*)\\)").find(header)).groupValues[1]
        .split(',').map { it.trim() }.filter(String::isNotEmpty).map(String::toInt)
    return NpyLayout(dtype, shape)
}

private fun <T> npy(path: Path, name: String, read: (DataInputStream, NpyLayout) -> T): T =
    ZipFile(path.toFile()).use { zip ->
        val entry = requireNotNull(zip.getEntry("$name.npy")) { "$name is missing from $path" }
        DataInputStream(zip.getInputStream(entry).buffered()).use { read(it, it.layout()) }
    }

fun npyStrings(path: Path, name: String): List<String> = npy(path, name) { input, meta ->
    require(meta.dtype.startsWith("<U"))
    val stride = meta.dtype.removePrefix("<U").toInt()
    val count = meta.shape.fold(1, Math::multiplyExact)
    List(count) {
        val result = StringBuilder()
        repeat(stride) {
            val cp = Integer.reverseBytes(input.readInt())
            if (cp != 0) result.appendCodePoint(cp)
        }
        result.toString()
    }
}

fun npyLongs(path: Path, name: String): LongArray = npy(path, name) { input, meta ->
    require(meta.dtype == "<i8")
    LongArray(meta.shape.fold(1, Math::multiplyExact)) { java.lang.Long.reverseBytes(input.readLong()) }
}

fun npyFloats(path: Path, name: String, limit: Int = Int.MAX_VALUE): kotlin.Pair<FloatArray, List<Int>> =
    npy(path, name) { input, meta -> readFloats(input, meta, name, limit) }

fun npyFileFloats(path: Path, limit: Int = Int.MAX_VALUE): kotlin.Pair<FloatArray, List<Int>> =
    DataInputStream(java.nio.file.Files.newInputStream(path).buffered()).use { input ->
        readFloats(input, input.layout(), path.fileName.toString(), limit)
    }

private fun readFloats(
    input: DataInputStream, meta: NpyLayout, name: String, limit: Int
): kotlin.Pair<FloatArray, List<Int>> {
    val bytes = when (meta.dtype) {
        "<f2" -> 2
        "<f4" -> 4
        "<f8" -> 8
        else -> error("Unsupported NumPy array type ${meta.dtype}")
    }
    require(meta.shape.isNotEmpty() && limit > 0)
    val shape = listOf(minOf(limit, meta.shape.first())) + meta.shape.drop(1)
    val n = shape.fold(1, Math::multiplyExact)
    val count = Math.multiplyExact(n, bytes)
    val raw = input.readNBytes(count)
    check(raw.size == count) { "Truncated NumPy array $name" }
    val buffer = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
    val values = FloatArray(n) {
        when (bytes) {
            2 -> java.lang.Float.float16ToFloat(buffer.short)
            4 -> buffer.float
            else -> buffer.double.toFloat()
        }
    }
    return values to shape
}
