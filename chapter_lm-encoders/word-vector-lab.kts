import java.nio.file.Path
import java.util.Random
import kotlin.math.*

fun wikiWordLines(path: Path, limit: Int): List<List<String>> =
    org.apache.parquet.hadoop.ParquetReader.builder<org.apache.parquet.example.data.Group>(
        org.apache.parquet.hadoop.example.GroupReadSupport(), org.apache.hadoop.fs.Path(path.toUri()))
        .withConf(org.apache.hadoop.conf.Configuration()).build().use { reader ->
            var remaining = limit
            buildList {
                while (remaining > 0) {
                    val row = reader.read() ?: break
                    val text = row.getString("text", 0).trim()
                    if (text.startsWith("= ") || text.isEmpty()) continue
                    val words = retrievalTerms(text).take(remaining)
                    if (words.isNotEmpty()) add(words)
                    remaining -= words.size
                }
            }
        }

fun cooccurrence(lines: List<IntArray>, size: Int, radius: Int): Array<DoubleArray> {
    val counts = Array(size) { DoubleArray(size) }
    for (line in lines) for (i in line.indices) {
        for (j in max(0, i-radius)..min(line.lastIndex, i+radius)) {
            if (i != j && line[i] >= 0 && line[j] >= 0) counts[line[i]][line[j]]++
        }
    }
    return counts
}

fun positivePmi(counts: Array<DoubleArray>, exponent: Double): Array<DoubleArray> {
    val row = counts.map(DoubleArray::sum)
    val column = counts.indices.map { j -> counts.sumOf { it[j] }.pow(exponent) }
    val total = column.sum()
    return Array(counts.size) { i -> DoubleArray(counts.size) { j ->
        val count = counts[i][j]
        if (count == 0.0) 0.0 else max(0.0, ln(count * total / (row[i] * column[j])))
    } }
}

fun trainSkipgram(
    lines: List<IntArray>, counts: List<Int>, width: Int, radius: Int, samples: Int
): List<FloatArray> {
    require(counts.isNotEmpty() && samples > 0)
    val random = Random(3)
    val schedule = DoubleArray(counts.size)
    var mass = 0.0
    for (i in counts.indices) {
        mass += counts[i].toDouble().pow(0.75)
        schedule[i] = mass
    }
    val words = List(counts.size) { FloatArray(width) { (random.nextGaussian() * 0.02).toFloat() } }
    val context = List(counts.size) { FloatArray(width) }
    fun update(a: Int, b: Int, label: Double) {
        val x = words[a]
        val y = context[b]
        val dot = x.indices.sumOf { x[it].toDouble() * y[it] }
        val step = (0.025 * (label - 1 / (1 + exp(-dot)))).toFloat()
        for (j in x.indices) {
            val old = x[j]
            x[j] += step * y[j]
            y[j] += step * old
        }
    }
    var steps = 0
    for (line in lines) for (i in line.indices) {
        val a = line[i]
        if (a < 0) continue
        for (j in max(0,i-radius)..min(line.lastIndex,i+radius)) {
            val b = line[j]
            if (i == j || b < 0) continue
            update(a, b, 1.0)
            repeat(5) {
                val position = schedule.binarySearch(random.nextDouble() * mass)
                update(a, if (position >= 0) position else -position - 1, 0.0)
            }
            if (++steps >= samples) return words
        }
    }
    return words
}

fun gloveSubset(path: Path, requested: Set<String>): Map<String, FloatArray> =
    java.util.zip.ZipFile(path.toFile()).use { zip ->
        val entry = zip.entries().asSequence().first { !it.isDirectory && it.name.endsWith(".txt") }
        zip.getInputStream(entry).bufferedReader().useLines { lines ->
            buildMap {
                for (line in lines) {
                    val word = line.substringBefore(' ')
                    if (word !in requested) continue
                    put(word, line.substringAfter(' ').trim().split(Regex("\\s+")).map(String::toFloat).toFloatArray())
                    if (size == requested.size) break
                }
            }
        }
    }
