import com.github.jfasttext.JFastText
import com.google.gson.GsonBuilder
import com.google.gson.JsonObject
import com.google.gson.JsonParser
import java.io.ByteArrayOutputStream
import java.io.EOFException
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.URI
import java.nio.ByteBuffer
import java.nio.charset.Charset
import java.nio.charset.CodingErrorAction
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.text.Normalizer
import java.util.HexFormat
import java.util.Locale
import java.util.zip.CRC32
import java.util.zip.GZIPInputStream
import java.util.zip.GZIPOutputStream
import java.util.zip.Inflater
import org.apache.hadoop.conf.Configuration
import org.apache.parquet.example.data.Group
import org.apache.parquet.hadoop.ParquetReader
import org.apache.parquet.hadoop.example.GroupReadSupport
import org.jsoup.Jsoup
import org.jsoup.nodes.Document
import org.jsoup.parser.Parser
import kotlin.math.exp

fun digestBytes(bytes: ByteArray, algorithm: String = "SHA-256") =
    HexFormat.of().formatHex(MessageDigest.getInstance(algorithm).digest(bytes))

fun pinnedDownload(file: String, url: String, algorithm: String, hash: String): Path {
    Files.createDirectories(lmArtifactDirectory)
    val destination = lmArtifactDirectory.resolve(file)
    if (Files.isRegularFile(destination) && fileDigest(destination, algorithm) == hash) return destination
    check(System.getenv("D2L_OFFLINE") != "1") { "No checksum-verified copy of $file" }
    val staging = Files.createTempFile(lmArtifactDirectory, ".crawl-", ".part")
    try {
        val connection = URI.create(url).toURL().openConnection().apply { connectTimeout = 15_000; readTimeout = 60_000 }
        connection.getInputStream().use { Files.copy(it, staging, StandardCopyOption.REPLACE_EXISTING) }
        check(fileDigest(staging, algorithm) == hash) { "Checksum mismatch for $file" }
        Files.move(staging, destination, StandardCopyOption.REPLACE_EXISTING)
        return destination
    } finally { Files.deleteIfExists(staging) }
}

fun pinnedWarc(spec: JsonObject, bytes: Int): Path {
    val size = spec["block_bytes"].asInt
    val hashes = spec.getAsJsonArray("block_sha256").map { it.asString }
    require(bytes in size..spec["n_bytes"].asInt && bytes % size == 0)
    Files.createDirectories(lmArtifactDirectory)
    val target = lmArtifactDirectory.resolve("cc-prefix-${bytes / (1 shl 20)}m.gz")
    fun valid(path: Path): Boolean = Files.isRegularFile(path) && Files.size(path) == bytes.toLong() &&
        Files.newInputStream(path).buffered().use { reader ->
            (0 until bytes / size).all { digestBytes(reader.readNBytes(size)) == hashes[it] }
        }
    if (!valid(target)) {
        check(System.getenv("D2L_OFFLINE") != "1") { "No verified WARC range at $target" }
        val temporary = Files.createTempFile(lmArtifactDirectory, ".warc-", ".part")
        try {
            Files.newOutputStream(temporary).buffered().use { out ->
                for (i in 0 until bytes / size) {
                    val start = i * size
                    val limit = start + size - 1
                    val connection = (URI.create(spec["url"].asString).toURL().openConnection() as HttpURLConnection).apply {
                        connectTimeout = 15_000; readTimeout = 60_000
                        setRequestProperty("Range", "bytes=$start-$limit")
                    }
                    try {
                        check(connection.responseCode == 206) { "The WARC host did not return a byte range" }
                        val block = connection.inputStream.use { it.readNBytes(size + 1) }
                        check(block.size == size && digestBytes(block) == hashes[i]) { "Invalid WARC block $i" }
                        out.write(block)
                    } finally { connection.disconnect() }
                }
            }
            Files.move(temporary, target, StandardCopyOption.REPLACE_EXISTING)
        } finally { Files.deleteIfExists(temporary) }
    }
    return target
}

data class GzipMember(val offset: Int, val compressed: Int, val raw: ByteArray)

fun gzipMembers(data: ByteArray, stats: MutableMap<String, Int>): Sequence<GzipMember> = sequence {
    fun byte(i: Int): Int {
        if (i >= data.size) throw EOFException()
        return data[i].toInt() and 255
    }
    fun short(i: Int) = byte(i) or (byte(i + 1) shl 8)
    fun word(i: Int) = (0..3).fold(0L) { value, j -> value or (byte(i + j).toLong() shl (8 * j)) }
    var cursor = 0
    val buffer = ByteArray(65536)
    while (cursor < data.size) {
        val start = cursor
        try {
            check(short(cursor) == 0x8b1f && byte(cursor + 2) == 8) { "Invalid GZIP member at $cursor" }
            val flags = byte(cursor + 3)
            cursor += 10
            if (flags and 4 != 0) cursor += 2 + short(cursor)
            if (flags and 8 != 0) while (byte(cursor++) != 0) {}
            if (flags and 16 != 0) while (byte(cursor++) != 0) {}
            if (flags and 2 != 0) cursor += 2
            if (cursor >= data.size) throw EOFException()
            val inflater = Inflater(true)
            val out = ByteArrayOutputStream()
            try {
                inflater.setInput(data, cursor, data.size - cursor)
                while (!inflater.finished()) {
                    val n = inflater.inflate(buffer)
                    if (n == 0 && !inflater.finished()) throw EOFException()
                    out.write(buffer, 0, n)
                }
                cursor += inflater.bytesRead.toInt()
            } finally { inflater.end() }
            val raw = out.toByteArray()
            val crc = CRC32().apply { update(raw) }
            check(word(cursor) == crc.value && word(cursor + 4) == raw.size.toLong()) { "Invalid GZIP trailer at $start" }
            cursor += 8
            yield(GzipMember(start, cursor - start, raw))
        } catch (_: EOFException) {
            stats.merge("truncated", 1, Int::plus)
            break
        }
    }
}

data class CrawlRecord(val id: String, val kind: String, val url: String, val date: String,
    val status: Int?, val mime: String?, val offset: Int, val length: Int, val headers: Map<String, String>,
    val http: Map<String, String>, val body: ByteArray)

private fun headerEnd(raw: ByteArray, start: Int): Int {
    for (i in start until raw.size - 3) {
        if (raw[i] == 13.toByte() && raw[i + 1] == 10.toByte() && raw[i + 2] == 13.toByte() && raw[i + 3] == 10.toByte()) return i
    }
    error("Missing WARC or HTTP header terminator")
}

fun parseCrawl(member: GzipMember): CrawlRecord {
    val data = member.raw
    val boundary = headerEnd(data, 0)
    fun lines(start: Int, end: Int) = data.copyOfRange(start, end).toString(Charsets.ISO_8859_1).split("\r\n")
    fun headers(lines: List<String>) = lines.drop(1).mapNotNull {
        val i = it.indexOf(':')
        if (i <= 0) null else it.substring(0, i).lowercase(Locale.ROOT) to it.substring(i + 1).trim()
    }.toMap()

    val warc = headers(lines(0, boundary))
    val content = boundary + 4
    val end = Math.addExact(content, warc.getValue("content-length").toInt())
    require(end <= data.size)
    val kind = warc.getValue("warc-type")
    val httpEnd = if (kind == "response") runCatching { headerEnd(data, content) }.getOrNull()?.takeIf { it + 4 <= end } else null
    val httpLines = httpEnd?.let { lines(content, it) }.orEmpty()
    val http = headers(httpLines)
    val status = httpLines.firstOrNull()?.split(' ')?.getOrNull(1)?.toIntOrNull()
    return CrawlRecord(warc.getValue("warc-record-id"), kind, warc["warc-target-uri"].orEmpty(),
        warc["warc-date"].orEmpty(), status, http["content-type"]?.substringBefore(';')?.trim()?.lowercase(Locale.ROOT),
        member.offset, member.compressed, warc, http, data.copyOfRange(httpEnd?.plus(4) ?: content, end))
}

fun crawlRecords(data: ByteArray, stats: MutableMap<String, Int>): Sequence<CrawlRecord> = gzipMembers(data, stats).map {
    parseCrawl(it).also { record -> stats.merge(record.kind, 1, Int::plus) }
}

data class DecodedHtml(val text: String, val source: String)
private val charsetTag = Regex("charset\\s*=\\s*[\"']?([A-Za-z0-9._-]+)", RegexOption.IGNORE_CASE)
fun decodePage(record: CrawlRecord): DecodedHtml {
    val body = record.body
    fun encoding(s: String?) = s?.let { charsetTag.find(it)?.groupValues?.get(1) }?.let { runCatching { Charset.forName(it) }.getOrNull() }
    val http = encoding(record.http["content-type"])
    val html = encoding(body.copyOfRange(0, minOf(body.size, 8192)).toString(Charsets.ISO_8859_1))
    return when {
        http != null -> DecodedHtml(body.toString(http), "header")
        html != null -> DecodedHtml(body.toString(html), "meta")
        else -> {
            val utf8 = runCatching {
                Charsets.UTF_8.newDecoder().onMalformedInput(CodingErrorAction.REPORT).decode(ByteBuffer.wrap(body)).toString()
            }.getOrNull()
            if (utf8 != null) DecodedHtml(utf8, "utf-8") else DecodedHtml(body.toString(Charset.forName("windows-1252")), "fallback")
        }
    }
}

private val spaces = Regex("\\s+")
fun normalizedText(s: String) = s.trim().replace(spaces, " ")
fun noSpaces(s: String) = s.replace(spaces, "")
private val blockTags = ("p div li td th tr pre h1 h2 h3 h4 h5 h6 section article main blockquote ul ol table header footer nav aside form").split(' ').toSet()

fun naiveExtract(html: String): String? {
    val strip = Regex("<!--.*?-->|<(head|script|style|noscript|template)\\b.*?</\\1\\s*>", setOf(RegexOption.DOT_MATCHES_ALL, RegexOption.IGNORE_CASE))
    val tags = Regex("<(/?)([A-Za-z][\\w:-]*)[^>]*>|(<|[^<]+)")
    val blocks = mutableListOf<kotlin.Pair<String, Int>>()
    val parts = StringBuilder()
    var linkSize = 0
    var links = 0
    var pre = 0
    fun flush() {
        val raw = parts.toString()
        val text = if (pre > 0) raw.trim('\n').lineSequence().joinToString("\n") { it.trimEnd() } else normalizedText(raw)
        if (text.isNotBlank()) blocks.add(text to minOf(linkSize, text.length))
        parts.clear()
        linkSize = 0
    }
    for (match in tags.findAll(html.replace(strip, " "))) {
        val (close, tag, data) = match.destructured
        if (data.isNotEmpty()) {
            val text = Parser.unescapeEntities(data, false)
            parts.append(text)
            if (links > 0) linkSize += text.trim().length
        } else when (val name = tag.lowercase(Locale.ROOT)) {
            in blockTags -> {
                flush()
                if (name == "pre") pre = maxOf(0, pre + if (close.isEmpty()) 1 else -1)
            }
            "a" -> links = maxOf(0, links + if (close.isEmpty()) 1 else -1)
            "br" -> parts.append('\n')
        }
    }
    flush()
    fun dense(i: Int) = blocks[i].first.length >= 15 && blocks[i].second <= 0.33 * blocks[i].first.length
    val keep = blocks.indices.filter { dense(it) && blocks[it].first.length >= 40 }.flatMap { i ->
        (i - 2..i + 2).filter { it in blocks.indices && dense(it) }
    }.toSortedSet()
    return keep.joinToString("\n") { blocks[it].first }.ifBlank { null }
}

fun cleanHtml(html: String): Document = Jsoup.parse(html).apply {
    select("script,style,noscript,template,nav,aside,header,footer,form,[role=navigation]").remove()
}

fun htmlExtract(html: String, semantic: Boolean): String? {
    val body = cleanHtml(html).body()
    val main = if (semantic) body.selectFirst("main,article,[role=main]") ?: body else body
    val blocks = main.select("h1,h2,h3,h4,h5,h6,p,li,pre,td,th,blockquote,math")
    val text = blocks.filter { element -> element.parents().none { it != main && it.tagName() in setOf("li", "pre", "blockquote", "math") } }
        .map { if (it.tagName() == "pre") it.wholeText().trim('\n') else it.text().trim() }.filter(String::isNotBlank)
    return text.joinToString("\n").ifBlank { main.text().ifBlank { null } }
}

fun grams(text: String, n: Int = 5) = noSpaces(text).windowedSequence(n).toHashSet()
fun ngramF1(a: String, b: String): Double {
    val x = grams(a)
    val y = grams(b)
    return if (x.size + y.size == 0) 0.0 else 2.0 * x.count { it in y } / (x.size + y.size)
}

class PageStructure(html: String) {
    private val document = cleanHtml(html)
    private val items = mapOf(
        "code" to document.select("pre").flatMap { it.wholeText().lines() },
        "table" to document.select("td,th").map { it.text() },
        "math" to document.select("math").map { it.text() }
    ).mapValues { (_, values) -> values.map(::noSpaces).filter(String::isNotBlank) }
    private val prose = grams(document.select("p").text())
    private val content = document.select("p,pre,td,th,h1,h2,h3,math").map { noSpaces(it.text()) }.toSet()

    fun recall(extracted: String?): Map<String, Double> {
        val flat = noSpaces(extracted.orEmpty())
        val output = items.mapNotNull { (name, values) ->
            if (values.isEmpty()) null else name to (values.count { it in flat }.toDouble() / values.size)
        }.toMap().toMutableMap()
        if (prose.isNotEmpty()) {
            val actual = grams(flat)
            output["prose"] = actual.count { it in prose }.toDouble() / prose.size
        }
        val textLines = extracted.orEmpty().lineSequence().map(::noSpaces).toList()
        val characters = textLines.sumOf(String::length)
        if (characters > 0) output["precision"] = textLines.filter { it in content }.sumOf(String::length).toDouble() / characters
        return output
    }
}

class CrawlLanguage(model: Path) {
    private val fastText = JFastText().apply { loadModel(model.toString()) }
    fun detect(text: String, k: Int = 1): List<kotlin.Pair<String, Double>> =
        fastText.predictProba(normalizedText(text), k).orEmpty().map {
            it.label.removePrefix("__label__") to exp(it.logProb.toDouble())
        }
}

private val emails = Regex("\\b[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\\.)+[A-Za-z]{2,}\\b")
private val addresses = Regex("(?<![\\w.:])(?:(?:\\d{1,3}\\.){3}\\d{1,3}|(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4})(?![\\w:]|\\.\\d)")
fun isPublic(ip: String): Boolean {
    if (':' !in ip) {
        val a = ip.split('.').map { it.toIntOrNull() ?: return false }
        if (a.size != 4 || a.any { it !in 0..255 } || ip.split('.').any { it.length > 1 && it.startsWith('0') }) return false
        val (x, y, z) = a
        return x in 1..223 && x != 10 && x != 127 && !(x == 100 && y in 64..127) &&
            !(x == 169 && y == 254) && !(x == 172 && y in 16..31) &&
            !(x == 192 && (y == 168 || y == 0 && z in listOf(0, 2))) &&
            !(x == 198 && (y in 18..19 || y == 51 && z == 100)) && !(x == 203 && y == 0 && z == 113)
    }
    val address = runCatching { InetAddress.getByName(ip) }.getOrNull() ?: return false
    val bytes = address.address
    if (bytes.size != 16) return isPublic(address.hostAddress)
    val a = bytes[0].toInt() and 255
    val b = bytes[1].toInt() and 255
    val documentation = a == 0x20 && b == 1 && bytes[2] == 0x0d.toByte() && bytes[3] == 0xb8.toByte()
    return (a and 0xe0) == 0x20 && !documentation && !address.isMulticastAddress
}

data class Scrubbed(val text: String, val emailCount: Int, val ipCount: Int)
fun scrub(text: String): Scrubbed {
    var email = 0
    var ip = 0
    val masked = emails.replace(text) { email++; "<EMAIL>" }
    return Scrubbed(addresses.replace(masked) { if (isPublic(it.value)) { ip++; "<IP>" } else it.value }, email, ip)
}

fun readFineWeb(path: Path): Map<String, String> {
    val reader = ParquetReader.builder<Group>(GroupReadSupport(), org.apache.hadoop.fs.Path(path.toUri()))
        .withConf(Configuration()).build()
    return reader.use {
        buildMap {
            while (true) {
                val row = reader.read() ?: break
                put(row.getString("id", 0), row.getString("text", 0))
            }
        }
    }
}

data class LocalDocument(val id: String, val url: String, val date: String, val offset: Int, val length: Int,
    val text: String, val lang: String, val score: Double)

fun docsHash(rows: List<kotlin.Pair<String, String>>): String = digestBytes(rows.sortedBy { it.first }.joinToString("") {
    "${it.first}\t${digestBytes(it.second.toByteArray(Charsets.UTF_8))}\n"
}.toByteArray(Charsets.UTF_8))

data class CrawlStage(val name: String, val implementation: String, val input: Int, val output: Int,
    val drops: Map<String, Int>, val inHash: String, val outHash: String) {
    init { require(input == output + drops.values.sum()) }
}

class CrawlManifest(val name: String, val source: String, val stages: List<CrawlStage>) {
    private val gson = GsonBuilder().disableHtmlEscaping().create()
    fun canonical(): String = gson.toJson(sortedMapOf("name" to name, "schema" to "d2l-corpus/1",
        "sources" to listOf(sortedMapOf("id" to "commoncrawl", "uri" to source)),
        "stages" to stages.map { sortedMapOf("name" to it.name, "impl" to it.implementation, "n_in" to it.input,
            "n_out" to it.output, "drops" to it.drops.toSortedMap(), "in_hash" to it.inHash, "out_hash" to it.outHash) }))
    fun card(): String = "# Dataset card: $name\n\nSource: $source\n\n" + stages.joinToString("\n") {
        "${it.name}: ${it.input} in, ${it.output} out; drops ${it.drops}"
    }
}

fun writeCrawlIndex(path: Path, docs: List<LocalDocument>) {
    val gson = GsonBuilder().disableHtmlEscaping().create()
    GZIPOutputStream(Files.newOutputStream(path)).bufferedWriter(Charsets.UTF_8).use { out ->
        for (doc in docs) {
            out.appendLine(gson.toJson(sortedMapOf("id" to doc.id, "url" to doc.url, "date" to doc.date,
                "offset" to doc.offset, "length" to doc.length, "text_sha256" to digestBytes(doc.text.toByteArray(Charsets.UTF_8)),
                "lang" to doc.lang, "lang_score" to doc.score)))
        }
    }
}

fun readCrawlIndex(path: Path) = GZIPInputStream(Files.newInputStream(path)).bufferedReader(Charsets.UTF_8).useLines {
    it.map { line -> JsonParser.parseString(line).asJsonObject }.toList()
}

fun nfc(s: String) = Normalizer.normalize(s, Normalizer.Form.NFC)
