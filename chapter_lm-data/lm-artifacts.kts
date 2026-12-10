import com.google.gson.JsonParser
import java.net.URI
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.HexFormat

val lmArtifactDirectory: Path = Path.of(System.getenv("D2L_LM_DATA") ?: "../data/lm")

fun fileDigest(path: Path, algorithm: String): String {
    val hash = MessageDigest.getInstance(algorithm)
    Files.newInputStream(path).use { input ->
        val buffer = ByteArray(64 * 1024)
        while (true) {
            val count = input.read(buffer)
            if (count < 0) break
            hash.update(buffer, 0, count)
        }
    }
    return HexFormat.of().formatHex(hash.digest())
}

fun lmArtifact(name: String, sha1: String): Path =
    checkedLmAsset(name, URI.create("https://d2l-data.smola.org/lm/$name"), sha1)

fun checkedLmAsset(name: String, uri: URI, sha1: String): Path {
    require(name.matches(Regex("[A-Za-z0-9._-]+")) && name != "." && name != "..")
    val target = lmArtifactDirectory.resolve(name)
    if (Files.isRegularFile(target) && fileDigest(target, "SHA-1") == sha1) return target
    check(System.getenv("D2L_OFFLINE") != "1") { "No verified local copy of $target" }
    Files.createDirectories(lmArtifactDirectory)
    val temporary = Files.createTempFile(lmArtifactDirectory, ".download-", ".part")
    try {
        val connection = uri.toURL().openConnection().apply {
            connectTimeout = 15_000
            readTimeout = 60_000
        }
        connection.getInputStream().use { Files.copy(it, temporary, StandardCopyOption.REPLACE_EXISTING) }
        check(fileDigest(temporary, "SHA-1") == sha1) { "Checksum mismatch for $name" }
        Files.move(temporary, target, StandardCopyOption.REPLACE_EXISTING)
        return target
    } finally {
        Files.deleteIfExists(temporary)
    }
}

fun lmJson(name: String, sha1: String) =
    Files.newBufferedReader(lmArtifact(name, sha1)).use { JsonParser.parseReader(it).asJsonObject }
