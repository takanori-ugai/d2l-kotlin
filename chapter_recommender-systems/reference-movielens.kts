import java.security.DigestInputStream
import java.security.MessageDigest
import java.util.zip.ZipFile

fun readOriginalMovieLens(): kotlin.collections.List<Rating> {
    val directory = Files.createDirectories(Paths.get("data", "movielens-100k"))
    val archive = directory.resolve("ml-100k.zip")
    if (!Files.isRegularFile(archive)) {
        val temporary = Files.createTempFile(directory, ".ml-100k-", ".zip")
        try {
            val url = URI("https://files.grouplens.org/datasets/movielens/ml-100k.zip").toURL()
            val connection = url.openConnection().apply {
                connectTimeout = 20_000
                readTimeout = 60_000
            }
            val digest = MessageDigest.getInstance("SHA-1")
            DigestInputStream(connection.getInputStream(), digest).use { stream ->
                Files.copy(stream, temporary, StandardCopyOption.REPLACE_EXISTING)
            }
            val actual = digest.digest().joinToString("") { "%02x".format(it) }
            check(actual == "cd4dcac4241c8a4ad7badc7ca635da8a69dddb83") { "Unexpected MovieLens 100K checksum" }
            Files.move(temporary, archive, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
        } finally {
            Files.deleteIfExists(temporary)
        }
    }
    return ZipFile(archive.toFile()).use { zip ->
        val entry = requireNotNull(zip.getEntry("ml-100k/u.data"))
        zip.getInputStream(entry).bufferedReader().useLines { lines ->
            lines.map { line ->
                val (user, item, score, timestamp) = line.split('\t')
                Rating(user.toInt() - 1, item.toInt() - 1, score.toInt(), timestamp.toLong())
            }.toList().also { check(it.size == 100_000) }
        }
    }
}

fun splitLatestRating(ratings: kotlin.collections.List<Rating>): kotlin.Pair<kotlin.collections.List<Rating>, kotlin.collections.List<Rating>> {
    val latest = linkedMapOf<Int, Rating>()
    for (rating in ratings) {
        val previous = latest[rating.user]
        if (previous == null || previous.timestamp < rating.timestamp) latest[rating.user] = rating
    }
    val train = ratings.filter { latest[it.user] != it }
        .sortedWith(compareBy(Rating::user, Rating::timestamp))
    return train to latest.values.toList()
}
