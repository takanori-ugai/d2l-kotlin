import jp.live.ugai.d2j.book.BytePairTokenizer
import jp.live.ugai.d2j.book.gpt2Pattern
import java.security.MessageDigest

fun readTimeMachineText(): String {
    val connection = URI("https://d2l-data.s3-accelerate.amazonaws.com/timemachine.txt").toURL().openConnection()
    connection.connectTimeout = 15_000
    connection.readTimeout = 30_000
    val bytes = connection.getInputStream().use { it.readBytes() }
    val digest = MessageDigest.getInstance("SHA-1").digest(bytes).joinToString("") { "%02x".format(it) }
    check(digest == "090b5e7e70c295757f55df93cb0a180b9691891a")
    return bytes.toString(Charsets.UTF_8)
}
