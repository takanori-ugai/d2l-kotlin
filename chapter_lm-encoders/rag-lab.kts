import com.google.gson.JsonElement
import com.google.gson.JsonObject
import java.nio.file.Path
import java.security.MessageDigest
import java.util.HexFormat

fun JsonObject.strings(field: String): List<String> =
    get(field)?.takeIf(JsonElement::isJsonArray)?.asJsonArray?.map { it.asString }.orEmpty()

private fun pythonString(text: String): String = buildString {
    append('"')
    for (c in text) when (c) {
        '"' -> append("\\\"")
        '\\' -> append("\\\\")
        '\n' -> append("\\n")
        '\r' -> append("\\r")
        '\t' -> append("\\t")
        '\b' -> append("\\b")
        '\u000c' -> append("\\f")
        else -> if (c.code < 32 || c.code >= 127) append("\\u%04x".format(c.code)) else append(c)
    }
    append('"')
}

fun answerKey(row: JsonObject): String {
    val answer = pythonString(requireNotNull(row.text("answer")))
    val context = row.strings("context_ids").joinToString(", ", "[", "]", transform = ::pythonString)
    val citations = row.strings("cited_ids").joinToString(", ", "[", "]") { it.toInt().toString() }
    return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-1")
        .digest("[$answer, $context, $citations]".toByteArray())).take(16)
}

data class RagJudgment(val generation: JsonObject, val judge: JsonObject)
fun matchJudgments(generations: List<JsonObject>, judges: List<JsonObject>): List<RagJudgment> {
    val index = judges.groupBy { Triple(it.text("config"), it.text("qid"), it.text("answer_sha")) }
    return generations.flatMap { row ->
        index[Triple(row.text("config"), row.text("qid"), answerKey(row))].orEmpty()
            .map { RagJudgment(row, it) }
    }
}

fun relevantChunks(question: JsonObject, chunks: List<JsonObject>): Set<Int> {
    val spans = listOf("gold_spans", "alt_spans").flatMap { field ->
        question.getAsJsonArray(field)?.map { it.asJsonObject }.orEmpty()
    }.groupBy { it.text("doc_id") }
    return chunks.indices.filterTo(hashSetOf()) { i ->
        val chunk = chunks[i]
        val start = chunk.number("char_start") ?: Double.POSITIVE_INFINITY
        val end = chunk.number("char_end") ?: Double.NEGATIVE_INFINITY
        spans[chunk.text("doc_id")].orEmpty().any { span ->
            start < (span.number("char_end") ?: start) && end > (span.number("char_start") ?: end)
        }
    }
}

fun bookChunks(path: Path) = parseJsonLines(zipText(path, "chunks_sec512.jsonl.gz"))
fun bookQuestions(path: Path, split: String) = parseJsonLines(zipText(path, "qa_$split.jsonl"))

fun budgetContext(rank: List<Int>, chunks: List<JsonObject>, budget: Int): List<Int> {
    require(budget > 0)
    var available = budget
    return rank.filter { index ->
        val cost = chunks[index].number("n_tokens")?.toInt() ?: error("Missing token count")
        require(cost >= 0)
        if (cost > available) false else {
            available -= cost
            true
        }
    }
}
