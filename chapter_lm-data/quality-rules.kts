import java.util.Locale
import kotlin.math.sqrt

private val qualityTokens = Regex("""(?U)[\p{L}\p{N}_]+(?:[.,:/'’-][\p{L}\p{N}_]+)*|[^\p{L}\p{N}_\s]+""")
private val qualityWhitespace = Regex("""(?U)\s+""")
private val paragraphBreaks = Regex("""\n{2,}""")
private val lineBreaks = Regex("""\n+""")
private val c4References = Regex("""\[\d*\]|\[edit\]|\[citation needed\]""")
private val c4Sentences = Regex("""(?U)(?<=[.!?])\s+""")
private val englishStops = setOf("the", "be", "to", "of", "and", "that", "have", "with")
val qualityRuleCodes = listOf(
    "gopher_dup_text", "gopher_top_ngram", "gopher_dup_ngram", "gopher_words", "gopher_word_len",
    "gopher_symbols", "gopher_bullets", "gopher_ellipsis", "gopher_alpha", "gopher_stop_words",
    "c4_quality", "fw_line_punct", "fw_short_lines", "fw_dup_chars", "fw_list_ratio"
)

private fun characters(text: String) = text.codePointCount(0, text.length)
private fun repeats(lines: List<String>): kotlin.Pair<Int, Int> {
    val seen = hashSetOf<String>()
    var count = 0
    var length = 0
    for (line in lines) if (!seen.add(line)) {
        count++
        length += characters(line)
    }
    return count to length
}

private fun topGram(tokens: List<String>, n: Int): Int {
    val frequencies = linkedMapOf<String, Int>()
    for (gram in tokens.asSequence().windowed(n)) frequencies.merge(gram.joinToString(" "), 1, Int::plus)
    val top = frequencies.maxByOrNull { it.value } ?: return 0
    return characters(top.key) * top.value
}

private fun repeatedGrams(tokens: List<String>, n: Int): Int {
    val seen = hashSetOf<String>()
    var index = 0
    var count = 0
    while (index + n <= tokens.size) {
        val gram = tokens.subList(index, index + n).joinToString("")
        if (seen.add(gram)) index++
        else {
            index += n
            count += characters(gram)
        }
    }
    return count
}

private fun failsC4(lines: List<String>): Boolean {
    val policy = listOf("terms of use", "privacy policy", "cookie policy", "uses cookies", "use of cookies", "use cookies")
    var sentences = 0
    for (raw in lines) {
        val line = raw.trim()
        val words = line.split(qualityWhitespace)
        if (words.size < 3 || words.any { characters(it) > 1000 }) continue
        val clean = line.replace(c4References, "")
        val lower = clean.lowercase(Locale.ROOT)
        if ("lorem ipsum" in lower) return true
        if ("javascript" in lower) continue
        if ('{' in clean) return true
        if (policy.any { it in lower }) continue
        sentences += clean.split(c4Sentences).count(String::isNotBlank)
    }
    return sentences < 5
}

fun qualityRules(text: String): List<String> {
    val tokens = qualityTokens.findAll(text).map { it.value }.toList()
    val words = tokens.filter { it.codePoints().anyMatch(Character::isLetterOrDigit) }
    val tokenCount = tokens.size.coerceAtLeast(1).toDouble()
    val length = characters(text).coerceAtLeast(1).toDouble()
    val allLines = text.lines().let { if (it.size > 1 && it.last().isEmpty()) it.dropLast(1) else it }
    val lines = text.split('\n').filter(String::isNotBlank).ifEmpty { listOf("") }
    val paragraphs = text.trim().split(paragraphBreaks)
    val breaks = text.split(lineBreaks)
    val (paragraphsRepeated, paragraphChars) = repeats(paragraphs)
    val (linesRepeated, lineChars) = repeats(breaks)
    val terminal = ".!?。！？．｡؟।॥"
    val ellipses = Regex("""\.\.\.|…""")
    val tests = listOf(
        paragraphsRepeated > 0.3 * paragraphs.size || paragraphChars > 0.2 * length ||
            linesRepeated > 0.3 * breaks.size || lineChars > 0.2 * length,
        listOf(0.2, 0.18, 0.16).withIndex().any { (i, limit) -> topGram(tokens, i + 2) > limit * length },
        listOf(0.15, 0.14, 0.13, 0.12, 0.11, 0.10).withIndex().any { (i, limit) ->
            repeatedGrams(tokens, i + 5) > limit * length
        },
        words.size !in 50..100000,
        words.isNotEmpty() && words.map(::characters).average() !in 3.0..10.0,
        maxOf(text.count { it == '#' }, ellipses.findAll(text).count()) > 0.1 * tokenCount,
        allLines.count { it.trimStart().startsWith('•') || it.trimStart().startsWith('-') } > 0.9 * allLines.size,
        allLines.count { it.trimEnd().endsWith("...") || it.trimEnd().endsWith('…') } > 0.3 * allLines.size,
        tokens.count { it.codePoints().anyMatch(Character::isLetter) } < 0.8 * tokenCount,
        tokens.toSet().count { it in englishStops } < 2,
        failsC4(allLines),
        lines.count { it.lastOrNull()?.let(terminal::contains) == true } < 0.12 * lines.size,
        lines.count { characters(it) <= 30 } > 0.67 * lines.size,
        repeats(lines).second > 0.01 * characters(text.replace("\n", "")).coerceAtLeast(1),
        text.count { it == '\n' } > 0.3 * tokenCount
    )
    return qualityRuleCodes.filterIndexed { index, _ -> tests[index] }
}

fun wilson(successes: Int, total: Int): kotlin.Pair<Double, Double> {
    require(total > 0)
    val p = successes.toDouble() / total
    val z = 1.96
    val denominator = 1 + z * z / total
    val middle = (p + z * z / (2 * total)) / denominator
    val half = z * sqrt(p * (1 - p) / total + z * z / (4.0 * total * total)) / denominator
    return middle - half to middle + half
}
