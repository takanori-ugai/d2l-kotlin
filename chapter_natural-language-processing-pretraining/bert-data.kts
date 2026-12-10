import ai.djl.basicdataset.nlp.WikiText2
import kotlin.math.roundToInt
import kotlin.random.Random

data class BertSequence(val tokens: List<String>, val segments: List<Int>)

fun bertSequence(first: List<String>, second: List<String>? = null): BertSequence {
    val a = listOf("<cls>") + first + "<sep>"
    if (second == null) return BertSequence(a, List(a.size) { 0 })
    val b = second + "<sep>"
    return BertSequence(a + b, List(a.size) { 0 } + List(b.size) { 1 })
}

fun readWikiParagraphs(): List<List<List<String>>> {
    val wiki = WikiText2.builder().optUsage(Dataset.Usage.TRAIN).build()
    wiki.prepare()
    return Files.newBufferedReader(wiki.data).useLines { lines ->
        lines.map { line ->
            line.lowercase().trim().split(" . ").map { sentence ->
                sentence.trim().split(Regex("""\s+""")).filter { it.isNotEmpty() }
            }.filter { it.isNotEmpty() }
        }.filter { it.size >= 2 }.toList()
    }
}

class BertVocabulary(paragraphs: List<List<List<String>>>, minimumFrequency: Int = 5) {
    val tokens = listOf("<unk>", "<pad>", "<mask>", "<cls>", "<sep>") +
        paragraphs.asSequence().flatten().flatten().groupingBy { it }.eachCount()
            .filterValues { it >= minimumFrequency }.keys.sorted()
            .filterNot { it in setOf("<unk>", "<pad>", "<mask>", "<cls>", "<sep>") }
    private val tokenIds = tokens.withIndex().associate { it.value to it.index }
    operator fun get(token: String): Int = tokenIds[token] ?: 0
}

data class NextSentenceExample(val sequence: BertSequence, val adjacent: Boolean)

fun nextSentenceExamples(
    paragraphs: List<List<List<String>>>, maxLength: Int, rng: Random
): Sequence<NextSentenceExample> = sequence {
    require(paragraphs.size >= 2)
    for ((index, paragraph) in paragraphs.withIndex()) {
        for ((first, next) in paragraph.zipWithNext()) {
            val adjacent = rng.nextBoolean()
            val other = (index + rng.nextInt(1, paragraphs.size)) % paragraphs.size
            val second = if (adjacent) next else paragraphs[other].random(rng)
            if (first.size + second.size + 3 <= maxLength) {
                yield(NextSentenceExample(bertSequence(first, second), adjacent))
            }
        }
    }
}

data class MaskedTokens(val tokens: List<String>, val positions: List<Int>, val labels: List<Int>)

fun maskBertTokens(tokens: List<String>, vocabulary: BertVocabulary, rng: Random): MaskedTokens {
    val candidates = tokens.indices.filter { tokens[it] != "<cls>" && tokens[it] != "<sep>" }
    val count = (tokens.size * 0.15).roundToInt().coerceIn(1, candidates.size)
    val positions = candidates.shuffled(rng).take(count).sorted()
    val masked = tokens.toMutableList()
    for (i in positions) {
        val draw = rng.nextDouble()
        if (draw < 0.8) masked[i] = "<mask>"
        else if (draw < 0.9) masked[i] = vocabulary.tokens[rng.nextInt(5, vocabulary.tokens.size)]
    }
    return MaskedTokens(masked, positions, positions.map { vocabulary[tokens[it]] })
}

data class BertExample(
    val tokens: IntArray, val segments: IntArray, val attention: FloatArray,
    val positions: IntArray, val weights: FloatArray, val words: IntArray, val next: Int
)

fun padBertExample(example: NextSentenceExample, vocabulary: BertVocabulary, length: Int, rng: Random): BertExample {
    val masked = maskBertTokens(example.sequence.tokens, vocabulary, rng)
    val predictions = (length * 0.15).roundToInt()
    return BertExample(
        IntArray(length) { i -> vocabulary[masked.tokens.getOrElse(i) { "<pad>" }] },
        IntArray(length) { i -> example.sequence.segments.getOrElse(i) { 0 } },
        FloatArray(length) { i -> if (i < masked.tokens.size) 1f else 0f },
        IntArray(predictions) { i -> masked.positions.getOrElse(i) { 0 } },
        FloatArray(predictions) { i -> if (i < masked.positions.size) 1f else 0f },
        IntArray(predictions) { i -> masked.labels.getOrElse(i) { 0 } },
        if (example.adjacent) 1 else 0
    )
}

fun wikiExamples(maxLength: Int, limit: Int, seed: Int = 71): kotlin.Pair<List<BertExample>, BertVocabulary> {
    require(maxLength >= 8 && limit > 0)
    val paragraphs = readWikiParagraphs()
    val vocabulary = BertVocabulary(paragraphs)
    val rng = Random(seed)
    val examples = nextSentenceExamples(paragraphs.shuffled(rng), maxLength, rng).take(limit)
        .map { padBertExample(it, vocabulary, maxLength, rng) }.toList()
    check(examples.isNotEmpty())
    return examples to vocabulary
}

fun bertBatch(rows: List<BertExample>, manager: NDManager): kotlin.Pair<NDList, NDList> {
    fun ints(select: (BertExample) -> IntArray): NDArray =
        manager.create(rows.map(select).toTypedArray()).toType(DataType.INT64, false)
    fun floats(select: (BertExample) -> FloatArray): NDArray = manager.create(rows.map(select).toTypedArray())
    return NDList(ints { it.tokens }, ints { it.segments }, floats { it.attention }, ints { it.positions }) to
        NDList(ints { it.words }, floats { it.weights }, manager.create(LongArray(rows.size) { rows[it].next.toLong() }))
}
