import kotlin.math.ln

class KneserNey<T>(train: List<T>, private val vocabulary: Int, private val n: Int) {
    private val counts = mutableMapOf(n to train.windowed(n).groupingBy { it }.eachCount()).apply {
        for (order in n - 1 downTo 1) {
            put(order, getValue(order + 1).keys.groupingBy { it.drop(1) }.eachCount())
        }
    }
    private val supports = counts.mapValues { (_, grams) -> grams.entries.groupBy { it.key.dropLast(1) } }
    private val totals = supports.mapValues { (_, contexts) ->
        contexts.mapValues { (_, continuations) -> continuations.sumOf { it.value } }
    }
    val discounts = counts.mapValues { (_, grams) ->
        val single = grams.values.count { it == 1 }
        val double = grams.values.count { it == 2 }
        single.toDouble() / (single + 2 * double).coerceAtLeast(1)
    }
    fun logProbabilities(tokens: List<T>): List<Double> = tokens.indices.map { index ->
        var probability = 1.0 / vocabulary
        for (order in 1..minOf(n, index + 1)) {
            val gram = tokens.subList(index - order + 1, index + 1)
            val context = gram.dropLast(1)
            val total = totals.getValue(order)[context] ?: continue
            val discount = discounts.getValue(order)
            val observed = counts.getValue(order)[gram] ?: 0
            val distinct = supports.getValue(order).getValue(context).size
            probability = ((observed - discount).coerceAtLeast(0.0) + discount * distinct * probability) / total
        }
        ln(probability)
    }
}
