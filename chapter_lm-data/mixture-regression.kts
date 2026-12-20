import java.util.Random
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt
import org.apache.commons.math3.fitting.leastsquares.LeastSquaresBuilder
import org.apache.commons.math3.fitting.leastsquares.LevenbergMarquardtOptimizer
import org.apache.commons.math3.linear.Array2DRowRealMatrix
import org.apache.commons.math3.linear.ArrayRealVector
import org.apache.commons.math3.linear.LUDecomposition
import org.apache.commons.math3.linear.SingularValueDecomposition
import org.apache.commons.math3.util.Pair

fun inner(a: DoubleArray, b: DoubleArray) = a.indices.sumOf { a[it] * b[it] }
fun unitWeights(weights: DoubleArray): DoubleArray {
    val mass = weights.sum()
    require(mass > 0 && mass.isFinite() && weights.all { it >= 0 })
    return DoubleArray(weights.size) { weights[it] / mass }
}

fun temperatureWeights(sizes: DoubleArray, alpha: Double): DoubleArray {
    require(sizes.all { it > 0 })
    val scaled = sizes.map { alpha * ln(it) }
    return unitWeights(scaled.map { exp(it - scaled.max()) }.toDoubleArray())
}

fun effectiveTokens(unique: Double, epochs: Double, saturation: Double = 15.4): Double {
    require(unique > 0 && epochs >= 0 && saturation > 0)
    return unique * min(epochs, 1.0) - unique * saturation * Math.expm1(-max(0.0, epochs - 1) / saturation)
}

private fun gamma(shape: Double, rng: Random): Double {
    if (shape < 1) return gamma(shape + 1, rng) * (1 - rng.nextDouble()).pow(1 / shape)
    val d = shape - 1 / 3.0
    val c = 1 / sqrt(9 * d)
    while (true) {
        val z = rng.nextGaussian()
        val v = (1 + c * z).pow(3)
        if (v <= 0) continue
        val u = rng.nextDouble()
        if (u < 1 - 0.0331 * z.pow(4) || ln(u) < z * z / 2 + d * (1 - v + ln(v))) return d * v
    }
}

fun mixtures(n: Int, concentration: Double, seed: Long, maximum: Double = 0.9): List<DoubleArray> {
    require(n >= 0 && concentration > 0 && maximum > 1 / 3.0)
    val rng = Random(seed)
    return generateSequence { unitWeights(DoubleArray(3) { gamma(concentration, rng) }) }
        .filter { it.max() <= maximum }.take(n).toList()
}

typealias ScalarPrediction = (DoubleArray) -> Double
class MixturePrediction(private val outputs: List<ScalarPrediction>) {
    operator fun invoke(weight: DoubleArray) = DoubleArray(outputs.size) { outputs[it](weight) }
}

fun designWeights(weights: DoubleArray) = doubleArrayOf(1.0, weights[0], weights[1])

fun fitRidge(weights: List<DoubleArray>, losses: List<DoubleArray>, penalty: Double = 0.001): MixturePrediction {
    val x = Array2DRowRealMatrix(weights.map(::designWeights).toTypedArray(), false)
    val y = Array2DRowRealMatrix(losses.toTypedArray(), false)
    val gram = x.transpose().multiply(x)
    for (i in 1..2) gram.addToEntry(i, i, penalty)
    val beta = SingularValueDecomposition(gram).solver.solve(x.transpose().multiply(y))
    return MixturePrediction(List(beta.columnDimension) { i ->
        val coefficients = beta.getColumn(i)
        val predict: ScalarPrediction = { w -> inner(coefficients, designWeights(w)) }
        predict
    })
}

private fun mixingLaw(p: DoubleArray, w: DoubleArray) = p[0] + exp((p[1] + p[2] * w[0] + p[3] * w[1]).coerceIn(-50.0, 50.0))

fun fitMixingLaw(weights: List<DoubleArray>, losses: List<DoubleArray>, starts: Int = 8, seed: Long = 0): MixturePrediction {
    val rng = Random(seed)
    return MixturePrediction(List(losses.first().size) { output ->
        val y = losses.map { it[output] }.toDoubleArray()
        val yMin = y.min()
        var best = doubleArrayOf(y.average() - 0.5, ln(0.5), 0.0, 0.0)
        var error = y.indices.sumOf { (mixingLaw(best, weights[it]) - y[it]).pow(2) }
        repeat(starts) { start ->
            val base = if (start == 0) doubleArrayOf(yMin - 0.5, ln(0.5), 0.0, 0.0)
                else doubleArrayOf(yMin - exp(rng.nextGaussian()), rng.nextGaussian(), rng.nextGaussian(), rng.nextGaussian())
            val fit = runCatching {
                val problem = LeastSquaresBuilder().start(base).target(y).maxEvaluations(900).maxIterations(900)
                    .model { point ->
                        val p = point.toArray()
                        val expPart = DoubleArray(weights.size) { j -> mixingLaw(p, weights[j]) - p[0] }
                        val estimated = DoubleArray(y.size) { i -> expPart[i] + p[0] }
                        val jacobian = Array(y.size) { i -> doubleArrayOf(1.0, expPart[i],
                            expPart[i] * weights[i][0], expPart[i] * weights[i][1]) }
                        Pair(ArrayRealVector(estimated, false), Array2DRowRealMatrix(jacobian, false))
                    }.build()
                LevenbergMarquardtOptimizer().optimize(problem).point.toArray()
            }.getOrNull()
            if (fit != null) {
                val candidate = y.indices.sumOf { (mixingLaw(fit, weights[it]) - y[it]).pow(2) }
                if (candidate < error) {
                    error = candidate
                    best = fit
                }
            }
        }
        val coefficients = best
        val predict: ScalarPrediction = { weight -> mixingLaw(coefficients, weight) }
        predict
    })
}

private fun splitTree(x: List<DoubleArray>, r: DoubleArray, indices: List<Int>, depth: Int): ScalarPrediction {
    val mean = indices.map { r[it] }.average()
    if (depth == 0 || indices.size < 2) return { mean }
    var bestError = indices.sumOf { (r[it] - mean).pow(2) }
    var axis = -1
    var threshold = 0.0
    for (j in 0..2) {
        val ordered = indices.sortedBy { x[it][j] }
        for (i in 1 until ordered.size) {
            val leftValue = x[ordered[i - 1]][j]
            val rightValue = x[ordered[i]][j]
            if (leftValue == rightValue) continue
            val groups = listOf(ordered.take(i), ordered.drop(i))
            val loss = groups.sumOf { group ->
                val average = group.map { r[it] }.average()
                group.sumOf { (r[it] - average).pow(2) }
            }
            if (loss < bestError - 1e-14) {
                axis = j
                threshold = (leftValue + rightValue) / 2
                bestError = loss
            }
        }
    }
    if (axis < 0) return { mean }
    val (left, right) = indices.partition { x[it][axis] <= threshold }
    val a = splitTree(x, r, left, depth - 1)
    val b = splitTree(x, r, right, depth - 1)
    return { w -> if (w[axis] <= threshold) a(w) else b(w) }
}

fun fitBoostedTrees(weights: List<DoubleArray>, losses: List<DoubleArray>, rounds: Int = 200): MixturePrediction =
    MixturePrediction(List(losses.first().size) { i ->
        val y = losses.map { it[i] }
        val baseline = y.average()
        val predicted = DoubleArray(y.size) { baseline }
        val trees = List(rounds) {
            val residual = DoubleArray(y.size) { j -> y[j] - predicted[j] }
            val tree = splitTree(weights, residual, y.indices.toList(), 2)
            for (j in predicted.indices) predicted[j] += 0.05 * tree(weights[j])
            tree
        }
        val predict: ScalarPrediction = { w -> baseline + 0.05 * trees.sumOf { it(w) } }
        predict
    })

private fun turn(a: DoubleArray, b: DoubleArray, c: DoubleArray) =
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

fun mixtureHull(weights: List<DoubleArray>): List<DoubleArray> {
    val sorted = weights.distinctBy { it.toList() }.sortedWith(compareBy<DoubleArray> { it[0] }.thenBy { it[1] })
    require(sorted.size >= 3)
    fun side(points: List<DoubleArray>): List<DoubleArray> {
        val hull = mutableListOf<DoubleArray>()
        for (w in points) {
            while (hull.size >= 2 && turn(hull[hull.size - 2], hull.last(), w) <= 0) hull.removeAt(hull.lastIndex)
            hull.add(w)
        }
        return hull.dropLast(1)
    }
    return side(sorted) + side(sorted.reversed())
}
fun insideMixtureHull(hull: List<DoubleArray>, point: DoubleArray) =
    hull.indices.all { turn(hull[it], hull[(it + 1) % hull.size], point) >= -1e-10 }

fun bestMixture(model: MixturePrediction, target: DoubleArray, candidates: List<DoubleArray>,
    hull: List<DoubleArray>? = null): kotlin.Pair<DoubleArray, Double> =
    candidates.asSequence().filter { hull == null || insideMixtureHull(hull, it) }
        .map { w -> w to inner(target, model(w)) }.minBy { it.second }

fun doremiStep(alpha: DoubleArray, excess: DoubleArray, rate: Double, smooth: Double): DoubleArray {
    val scores = alpha.indices.map { ln(alpha[it]) + rate * excess[it] }
    val peak = scores.max()
    val p = unitWeights(scores.map { exp(it - peak) }.toDoubleArray())
    return DoubleArray(p.size) { (1 - smooth) * p[it] + smooth / p.size }
}

fun sampleSd(x: List<Double>): Double {
    require(x.size > 1)
    val mean = x.average()
    return sqrt(x.sumOf { (it - mean).pow(2) } / (x.size - 1))
}
