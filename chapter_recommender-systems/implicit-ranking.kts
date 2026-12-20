import ai.djl.basicdataset.BasicDatasets
import kotlin.random.Random
import jp.live.ugai.d2j.util.StopWatch

data class Rating(val user: Int, val item: Int, val score: Int, val timestamp: Long)

fun readMovieLens(): List<Rating> {
    // The DJL artifact contains two disjoint MovieLens splits with timestamps.
    val repository = BasicDatasets.REPOSITORY
    val dataset = repository.dataset(Application.Tabular.ANY, "ai.djl.basicdataset", "movielens-100k", "1.0")
    val artifact = dataset.defaultArtifact
    dataset.prepare(artifact)
    val directory = repository.getResourceDirectory(artifact).resolve("ml-100k/ml-100k")
    val ratings = listOf("ua.base", "ua.test").flatMap { filename ->
        Files.newBufferedReader(directory.resolve(filename)).useLines { lines ->
            lines.map { line ->
                val (user, item, score, timestamp) = line.split('\t')
                Rating(user.toInt() - 1, item.toInt() - 1, score.toInt(), timestamp.toLong())
            }.toList()
        }
    }
    check(ratings.size == 100_000 && ratings.distinctBy { it.user to it.item }.size == ratings.size)
    return ratings
}

data class RankingExample(val user: Int, val history: List<Int>, val positive: Int)

class RankingData(ratings: List<Rating>, val historySize: Int) {
    val users = ratings.maxOf { it.user } + 1
    val items = ratings.maxOf { it.item } + 1
    private val histories = ratings.groupBy { it.user }.mapValues { (_, group) ->
        group.sortedBy { it.timestamp }.map { it.item }
    }
    private val itemIds = (0 until items).toSet()

    val heldOut = (0 until users).map { histories.getValue(it).last() }
    private val training = (0 until users).map { histories.getValue(it).dropLast(1) }
    val testCandidates = training.map { (itemIds - it.toSet()).toList() }
    // Exclude the known held-out positive as in the source exercise.
    private val negatives = testCandidates.mapIndexed { user, candidates -> candidates.filter { it != heldOut[user] } }
    val testHistories = training.map { history -> (List(historySize) { items } + history).takeLast(historySize) }

    val examples = training.flatMapIndexed { user, sequence ->
        if (historySize == 0) {
            sequence.map { item -> RankingExample(user, emptyList(), item) }
        } else if (sequence.size > historySize) {
            sequence.windowed(historySize + 1).map { window ->
                RankingExample(user, window.dropLast(1), window.last())
            }
        } else {
            listOf(RankingExample(user, (List(historySize) { items } + sequence.dropLast(1)).takeLast(historySize),
                sequence.last()))
        }
    }

    fun negative(user: Int, rng: Random): Int = negatives[user].random(rng)
}

abstract class RankingModel : AbstractBlock(1) {
    override fun getOutputShapes(inputShapes: Array<Shape>): Array<Shape> = arrayOf(Shape(inputShapes[0][0]))

    protected fun table(name: String, rows: Long, cols: Long): Parameter =
        addParameter(Parameter.builder().setName(name).setType(Parameter.Type.WEIGHT)
            .optShape(Shape(rows, cols)).build())

    protected fun lookup(store: ParameterStore, parameter: Parameter, ids: NDArray, training: Boolean): NDArray =
        Embedding.embedding(ids, store.getValue(parameter, ids.device, training), SparseFormat.DENSE).head()
}

fun rankingInputs(manager: NDManager, samples: List<RankingExample>, historySize: Int, items: IntArray): NDList {
    val users = manager.create(LongArray(samples.size) { samples[it].user.toLong() })
    val targets = manager.create(LongArray(samples.size) { items[it].toLong() })
    if (historySize == 0) return NDList(users, targets)
    val history = manager.create(samples.flatMap { it.history }.map(Int::toLong).toLongArray(),
        Shape(samples.size.toLong(), historySize.toLong()))
    return NDList(users, history, targets)
}

fun evaluateRanking(model: RankingModel, data: RankingData, manager: NDManager, maxUsers: Int): kotlin.Pair<Double, Double> {
    var hits = 0
    var auc = 0.0
    val userCount = minOf(data.users, maxUsers)
    for (user in 0 until userCount) {
        val candidates = data.testCandidates[user]
        val positive = data.heldOut[user]
        val sample = RankingExample(user, data.testHistories[user], positive)
        val scored = candidates.chunked(1024).flatMap { items ->
            manager.newSubManager().use { sub ->
                val inputs = rankingInputs(sub, List(items.size) { sample }, data.historySize, items.toIntArray())
                val scores = model.forward(ParameterStore(sub, false), inputs, false).head().toFloatArray()
                items.zip(scores.asList())
            }
        }
        val rank = scored.sortedByDescending { it.second }.indexOfFirst { it.first == positive }
        check(rank >= 0)
        if (rank < 50) hits++
        auc += 1.0 - rank.toDouble() / (candidates.size - 1).coerceAtLeast(1)
    }
    return hits.toDouble() / userCount to auc / userCount
}

fun fitRanking(
    model: RankingModel, data: RankingData, manager: NDManager, epochs: Int, learningRate: Float, batchSize: Int
) {
    val maxExamples = Integer.getInteger("DATASET_LIMIT", Int.MAX_VALUE)
    val maxUsers = if (maxExamples < data.examples.size) 32 else data.users
    require(epochs > 0 && maxExamples > 0)
    val rng = Random(62)
    val optimizer = Optimizer.adam().optLearningRateTracker(Tracker.fixed(learningRate)).optWeightDecays(1e-5f).build()
    val inputShapes = if (data.historySize == 0) arrayOf(Shape(1), Shape(1))
        else arrayOf(Shape(1), Shape(1, data.historySize.toLong()), Shape(1))
    model.setInitializer(NormalInitializer(0.01f), Parameter.Type.WEIGHT)
    model.initialize(manager, DataType.FLOAT32, *inputShapes)
    val timer = StopWatch()
    for (epoch in 1..epochs) {
        val rows = data.examples.shuffled(rng).take(maxExamples)
        var average = 0.0
        timer.start()
        for (batch in rows.chunked(batchSize)) {
            manager.newSubManager().use { sub ->
                val pos = rankingInputs(sub, batch, data.historySize, IntArray(batch.size) { batch[it].positive })
                val neg = NDList(pos.subList(0, pos.size - 1)).apply {
                    add(sub.create(LongArray(batch.size) { data.negative(batch[it].user, rng).toLong() }))
                }
                val store = ParameterStore(sub, false)
                sub.engine.newGradientCollector().use { collector ->
                    val difference = model.forward(store, pos, true).head().sub(model.forward(store, neg, true).head())
                    val pairLogits = NDArrays.stack(NDList(difference, difference.zerosLike()), 1)
                    val loss = pairLogits.logSoftmax(1).get(NDIndex(":,0")).mean().neg()
                    average += loss.getFloat() * batch.size
                    collector.backward(loss)
                }
                for (entry in model.parameters) {
                    val parameter = entry.value
                    parameter.array.gradient.use { gradient ->
                        optimizer.update(entry.key, parameter.array, gradient)
                        gradient.muli(0f)
                    }
                }
            }
        }
        val seconds = timer.stop()
        check(average.isFinite())
        println("Epoch %2d: mean BPR %.4f, %.0f examples/s".format(epoch, average / rows.size, rows.size / seconds))
    }
    val (hit, auc) = evaluateRanking(model, data, manager, maxUsers)
    check(hit in 0.0..1.0 && auc in 0.0..1.0)
    println("Hit rate@50 %.3f, AUC %.3f over %d users".format(hit, auc, maxUsers))
}
