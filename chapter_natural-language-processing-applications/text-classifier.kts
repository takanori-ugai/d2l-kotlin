import ai.djl.modality.nlp.DefaultVocabulary
import ai.djl.modality.nlp.embedding.TrainableWordEmbedding
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Block
import ai.djl.training.ParameterStore
import ai.djl.training.dataset.ArrayDataset
import ai.djl.training.loss.Loss
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import jp.live.ugai.d2j.timemachine.Vocab

fun sentimentSetting(name: String, default: Int) =
    (System.getenv("D2L_NLP_$name")?.toInt() ?: default).also { require(it > 0) }

fun sentimentEmbedding(vocab: Vocab, width: Int) = TrainableWordEmbedding.builder()
    .optNumEmbeddings(vocab.length()).setEmbeddingSize(width)
    .setVocabulary(DefaultVocabulary(vocab.idxToToken)).build()

fun setSentimentEmbedding(embedding: TrainableWordEmbedding, values: NDArray, freeze: Boolean) {
    val parameter = embedding.parameters.values().single()
    values.copyTo(parameter.array)
    parameter.freeze(freeze)
}

fun Block.value(store: ParameterStore, input: NDArray, training: Boolean): NDArray =
    forward(store, NDList(input), training).head()

interface TextClassifier {
    val blocks: List<Block>
    val trainableParameters: List<NDArray>
        get() = blocks.flatMap { it.parameters.values() }.filter { it.requiresGradient() }.map { it.array }
    fun predict(input: NDList, training: Boolean): NDArray
}

fun evaluateTextClassifier(scope: NDManager, model: TextClassifier, rows: ArrayDataset): Double {
    var correct = 0L
    for (batch in rows.getData(scope)) batch.use {
        val prediction = model.predict(it.data, false).argMax(1).toType(DataType.INT32, false)
        correct += prediction.eq(it.labels.head()).toType(DataType.INT32, false).sum().toType(DataType.INT64, false).toLongArray().single()
    }
    return correct.toDouble() / rows.size()
}

fun trainTextClassifier(scope: NDManager, model: TextClassifier, data: TextClassificationData, epochs: Int, rate: Float) {
    val params = model.trainableParameters
    val optimizer = Optimizer.adam().optLearningRateTracker(Tracker.fixed(rate)).build()
    val loss = Loss.softmaxCrossEntropyLoss()
    repeat(epochs) { epoch ->
        var totalLoss = 0.0
        for (batch in data.train.getData(scope)) batch.use {
            val value = scope.engine.newGradientCollector().use { tape ->
                val scores = model.predict(it.data, true)
                val objective = loss.evaluate(it.labels, NDList(scores)).mean()
                tape.backward(objective)
                objective.toFloatArray().single()
            }
            for ((index, w) in params.withIndex()) {
                val g = w.gradient
                optimizer.update("parameter-$index", w, g)
                g.muli(0f)
            }
            totalLoss += value * it.size
        }
        val accuracy = evaluateTextClassifier(scope, model, data.test)
        println("epoch %d: train loss %.3f, test accuracy %.3f".format(epoch + 1, totalLoss / data.train.size(), accuracy))
        check(totalLoss.isFinite() && accuracy in 0.0..1.0)
    }
}

fun sentiment(scope: NDManager, model: TextClassifier, vocab: Vocab, text: String): String =
    scope.newSubManager().use { step ->
        val tokens = wordTokens(text)
        val input = paddedTokens(step, listOf(tokens), vocab, maxOf(5, tokens.size))
        val result = model.predict(NDList(input), false).argMax(1).toType(DataType.INT32, false).toIntArray().single()
        if (result == 1) "positive" else "negative"
    }
