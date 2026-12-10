import jp.live.ugai.d2j.book.GatedMatrixAttention
import jp.live.ugai.d2j.book.RecallBatch
import jp.live.ugai.d2j.book.associativeRecall
import jp.live.ugai.d2j.book.chunkDeltaWrites
import jp.live.ugai.d2j.book.chunkedDelta
import jp.live.ugai.d2j.book.chunkedMemory
import jp.live.ugai.d2j.book.decayMask
import jp.live.ugai.d2j.book.forwardSubstitute
import jp.live.ugai.d2j.book.fromHeads
import jp.live.ugai.d2j.book.matrixAffineScan
import jp.live.ugai.d2j.book.toHeads
import jp.live.ugai.d2j.book.transposedLast
import jp.live.ugai.d2j.book.unitLast
import kotlin.random.Random

fun recallRun(
    make: ()->Block, manager: NDManager, pairCounts: List<Int>, updates: Int, smoke: Boolean,
    rebind: Int = 0, gap: Int? = null, seed: Int = 0
): Map<Int,Double> = manager.newSubManager().use { scope ->
    val random = Random(seed)
    scope.engine.setRandomSeed(seed)
    val model = make()
    fun padded(pairs: Int): Int = ((3*pairs+2*rebind+31)/32)*32
    model.initialize(scope,DataType.FLOAT32,Shape(1,padded(pairCounts.first()).toLong()))
    val rule = Optimizer.adamW().optLearningRateTracker(Tracker { step ->
        (0.005*(1+kotlin.math.cos(Math.PI*step.coerceAtMost(updates)/updates))).toFloat()
    }).optWeightDecays(0.01f).optClipGrad(1f).build()
    fun read(batch: RecallBatch,sub: NDManager,training: Boolean): NDArray {
        val time = batch.tokens.shape[1]
        return timeRange(model.forward(ParameterStore(sub,false),NDList(batch.tokens),training).head(),
            time-batch.targets.shape[1],time)
    }
    repeat(updates) { step ->
        scope.newSubManager().use { sub ->
            val pairs = pairCounts[step%pairCounts.size]
            val data = associativeRecall(random,sub,if(smoke) 4 else 256,pairs,padded(pairs),rebind=rebind,gap=gap)
            val loss = stepParameters(model,rule,{ logitsLoss(read(data,sub,true),data.targets) },sub)
            check(loss.isFinite())
        }
    }
    pairCounts.associateWith { n ->
        var correct = 0L
        var seen = 0L
        repeat(if (smoke) 1 else 8) {
            scope.newSubManager().use { sub ->
                val batch = associativeRecall(random,sub,if(smoke) 16 else 128,n,padded(n),rebind=rebind,gap=gap)
                correct += read(batch,sub,false).argMax(2).eq(batch.targets).sum().getLong()
                seen += batch.targets.size()
            }
        }
        correct.toDouble()/seen
    }
}
