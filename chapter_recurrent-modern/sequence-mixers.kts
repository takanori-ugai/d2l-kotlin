import jp.live.ugai.d2j.util.StopWatch
import kotlin.math.cos
import kotlin.random.Random

import jp.live.ugai.d2j.book.CausalAttentionMixer
import jp.live.ugai.d2j.book.MinGru
import jp.live.ugai.d2j.book.MixerLanguageModel
import jp.live.ugai.d2j.book.gruMixer

data class ByteDataset(val training: ByteArray,val validation: ByteArray,val steps: Int,val batch: Int)
fun mixerData(steps: Int,batch: Int,limit: Int): ByteDataset {
    val root = Paths.get("../chapter_optimization/data/wikitext-103")
    return ByteDataset(
        wikiText103("train-00000-of-00002","3cbc792dfc0eeedf8d7333acdc15a9f536032d9a",limit,root),
        wikiText103("validation-00000-of-00001","49d15019b0476afc752bd5f010b5a2aab2de89ca",limit,root),
        steps,batch)
}

fun lossByPosition(model: Block,data: ByteDataset,manager: NDManager): List<Double> {
    val totals = DoubleArray(data.steps)
    var samples = 0
    for (rows in (0 until data.validation.size-data.steps step data.steps).chunked(data.batch)) {
        manager.newSubManager().use { sub ->
            val (x,y) = byteWindows(data.validation,rows.toIntArray(),data.steps,sub)
            val logits = model.forward(ParameterStore(sub,false),NDList(x),false).head()
            val perPosition = logits.logSoftmax(-1).mul(y.oneHot(256)).sum(intArrayOf(2)).neg()
                .sum(intArrayOf(0)).toFloatArray()
            for (i in totals.indices) totals[i] += perPosition[i].toDouble()
            samples += rows.size
        }
    }
    check(samples > 0)
    return totals.map { it/samples }
}

fun trainMixer(model: Block,data: ByteDataset,steps: Int,manager: NDManager,seed: Int): Double {
    model.initialize(manager,DataType.FLOAT32,Shape(1,data.steps.toLong()))
    val warmup = minOf(100,steps/10)
    val schedule = Tracker { step ->
        if (step < warmup) 0.002f*(step+1)/warmup
        else (0.001 * (1+cos(Math.PI*(step.coerceAtMost(steps)-warmup)/(steps-warmup)))).toFloat()
    }
    val optimizer = Optimizer.adamW().optLearningRateTracker(schedule).optWeightDecays(0.1f).optClipGrad(1f).build()
    val random = Random(seed)
    val clock = StopWatch()
    repeat(steps) {
        manager.newSubManager().use { sub ->
            val starts = IntArray(data.batch) { random.nextInt(data.training.size-data.steps) }
            val (x,y) = byteWindows(data.training,starts,data.steps,sub)
            val loss = stepParameters(model,optimizer,{
                logitsLoss(model.forward(ParameterStore(sub,false),NDList(x),true).head(),y)
            },sub)
            check(loss.isFinite())
        }
    }
    return 1000*clock.stop()/steps
}
