import jp.live.ugai.d2j.util.StopWatch

fun medianSeconds(warmup: Int = 2, repeats: Int = 7, work: () -> Unit): Double {
    require(warmup >= 0 && repeats > 0)
    repeat(warmup) { work() }
    val watch = StopWatch()
    repeat(repeats) {
        watch.start()
        work()
        watch.stop()
    }
    val times = watch.times.sorted()
    return if (times.size % 2 == 1) times[times.size/2]
        else (times[times.size/2-1]+times[times.size/2])/2
}

fun timerResult(input: NDArray): Float = input.reshape(-1).getFloat(0)

fun geluChain(x: NDArray): NDArray =
    x.mul(0.5f).mul(x.add(x.pow(3).mul(0.04f)).mul(0.8f).tanh().add(1f))
