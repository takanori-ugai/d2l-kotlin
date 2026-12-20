import org.apache.commons.csv.CSVFormat
import kotlin.random.Random

fun competitionRoot(defaultName: String, overrideProperty: String, sha1: String): Path {
    val custom = System.getProperty(overrideProperty)
    if (custom != null) {
        return Paths.get(custom).also { root ->
            check(Files.isDirectory(root.resolve("train")) && Files.isDirectory(root.resolve("test")))
        }
    }
    val target = Paths.get("data",defaultName)
    if (Files.isDirectory(target.resolve("train")) && Files.isDirectory(target.resolve("test"))) return target
    val archive = cachedDownload("https://d2l-data.s3-accelerate.amazonaws.com/$defaultName.zip",
        Paths.get("data","$defaultName.zip"),sha1,"SHA-1")
    val stage = Files.createTempDirectory(target.toAbsolutePath().parent,"competition-")
    try {
        Files.newInputStream(archive).use { ZipUtils.unzip(it,stage) }
        val ready = stage.resolve(defaultName)
        check(Files.isDirectory(ready.resolve("train")) && Files.isDirectory(ready.resolve("test")))
        Files.move(ready,target,StandardCopyOption.ATOMIC_MOVE)
    } finally {
        Utils.deleteQuietly(stage)
    }
    return target
}

fun readCompetitionLabels(path: Path): Map<String,String> {
    val format = CSVFormat.DEFAULT.builder().setHeader().setSkipHeaderRecord(true).get()
    return Files.newBufferedReader(path).use { reader ->
        format.parse(reader).use { csv -> csv.associate { it[0] to it[1] } }
    }
}

data class CompetitionImage(val id: String,val file: Path,val label: Int)

fun competitionImages(directory: Path, labels: Map<String,String>, categories: List<String>): List<CompetitionImage> {
    val mapping = categories.withIndex().associate { it.value to it.index }
    return Files.list(directory).use { files ->
        files.filter { Files.isRegularFile(it) && it.fileName.toString().substringAfterLast('.').lowercase() in setOf("jpg","jpeg","png") }
            .sorted().map { file ->
                val id = file.fileName.toString().substringBeforeLast('.')
                val label = if (labels.isEmpty()) 0 else mapping.getValue(labels.getValue(id))
                CompetitionImage(id,file,label)
            }.toList()
    }
}

fun stratifiedImages(images: List<CompetitionImage>,ratio: Double): kotlin.Pair<List<CompetitionImage>,List<CompetitionImage>> {
    val groups = images.groupBy { it.label }
    val target = (groups.values.minOf { it.size } * ratio).toInt().coerceAtLeast(1)
    val random = Random(92)
    val training = mutableListOf<CompetitionImage>()
    val validation = mutableListOf<CompetitionImage>()
    for (rows in groups.values) {
        val shuffled = rows.shuffled(random)
        val size = minOf(target,rows.size-1)
        validation.addAll(shuffled.take(size))
        training.addAll(shuffled.drop(size))
    }
    check(training.isNotEmpty() && validation.isNotEmpty())
    return training.shuffled(random) to validation.shuffled(random)
}

class CompetitionDataset(builder: CompetitionBuilder) : RandomAccessDataset(builder) {
    private val rows = builder.rows
    private val transform = builder.transform
    override fun prepare(progress: Progress?) = Unit
    override fun availableSize(): Long = rows.size.toLong()
    override fun get(manager: NDManager,index: Long): ai.djl.training.dataset.Record {
        val row = rows[index.toInt()]
        val input = ImageFactory.getInstance().fromFile(row.file).toNDArray(manager)
        return ai.djl.training.dataset.Record(NDList(transform(input)),NDList(manager.create(row.label.toLong())))
    }
}

class CompetitionBuilder(val rows: List<CompetitionImage>,val transform: (NDArray)->NDArray) :
    RandomAccessDataset.BaseBuilder<CompetitionBuilder>() {
    override fun self(): CompetitionBuilder = this
    fun build(): CompetitionDataset = CompetitionDataset(this)
}

fun competitionDataset(
    rows: List<CompetitionImage>, transforms: List<Transform>, batch: Int, shuffle: Boolean
): CompetitionDataset = CompetitionBuilder(rows) { image -> transforms.fold(image) { x,transform -> transform.transform(x) } }
    .setSampling(batch,shuffle).build().also { it.prepare() }

fun fitCompetition(
    data: CompetitionDataset, validation: CompetitionDataset?, manager: NDManager, epochs: Int,
    rate: Float, decay: Float, period: Int, batchSize: Int, trainable: List<String>,
    forward: (ParameterStore, NDList, Boolean) -> NDList, parameters: Map<String,NDArray>
) {
    require(epochs > 0 && trainable.isNotEmpty())
    val loss = Loss.softmaxCrossEntropyLoss()
    val batchCount = ((data.size()+batchSize-1)/batchSize).toInt().coerceAtLeast(1)
    val tracker = Tracker { step -> (rate * Math.pow(0.9,(step/(period*batchCount)).toDouble())).toFloat() }
    val optimizer = Optimizer.sgd().setLearningRateTracker(tracker).optMomentum(0.9f).optWeightDecays(decay).build()
    repeat(epochs) { epoch ->
        var total = 0.0
        var samples = 0L
        for (batch in data.getData(manager)) batch.use {
            batch.manager.engine.newGradientCollector().use { collector ->
                val result = forward(ParameterStore(batch.manager,false),batch.data,true)
                val value = loss.evaluate(batch.labels,result).mean()
                total += value.getFloat() * batch.size
                samples += batch.size
                collector.backward(value)
            }
            for (name in trainable) {
                val param = parameters.getValue(name)
                param.gradient.use { gradient ->
                    optimizer.update(name,param,gradient)
                    gradient.muli(0f)
                }
            }
        }
        check(samples > 0 && total.isFinite())
        var hits = 0L
        var count = 0L
        if (validation != null) for (batch in validation.getData(manager)) batch.use {
            val output = forward(ParameterStore(batch.manager,false),batch.data,false).head().argMax(1)
            val labels = batch.labels.head().reshape(-1)
            hits += output.eq(labels).sum().getLong()
            count += labels.size()
        }
        println("Epoch ${epoch+1}: training loss ${total/samples}" +
            (if (count > 0) ", validation accuracy ${hits.toDouble()/count}" else ""))
    }
}
