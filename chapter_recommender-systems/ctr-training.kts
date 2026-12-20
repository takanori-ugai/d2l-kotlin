import java.net.URI
import jp.live.ugai.d2j.util.StopWatch

fun prepareCtrFiles(): kotlin.Pair<Path, Path> {
    val dataDir = Paths.get("ctr")
    val trainPath = dataDir.resolve("train.csv")
    val testPath = dataDir.resolve("test.csv")
    val readyPath = dataDir.resolve(".extracted")

    Files.createDirectories(dataDir)
    java.nio.channels.FileChannel.open(
        dataDir.resolve(".extract.lock"), StandardOpenOption.CREATE, StandardOpenOption.WRITE
    ).use { channel ->
        channel.lock().use {
            if (!Files.isRegularFile(readyPath) || !Files.isRegularFile(trainPath) || !Files.isRegularFile(testPath)) {
                Files.deleteIfExists(readyPath)
                val stagingDir = Files.createTempDirectory(dataDir.toAbsolutePath(), ".extract-")
                try {
                    val connection = URI("https://d2l-data.s3-accelerate.amazonaws.com/ctr.zip").toURL().openConnection()
                    connection.connectTimeout = 15_000
                    connection.readTimeout = 30_000
                    connection.getInputStream().use { input -> ZipUtils.unzip(input, stagingDir) }
                    val stagedTrain = stagingDir.resolve("ctr/train.csv")
                    val stagedTest = stagingDir.resolve("ctr/test.csv")
                    check(Files.isRegularFile(stagedTrain) && Files.isRegularFile(stagedTest)) {
                        "The CTR archive must contain ctr/train.csv and ctr/test.csv."
                    }
                    Files.move(stagedTrain, trainPath, StandardCopyOption.REPLACE_EXISTING)
                    Files.move(stagedTest, testPath, StandardCopyOption.REPLACE_EXISTING)
                    Files.createFile(readyPath)
                } finally {
                    Utils.deleteQuietly(stagingDir)
                }
            }
        }
    }
    return trainPath to testPath
}

data class CTRRow(val clicked: Float, val features: List<String>)

fun readCTR(path: Path, numFeatures: Int): List<CTRRow> =
    Files.newBufferedReader(path).useLines { lines ->
        lines.mapIndexed { index, line ->
            val fields = line.split('	')
            require(fields.size == numFeatures + 1) { "$path:${index + 1}: expected ${numFeatures + 1} fields" }
            val label = fields[0].toFloatOrNull()
            require(label != null && (label == 0f || label == 1f)) {
                "$path:${index + 1}: expected a binary label"
            }
            CTRRow(label, fields.drop(1))
        }.toList()
    }

class CTRDataset private constructor(
    private val featureMaps: List<Map<String, Long>>,
    private val defaults: LongArray
) {
    val featureCount: Long get() = defaults.last() + 1

    fun encode(features: List<String>): LongArray {
        require(features.size == featureMaps.size)
        return LongArray(featureMaps.size) { field ->
            featureMaps[field].getOrDefault(features[field], defaults[field])
        }
    }

    fun asDataset(rows: List<CTRRow>, manager: NDManager, batchSize: Int, shuffle: Boolean): ArrayDataset {
        require(rows.isNotEmpty()) { "The dataset must contain at least one row." }
        val width = featureMaps.size
        val features = LongArray(rows.size * width)
        rows.forEachIndexed { index, row -> encode(row.features).copyInto(features, index * width) }
        val labels = FloatArray(rows.size) { rows[it].clicked }
        return ArrayDataset.Builder()
            .setData(manager.create(features, Shape(rows.size.toLong(), width.toLong())))
            .optLabels(manager.create(labels))
            .setSampling(batchSize, shuffle)
            .build()
    }

    companion object {
        fun fit(rows: List<CTRRow>, minFrequency: Int): CTRDataset {
            require(rows.isNotEmpty()) { "The training dataset must contain at least one row." }
            require(minFrequency > 0)
            val numFeatures = rows.first().features.size
            val defaults = LongArray(numFeatures)
            var offset = 0L
            val featureMaps = List(numFeatures) { field ->
                val counts = rows.groupingBy { it.features[field] }.eachCount()
                val categories = counts.filterValues { it >= minFrequency }.keys.sorted()
                val mapping = categories.withIndex().associate { (index, category) -> category to offset + index }
                defaults[field] = offset + categories.size
                offset = defaults[field] + 1
                mapping
            }
            return CTRDataset(featureMaps, defaults)
        }
    }
}
fun fitCtr(
    model: Model, train: ArrayDataset, test: ArrayDataset, learningRate: Float, epochs: Int, device: Device
) {
    require(epochs > 0)
    val optimizer = Optimizer.adam().optLearningRateTracker(Tracker.fixed(learningRate)).build()
    val loss = Loss.sigmoidBinaryCrossEntropyLoss()
    val config = DefaultTrainingConfig(loss).optOptimizer(optimizer).optDevices(arrayOf(device))
    model.newTrainer(config).use { trainer ->
        trainer.initialize(Shape(1, 34))
        val timer = StopWatch()
        for (epoch in 1..epochs) {
            timer.start()
            for (batch in trainer.iterateDataset(train)) {
                batch.use {
                    EasyTrain.trainBatch(trainer, batch)
                    trainer.step()
                }
            }
            val seconds = timer.stop()
            var correct = 0L
            var count = 0L
            var error = 0.0
            for (batch in trainer.iterateDataset(test)) {
                batch.use {
                    val logits = trainer.evaluate(batch.data).head()
                    val labels = batch.labels.head().reshape(logits.shape)
                    correct += logits.gt(0).toType(DataType.FLOAT32, false).eq(labels).sum().getLong()
                    count += labels.size()
                    error += loss.evaluate(NDList(labels), NDList(logits)).mean().getFloat() * labels.size()
                }
            }
            val accuracy = correct.toDouble() / count
            check(accuracy in 0.0..1.0 && error.isFinite())
            println("Epoch %2d: test BCE %.4f, accuracy %.3f, %.0f training examples/s".format(
                epoch, error / count, accuracy, train.size() / seconds
            ))
        }
    }
}
