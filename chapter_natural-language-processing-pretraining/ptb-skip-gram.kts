import jp.live.ugai.d2j.timemachine.Vocab
import org.apache.commons.math3.distribution.EnumeratedDistribution

fun readPTB(): List<List<String>> {
    val trainingFile = Paths.get("ptb", "ptb.train.txt")
    if (!Files.isRegularFile(trainingFile)) {
        Files.createDirectories(trainingFile.parent)
        val stagingDir = Files.createTempDirectory(trainingFile.parent.toAbsolutePath(), ".extract-")
        try {
            val connection = URI("https://d2l-data.s3-accelerate.amazonaws.com/ptb.zip").toURL().openConnection()
            connection.connectTimeout = 15_000
            connection.readTimeout = 30_000
            connection.getInputStream().use { input -> ZipUtils.unzip(input, stagingDir) }
            val stagedTrainingFile = stagingDir.resolve(trainingFile)
            check(Files.isRegularFile(stagedTrainingFile)) {
                "The PTB archive must contain ptb/ptb.train.txt."
            }
            Files.move(stagedTrainingFile, trainingFile, StandardCopyOption.REPLACE_EXISTING)
        } finally {
            Utils.deleteQuietly(stagingDir)
        }
    }
    return Files.readAllLines(trainingFile).map { it.trim().split(" ") }
}

fun subSampling(sentences: List<List<String>>, vocab: Vocab): List<List<String>> {
    // Exclude unknown words so that index 0 can be used for padding.
    val knownSentences = sentences.map { sentence ->
        sentence.filter { vocab.getIdx(it) != vocab.unk }
    }
    val counter = Vocab.countCorpus2D(knownSentences)
    val numTokens = counter.values.sum()
    return knownSentences.map { sentence ->
        sentence.filter { token ->
            val keepProbability = kotlin.math.sqrt(1e-4 * numTokens / counter.getValue(token))
            kotlin.random.Random.nextDouble() < keepProbability
        }
    }
}


fun getCentersAndContext(
        corpus: List<List<Int>>, maxWindowSize: Int): kotlin.Pair<List<Int>, List<List<Int>>> {
    var centers = mutableListOf<Int>()
    val contexts = mutableListOf<List<Int>>()

    for (line in corpus) {
        // Each sentence needs at least 2 words to form a "central target word
        // - context word" pair
        if (line.size < 2) {
            continue;
        }
        centers.addAll(line)
        for (i in 0 until line.size) { // Context window centered at i
            val windowSize = kotlin.random.Random.nextInt(maxWindowSize) + 1;
            val indices =
                    (Math.max(0, i - windowSize) until Math.min(line.size, i + 1 + windowSize)).toMutableList()
            // Exclude the central target word from the context words
            indices.remove(i)
            val context = indices.map { line[it] }
            contexts.add(context);
        }
    }
    return kotlin.Pair(centers, contexts);
}

class RandomGenerator(samplingWeights: Map<Int, Double>) {
    private val distribution = EnumeratedDistribution(
        samplingWeights.map { (token, weight) -> org.apache.commons.math3.util.Pair(token, weight) }
    )
    private var candidates = emptyArray<Int>()
    private var index = 0

    fun draw(): Int {
        if (index == candidates.size) {
            candidates = distribution.sample(10_000, emptyArray<Int>())
            index = 0
        }
        return candidates[index++]
    }
}


fun getNegatives(allContexts: List<List<Int>>, corpus: List<List<Int>>, K: Int): List<List<Int>> {
    val counter = Vocab.countCorpus2D(corpus)
    val samplingWeights = counter.mapValues { (_, count) -> Math.pow(count.toDouble(), 0.75) }
    val allNegatives = mutableListOf<List<Int>>()
    val generator = RandomGenerator(samplingWeights)
    for (contexts in allContexts) {
        val negatives = mutableListOf<Int>()
        while (negatives.size < contexts.size * K) {
            val neg = generator.draw();
            // Noise words cannot be context words
            if (!contexts.contains(neg)) {
                negatives.add(neg);
            }
        }
        allNegatives.add(negatives);
    }
    return allNegatives;
}

fun loadDataPTB(
    batchSize: Int, maxWindowSize: Int, numNoiseWords: Int, manager: NDManager
): kotlin.Pair<ArrayDataset, Vocab> {
    val sentences = readPTB()
    val vocab = Vocab(sentences, 10, emptyList())
    val corpus = subSampling(sentences, vocab).map { vocab.getIdxs(it) }
    val (allCenters, allContexts) = getCentersAndContext(corpus, maxWindowSize)
    val limit = Integer.getInteger("DATASET_LIMIT", Int.MAX_VALUE)
    require(limit > 0)
    val centers = allCenters.take(limit)
    val contexts = allContexts.take(limit)
    val negatives = getNegatives(contexts, corpus, numNoiseWords)
    val capacity = contexts.indices.maxOf { contexts[it].size + negatives[it].size }
    val shape = Shape(centers.size.toLong(), capacity.toLong())
    val ids = IntArray(centers.size * capacity)
    val mask = FloatArray(ids.size)
    val labels = FloatArray(ids.size)
    for (row in centers.indices) {
        val start = row * capacity
        val selected = contexts[row] + negatives[row]
        for ((column, id) in selected.withIndex()) {
            ids[start + column] = id
            mask[start + column] = 1f
            labels[start + column] = if (column < contexts[row].size) 1f else 0f
        }
    }
    val dataset = ArrayDataset.Builder().setData(
        manager.create(centers.toIntArray()).reshape(-1, 1), manager.create(ids, shape),
        manager.create(mask, shape), manager.create(labels, shape)
    ).setSampling(batchSize, true).build()
    return dataset to vocab
}
