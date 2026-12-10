open class FactorizationMachine(private val featureCount: Long, private val factors: Long) : AbstractBlock(1) {
    private val featureEmbedding = addParameter(Parameter.builder().setName("factors")
        .setType(Parameter.Type.WEIGHT).optShape(Shape(featureCount, factors)).build())
    private val firstOrder = addParameter(Parameter.builder().setName("linear")
        .setType(Parameter.Type.WEIGHT).optShape(Shape(featureCount, 1)).build())
    private val linear = addChildBlock("linearScale", Linear.builder().setUnits(1).build())

    override fun initializeChildBlocks(manager: NDManager, dataType: DataType, vararg inputShapes: Shape) {
        linear.initialize(manager, dataType, Shape(inputShapes[0][0], 1))
    }

    override fun getOutputShapes(inputShapes: Array<Shape>): Array<Shape> =
        arrayOf(Shape(inputShapes.first()[0], 1))

    protected fun embeddings(store: ParameterStore, ids: NDArray, training: Boolean): NDArray =
        Embedding.embedding(ids, store.getValue(featureEmbedding, ids.device, training), SparseFormat.DENSE).head()

    protected fun fmScore(store: ParameterStore, ids: NDArray, vectors: NDArray, training: Boolean): NDArray {
        val weights = store.getValue(firstOrder, ids.device, training)
        val first = Embedding.embedding(ids, weights, SparseFormat.DENSE).head().sum(intArrayOf(1))
        val linearScore = linear.forward(store, NDList(first), training).head()
        val interactions = vectors.sum(intArrayOf(1)).square().sub(vectors.square().sum(intArrayOf(1)))
        return linearScore.add(interactions.sum(intArrayOf(1), true).mul(0.5f))
    }

    override fun forwardInternal(store: ParameterStore, inputs: NDList, training: Boolean, params: PairList<String, Any>?): NDList {
        val ids = inputs.head()
        return NDList(fmScore(store, ids, embeddings(store, ids, training), training))
    }
}
