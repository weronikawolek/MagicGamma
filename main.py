from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml import Pipeline
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

spark = SparkSession.builder \
    .appName("Magic Gamma Telescope") \
    .getOrCreate()

raw_data = spark.read.csv("magic_gamma.csv", header=False, inferSchema=True)

column_names = [
    "fLength", "fWidth", "fSize", "fConc", "fConc1",
    "fAsym", "fM3Long", "fM3Trans", "fAlpha", "fDist", "class"
]
data = raw_data.toDF(*column_names)

print("Dataset schema:")
data.printSchema()

label_indexer = StringIndexer(inputCol="class", outputCol="label")

feature_cols = column_names[:-1]
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")

train_data, test_data = data.randomSplit([0.7, 0.3], seed=1200)

print(f"Train data: {train_data.count()}")
print(f"Test data: {test_data.count()}")

gbt = GBTClassifier(labelCol="label", featuresCol="features")

paramGrid = ParamGridBuilder() \
    .addGrid(gbt.maxDepth, [5, 10]) \
    .addGrid(gbt.maxIter, [20, 50]) \
    .build()

cvEvaluator = BinaryClassificationEvaluator(metricName="areaUnderROC")

cv = CrossValidator(estimator=gbt,
                    estimatorParamMaps=paramGrid,
                    evaluator=cvEvaluator,
                    numFolds=3)

pipeline = Pipeline(stages=[label_indexer, assembler, cv])

print("Model training")
cv_model = pipeline.fit(train_data)

best_model = cv_model.stages[-1].bestModel
print(f"Best model parameters: Max Depth: {best_model.getMaxDepth()}, Max Iter: {best_model.getMaxIter()}")

predictions = cv_model.transform(test_data)

predictions.select("class", "label", "prediction", "probability").show(10)

# 9. Ewaluacja
evaluator_acc = MulticlassClassificationEvaluator(
    labelCol="label", predictionCol="prediction", metricName="accuracy")
accuracy = evaluator_acc.evaluate(predictions)

evaluator_prc = MulticlassClassificationEvaluator(
    labelCol="label", predictionCol="prediction", metricName="weightedPrecision")
precision = evaluator_prc.evaluate(predictions)

evaluator_rcl = MulticlassClassificationEvaluator(
    labelCol="label", predictionCol="prediction", metricName="weightedRecall")
recall = evaluator_rcl.evaluate(predictions)

evaluator_auc = BinaryClassificationEvaluator(
    labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
auc = evaluator_auc.evaluate(predictions)

print(f"Accuracy: {accuracy:.2%}")
print(f"Precision: {precision:.2%}")
print(f"Recall: {recall:.2%}")
print(f"Area Under ROC (AUC): {auc:.4f}")

spark.stop()