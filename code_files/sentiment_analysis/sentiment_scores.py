import os
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import nltk
nltk.download('words')
from nltk.corpus import words

import sys
assert sys.version_info >= (3, 5) # make sure we have Python 3.5+

from pyspark.sql import SparkSession, Row
from pyspark.sql.functions import col, lit, udf, count, avg
from pyspark.sql.types import ArrayType, FloatType

sentAnalyzer = SentimentIntensityAnalyzer()

spark = SparkSession.builder.appName('Sentiment').getOrCreate()
spark.sparkContext.setLogLevel('WARN')
sc = spark.sparkContext

inputs = sys.argv[1]
output = sys.argv[2]

def get_review_sent(review):
    sentiment = sentAnalyzer.polarity_scores(review)
    return [sentiment["neg"], sentiment["neu"], sentiment["pos"], sentiment["compound"]]

sentimentUDF = udf(lambda x: get_review_sent(x),ArrayType(FloatType()))

reviews_df = spark.read.parquet(inputs)

reviews_df = reviews_df.repartition(20)

reviews_df = reviews_df \
    .withColumn("sent", sentimentUDF(col("filtered_comments"))) \
    .withColumn("negative", col("sent").getItem(0)) \
    .withColumn("neutral", col("sent").getItem(1)) \
    .withColumn("positive", col("sent").getItem(2)) \
    .withColumn("compound", col("sent").getItem(3)) \
    .drop(col("sent"))

reviews_df = reviews_df.select("review_month", "review_year", "city", "negative", "neutral", "positive", "compound") \
    .withColumnRenamed("city", "review_city") \
    .groupBy(["review_month", "review_year", "review_city"]) \
    .agg( \
        avg(col("negative")).alias("neg_sentiment"), \
        avg(col("neutral")).alias("neu_sentiment"), \
        avg(col("positive")).alias("pos_sentiment"), \
        avg(col("compound")).alias("compound_sentiment"), \
    )
reviews_df.cache()
reviews_df.write.mode('overwrite').parquet(os.path.join(output, "review_with_sentiment_score"))

metrics_df = spark.read.parquet("project/review_weather_joined")

metrics_df = metrics_df.join(reviews_df, \
    (reviews_df['review_city'] == metrics_df['review_city']) & (reviews_df['review_month'] == metrics_df['review_month']) & (reviews_df['review_year'] == metrics_df['review_year']), \
    "left", \
).drop(reviews_df['review_month'], reviews_df['review_year'], reviews_df['review_city'])

metrics_df.write.mode('overwrite').parquet(os.path.join(output, "review_weather_with_sentiment_score"))
metrics_df.write.option("header",True).mode('overwrite').csv("sentdata")