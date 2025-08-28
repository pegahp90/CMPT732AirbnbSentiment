import os,sys
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, FloatType
from pyspark.sql.functions import udf, col
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

inputs = sys.argv[1]
output = sys.argv[2]

spark = SparkSession.builder.appName("Project AirBnB").getOrCreate()
spark.sparkContext.setLogLevel('WARN')

reviews_data = spark.read.parquet(os.path.join(inputs, "reviews_data_cleaned"))
# reviews_data = reviews_data.limit(300)

reviews_data.cache()

analyzer_broadcast = spark.sparkContext.broadcast(SentimentIntensityAnalyzer())

def get_sentiment(review):
    if review is None or review.strip() == "":
        return None
    analyzer = analyzer_broadcast.value
    scores = analyzer.polarity_scores(review)
    sentiment_score = scores['compound']
    if sentiment_score > 0:
        label = "Positive"
    elif sentiment_score == 0:
        label = "Neutral"
    else:
        label = "Negative"
    return {"score": sentiment_score, "label": label}

sentiment_udf = udf(get_sentiment, StructType([
    StructField("score", FloatType(), True),
    StructField("label", StringType(), True)
]))

reviews_data = reviews_data.withColumn("sentiment", sentiment_udf(col("filtered_comments")))

## TODO: Need to split the sentiment col to score and label seperately and remove original col

reviews_data.select("filtered_comments", "sentiment").show(3, truncate=False)

# negative_count = reviews_data.filter(col("sentiment.label") == "Negative").count()
# print("Number of negative sentiment records:", negative_count)

# print("Sample Negative Sentiment Records:")
# reviews_data.filter(col("sentiment.label") == "Negative").select("filtered_comments", "sentiment").show(5, truncate=False)

total_records = reviews_data.count()
print("Total Records:", total_records)

# reviews_data = reviews_data.repartition(50)
reviews_data.select("id", "listing_id", "filtered_comments", "sentiment") \
    .write.parquet(os.path.join(output, "sentiment_analysis"), mode="overwrite")

spark.stop()
