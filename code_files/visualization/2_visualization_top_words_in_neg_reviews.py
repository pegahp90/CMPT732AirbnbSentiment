import os
import sys
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, udf, explode
from pyspark.ml.feature import RegexTokenizer
import matplotlib.pyplot as plt

spark = SparkSession.builder.appName('Sentiment').getOrCreate()
spark.sparkContext.setLogLevel('WARN')

inputs = sys.argv[1]

# reviews_df = spark.read.csv(os.path.join(inputs, "sentiment_analysis_results.csv"), header=True, inferSchema=True)
reviews_df = spark.read.parquet(os.path.join(inputs, "review_with_sentiment_review_level.parquet"))
reviews_df = reviews_df.filter(col("negative") >= 0.5)
print("Number of negative sentiment records:", reviews_df.count())

tokenizer = RegexTokenizer(inputCol="filtered_comments", outputCol="tokens", pattern="\\W")
tokenized_df = tokenizer.transform(reviews_df)

negation_words = {'not', 'no', 'never', 'none', 'nobody', 'nothing', 'neither', 'nowhere', 'place', 'stay'}

def filter_words(word):
    if len(word) > 2 and word.lower() not in negation_words:
        return word
    return None

filter_words_udf = udf(filter_words)

exploded_df = tokenized_df.withColumn("word", explode(col("tokens")))
filtered_words_df = exploded_df.withColumn("filtered_word", filter_words_udf(col("word"))).filter(col("filtered_word").isNotNull())

word_counts_df = filtered_words_df.groupBy("filtered_word").count()
top_words_df = word_counts_df.orderBy(col("count").desc())
top_words_df.show(30, truncate=False)

top_words_pd = top_words_df.limit(30).toPandas()
top_words_dict = dict(zip(top_words_pd['filtered_word'], top_words_pd['count']))

plt.figure(figsize=(12, 6))
plt.bar(top_words_pd['filtered_word'], top_words_pd['count'], color='blue', alpha=0.7)
plt.xticks(rotation=45)
plt.title("Top 30 Keywords in Negative Sentiments")
plt.xlabel("Words")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("top_keywords_in_negative_reviews.png", format='png', dpi=300, bbox_inches='tight')
plt.close()
