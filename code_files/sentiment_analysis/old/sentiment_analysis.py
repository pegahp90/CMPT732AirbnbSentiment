from pyspark.sql import SparkSession
from pyspark.sql.types import StringType, ArrayType, FloatType
from pyspark.sql.functions import udf, col, when
import sys, os, subprocess
from pyspark.ml.feature import Tokenizer, NGram

def install_package(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])

# Install and load SpaCy
try:
    import spacy
except ImportError:
    install_package("spacy")

try:
    import en_core_web_sm
except ImportError:
    subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])

import spacy

# Load SpaCy model
nlp = spacy.load("en_core_web_sm")

def lemmatize_words_spacy(words):
    if not words:
        return []
    else:
        return [nlp(word)[0].lemma_ if word.strip() else "" for word in words if word.strip()]

lemmatize_udf_spacy = udf(lemmatize_words_spacy, ArrayType(StringType()))

# Install and load NLTK
try:
    import nltk
except ImportError:
    install_package("nltk")
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

nltk.download('vader_lexicon')
sid = SentimentIntensityAnalyzer()

# UDF for sentiment analysis
def bigram_sentiment(bigrams):
    if not bigrams:
        return 0.0
    sentiment_score = 0.0
    count = 0
    for bigram in bigrams:
        sentiment = sid.polarity_scores(bigram)['compound']
        sentiment_score += sentiment
        count += 1
    return sentiment_score / count if count > 0 else 0.0

sentiment_udf = udf(bigram_sentiment, FloatType())

# Input and output paths
inputs = sys.argv[1]
output = sys.argv[2]

# Spark session
spark = SparkSession.builder.appName("Project AirBnB").getOrCreate()
spark.sparkContext.setLogLevel('WARN')

# Load data
reviews_data = spark.read.parquet(os.path.join(inputs, "reviews_data_cleaned.parquet"))
df = reviews_data.select("listing_id", "id", "reviewer_id", "filtered_comments")
df.show(30)

# Tokenization
tokenizer = Tokenizer(inputCol='filtered_comments', outputCol='tokens')
token_df = tokenizer.transform(df)
token_df.show(30)

# Lemmatization
lem_df = token_df.withColumn("lemmatized", lemmatize_udf_spacy(token_df['tokens']))
lem_df.show(30, truncate=False)

# Generate bigrams
ngram = NGram(n=2, inputCol="lemmatized", outputCol="bigrams")
reviews_with_bigrams = ngram.transform(lem_df)
reviews_with_bigrams.show(30)

# Sentiment analysis on bigrams
reviews_with_sentiment = reviews_with_bigrams.withColumn(
    "sentiment_score", sentiment_udf(reviews_with_bigrams["bigrams"])
)

# Categorize sentiment scores into positive, neutral, and negative
reviews_with_sentiment = reviews_with_sentiment.withColumn(
    "sentiment_category",
    when(col("sentiment_score") > 0.5, "positive")
    .when(col("sentiment_score") < -0.5, "negative")
    .otherwise("neutral")
)

# Show results with sentiment categories
reviews_with_sentiment.show(30, truncate=False)

# Final output
final_df = reviews_with_sentiment.select(
    "listing_id", "id", "reviewer_id", "sentiment_score", "sentiment_category"
)
final_df.show(30)

# Write output
final_df.write.parquet(os.path.join(output, "bigrams_with_sentiment_and_categories.parquet"), mode="overwrite")
