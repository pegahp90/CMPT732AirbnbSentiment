from pyspark.sql import SparkSession
from pyspark.sql.functions import col, udf, regexp_replace, lower, trim
from pyspark.sql.types import StringType
import sys, os, subprocess
import nltk
from nltk.corpus import stopwords

contractions_dict = {
    "can't": "cannot",
    "won't": "will not",
    "I'm": "I am",
    "I've": "I have",
    "I'd": "I would",
    "I'll": "I will",
    "you've": "you have",
    "you'd": "you would",
    "you'll": "you will",
    "he's": "he is",
    "he'll": "he will",
    "she's": "she is",
    "she'll": "she will",
    "it's": "it is",
    "it'll": "it will",
    "they're": "they are",
    "they've": "they have",
    "they'll": "they will",
    "we're": "we are",
    "we've": "we have",
    "we'll": "we will",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "hasn't": "has not",
    "haven't": "have not",
    "hadn't": "had not",
    "can't": "cannot",
    "couldn't": "could not",
    "shouldn't": "should not",
    "mightn't": "might not",
    "mustn't": "must not",
    "needn't": "need not",
}

def expand_contractions(text):
    for contraction, expanded in contractions_dict.items():
        text = text.replace(contraction, expanded)
    return text

spark = SparkSession.builder.appName("Project AirBnB").getOrCreate()
spark.sparkContext.setLogLevel('WARN')

inputs = sys.argv[1]
output = sys.argv[2]
reviews_data = spark.read.parquet(os.path.join(inputs, "reviews_data.parquet"))
reviews_data = reviews_data.filter(col("comments").isNotNull() & (col("comments") != ""))


nltk.download('stopwords')
stopwords_list = stopwords.words('english')

custom_stopwords = ['airbnb', 'br']
negation_words = ['not', "n't", 'no', 'never', 'none', 'nothing', 'noone', 'nowhere', "do", "does"]
extended_stopwords = set(stopwords_list + custom_stopwords)

final_stopwords = extended_stopwords.difference(negation_words)
broadcast_stopwords = spark.sparkContext.broadcast(final_stopwords)

expand_contractions_udf = udf(expand_contractions, StringType())

expanded_reviews = reviews_data.withColumn(
    "expanded_comments", expand_contractions_udf(col("comments"))
)

reviews_data_cleaned = expanded_reviews.withColumn(
    "cleaned_comments",
    trim(
        regexp_replace(
            regexp_replace(
                regexp_replace(lower(col("expanded_comments")), r"http\S+|www\S+|@\S+", ""), r"[^a-zA-Z\s]", " "
            ),
            r"\s+", " "
        ))).drop("comments", "expanded_comments")

@udf(StringType())
def filter_stopwords(text):
    return " ".join([word for word in text.split() if word not in broadcast_stopwords.value])

reviews_data_cleaned = reviews_data_cleaned.withColumn(
    "filtered_comments",
    filter_stopwords(col("cleaned_comments"))
)
reviews_data_cleaned.show(1)


reviews_data_cleaned.write.parquet(os.path.join(output, "reviews_data_cleaned"), mode="overwrite")
