from pyspark.sql import SparkSession
from pyspark.sql.types import StringType, ArrayType
from pyspark.sql.functions import udf, col, explode
import sys, os, subprocess
from pyspark.ml.feature import Tokenizer, NGram
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import math

def install_package(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])

try:
    import spacy
except ImportError:
    install_package("spacy")

try:
    import en_core_web_sm
except ImportError:
    install_package("spacy")
    subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])

import spacy

nlp = spacy.load("en_core_web_sm")

def lemmatize_words_spacy(words):
    if not words:
        return []
    else:
        return [nlp(word)[0].lemma_ if word.strip() else "" for word in words if word.strip()]

lemmatize_udf_spacy = udf(lemmatize_words_spacy, ArrayType(StringType()))

inputs = sys.argv[1]
spark = SparkSession.builder.appName("Project AirBnB").getOrCreate()
spark.sparkContext.setLogLevel('WARN')

df = spark.read.parquet(os.path.join(inputs, "review_with_sentiment_review_level.parquet"))
df = df.filter(col("negative") >= 0.5)

bigram_pdf_path = "bigrams_analysis.pdf"
trigram_pdf_path = "trigrams_analysis.pdf"

def pdf_generation(df, ngram_num, pdf_path, title_prefix, color):
    pdf_pages = PdfPages(pdf_path)
    cities = df.select("city").distinct().rdd.flatMap(lambda x: x).collect()
    plots_per_page = 4

    num_pages = math.ceil(len(cities) / plots_per_page)
    for page in range(num_pages):
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()

        for i, city in enumerate(cities[page * plots_per_page:(page + 1) * plots_per_page]):
            city_df = df.filter(col("city") == city)

            tokenizer = Tokenizer(inputCol='filtered_comments', outputCol='tokens')
            token_df = tokenizer.transform(city_df)

            token_df = token_df.withColumn("lemmatized", lemmatize_udf_spacy(token_df['tokens']))

            ngram = NGram(n=ngram_num, inputCol="lemmatized", outputCol=f"{ngram_num}grams")
            reviews_with_ngrams = ngram.transform(token_df)
            exploded_ngrams = reviews_with_ngrams.select(explode(col(f"{ngram_num}grams")).alias("ngram"))
            ngram_counts = exploded_ngrams.groupBy("ngram").count()
            top_ngrams = ngram_counts.orderBy(col("count").desc()).limit(20)

            top_ngrams_pd = top_ngrams.toPandas()
            ax = axes[i]
            ax.bar(top_ngrams_pd['ngram'], top_ngrams_pd['count'], color=color, alpha=0.7)
            ax.set_title(f"{title_prefix} for {city}")
            ax.set_xticklabels(top_ngrams_pd['ngram'], rotation=45, ha='right')
            ax.set_ylabel("Frequency")
            ax.set_xlabel(f"{ngram_num}-grams")

        for j in range(len(cities[page * plots_per_page:(page + 1) * plots_per_page]), plots_per_page):
            fig.delaxes(axes[j])

        plt.tight_layout()
        pdf_pages.savefig(fig)
        plt.close(fig)

    pdf_pages.close()
    print(f"{title_prefix} saved to {pdf_path}")

pdf_generation(df, ngram_num=2, pdf_path=bigram_pdf_path, title_prefix="Top Bigrams", color='blue')
pdf_generation(df, ngram_num=3, pdf_path=trigram_pdf_path, title_prefix="Top Trigrams", color='orange')
