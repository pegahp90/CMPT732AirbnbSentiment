from pyspark import SparkConf, SparkContext
import sys
import os
assert sys.version_info >= (3, 5) # make sure we have Python 3.5+

from pyspark.sql import SparkSession, types
from pyspark.sql.functions import col, lit, avg, count, sum as sum_, max as max_, min as min_, when, date_format

def main(review, weather, output, spark):
    # Read inputs
    review_df = spark.read.parquet(review).withColumnRenamed("city", "review_city")
    weather_df = spark.read.parquet(weather).withColumn("City", \
        when(col("City") == "New York", "New York City") \
        .when(col("City") == "Washington", "Washington DC") \
        .otherwise(col("City")))
    
    joined_df = review_df.join(weather_df, \
        (review_df['review_city'] == weather_df['City']) & (review_df['review_month'] == weather_df['Month']) & (review_df['review_year'] == weather_df['Year']), \
        'left', \
    )

    joined_df.write.partitionBy("Month").mode('overwrite').parquet(os.path.join(output, "review_weather_joined"))

if __name__ == '__main__':
    review = sys.argv[1]
    weather = sys.argv[2]
    output = sys.argv[3]
    spark = SparkSession.builder.appName('Weather ETL').getOrCreate()
    assert spark.version >= '3.0' # make sure we have Spark 3.0+
    spark.sparkContext.setLogLevel('WARN')
    sc = spark.sparkContext
    main(review, weather, output, spark)