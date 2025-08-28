from pyspark.sql import SparkSession
from pyspark.sql.functions import count, avg, sum, col, explode, split, lower, when, collect_list, max, min
import os
import sys

def main(inputs, output):
    reviews_listings_df = spark.read.parquet(os.path.join(inputs, "reviews_listings_df.parquet"))
    reviews_listings_df.cache()

    # average price, numbers of reviews, avg min nights, total availibity by month and year and city
    agg_month_year_city_df = reviews_listings_df.groupBy("review_year","review_month","city").agg(
        avg("price").alias("avg_price"),
        max("price").alias("max_price"),
        min("price").alias("min_price"),
        count("*").alias("num_reviews"),
        sum("availability_365").alias("total_availability"),
        avg("minimum_nights").alias("avg_minimum_nights"),
        sum(col("price") * col("availability_365")).alias("estimated_revenue")).orderBy("review_year","review_month","city")
    agg_month_year_city_df.show()

    # Group by neighborhood, city, month, year and calculate average price
    avg_price_neighborhood_df = reviews_listings_df.groupBy("review_year","review_month","city", "neighbourhood").agg(
        avg("price").alias("avg_price"),
        max("price").alias("max_price"),
        min("price").alias("min_price"),
        count("*").alias("num_reviews"),
        sum("availability_365").alias("total_availability"),
        avg("minimum_nights").alias("avg_minimum_nights"),
        sum(col("price") * col("availability_365")).alias("estimated_revenue")).orderBy("review_year","review_month","city")
    avg_price_neighborhood_df.show()

    room_type_counts_df = reviews_listings_df.groupBy("review_year", "review_month", "city", "room_type").count().orderBy("review_year","review_month","city")
    room_type_counts_df.show()

    # Aggregate by month and city to find seasonal trends
    seasonal_trends_df = reviews_listings_df.groupBy("city","review_month").agg(
        count("*").alias("num_reviews"),
        avg("price").alias("avg_price")).orderBy("city","review_month")
    seasonal_trends_df.show()

    # avg price, numbers of reviews, avg min nights by city
    agg_city_df = reviews_listings_df.groupBy("city").agg(
        avg("price").alias("avg_price_city"),
        count("listing_id").alias("num_review_city"),
        avg("minimum_nights").alias("avg_min_nights_city"))
    agg_city_df.show()
    
    # Estimate potential revenue by host and city
    host_type_df = reviews_listings_df.withColumn(
        "host_type",when(col("calculated_host_listings_count") > 5, "Professional").otherwise("Casual"))
    host_revenue_type_df = host_type_df.groupBy("host_type", "city").agg(
        sum(col("price") * col("availability_365")).alias("total_revenue"),
        count("host_id").alias("num_hosts")).withColumn("avg_revenue_per_host", col("total_revenue") / col("num_hosts"))
    host_revenue_type_df.show()

    # Group by minimum nights, impact of min nights on reviews
    min_nights_impact_df = reviews_listings_df.groupBy("minimum_nights").agg(
        avg("number_of_reviews").alias("avg_reviews"),
        count("*").alias("num_listings")).orderBy("minimum_nights")
    min_nights_impact_df.show()


    agg_month_year_city_df.write.parquet(os.path.join(output, "agg_month_year_city_df.parquet"), mode="overwrite")
    host_revenue_type_df.write.parquet(os.path.join(output, "host_revenue_df.parquet"), mode="overwrite")
    avg_price_neighborhood_df.write.parquet(os.path.join(output, "avg_price_neighborhood_df.parquet"), mode="overwrite")
    seasonal_trends_df.write.parquet(os.path.join(output, "seasonal_trends_df.parquet"), mode="overwrite")
    min_nights_impact_df.write.parquet(os.path.join(output, "min_nights_impact_df.parquet"), mode="overwrite")
    agg_city_df.write.parquet(os.path.join(output, "agg_city_df.parquet"), mode="overwrite")
    room_type_counts_df.write.parquet(os.path.join(output, "room_type_counts_df.parquet"), mode="overwrite")


if __name__ == '__main__':
    inputs = sys.argv[1]
    output = sys.argv[2]
    spark = SparkSession.builder.appName("Project AirBnB").getOrCreate()
    assert spark.version >= '3.0' # make sure we have Spark 3.0+
    spark.sparkContext.setLogLevel('WARN')
    sc = spark.sparkContext
    main(inputs, output)