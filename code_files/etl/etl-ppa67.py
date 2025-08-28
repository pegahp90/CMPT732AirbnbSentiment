from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sum
import os
import sys

def main(inputs, output):
    reviews_data = spark.read.parquet(os.path.join(inputs, "reviews_data.parquet"))
    listings_data = spark.read.parquet(os.path.join(inputs, "listings_data.parquet"))
    reviews_data.cache()
    listings_data.cache()

    # reviews_data
    reviews_data.describe().show()
    reviews_data.printSchema()
    print("Number of rows for reviews data:", reviews_data.count())
    reviews_data.select([sum(col(c).isNull().cast("int")).alias(c) for c in reviews_data.columns]).show()

    # Remove unused cols: "reviewer_name"
    reviews_select_data = reviews_data.select("id","reviewer_id","listing_id", "date", "review_month", "review_year", "comments", "city")
    # Filter out empty/nulls
    #reviews_select_data.dropna()
    reviews_filter1_data = reviews_select_data.filter(
    ((col("comments").isNotNull()) & (col("comments") != "")) &
        ((col("listing_id").isNotNull()) & (col("listing_id") != "")) &
        (col("date").isNotNull())
    )
    # Filter by date Jan 2016 to Dec 2022
    reviews_filter2_data = reviews_filter1_data.filter(
        (col("review_year") >= 2016) & (col("review_year") <= 2022)
    )
    # Drop rows that are exact duplicates across 'id', 'listing_id', and 'comments'
    reviews_df = reviews_filter2_data.dropDuplicates(["listing_id", "comments"])
    reviews_df.show(5)

    # listings_data
    listings_data.describe().show()
    listings_data.printSchema()
    print("Number of rows for listings data:", listings_data.count())
    listings_data.select([sum(col(c).isNull().cast("int")).alias(c) for c in listings_data.columns]).show()

    # Remove unused cols: "host_name", "name", "neighbourhood_group", "latitude", "longitude", "last_review", "reviews_per_month","number_of_reviews_ltm", "license"
    listings_select_data = listings_data.select(
        "host_id",
        "listing_id",
        "neighbourhood",
        "room_type",
        "price",
        "number_of_reviews",
        "minimum_nights",
        "availability_365",
        "calculated_host_listings_count"
    )
    # Filter out empty/nulls
    #listings_select_data.dropna()
    listings_filter1_data = listings_select_data.filter(
        col("listing_id").isNotNull() &
        col("price").isNotNull() & 
        col("name").isNotNull()
    )
    # Drop rows that are exact duplicates 'listing_id'
    listings_df = listings_filter1_data.dropDuplicates(["listing_id"])
    listings_df.show(5)

    # Join reviews_data and listing_data
    reviews_listings_df = reviews_df.join(listings_df, on="listing_id", how="inner")
    reviews_listings_df.show(10)

    reviews_df.write.parquet(os.path.join(output, "reviews_df.parquet"), mode="overwrite")
    listings_df.write.parquet(os.path.join(output, "listings_df.parquet"), mode="overwrite")
    reviews_listings_df.write.parquet(os.path.join(output, "reviews_listings_df.parquet"), mode="overwrite")


if __name__ == '__main__':
    inputs = sys.argv[1]
    output = sys.argv[2]
    spark = SparkSession.builder.appName("Project AirBnB").getOrCreate()
    assert spark.version >= '3.0' # make sure we have Spark 3.0+
    spark.sparkContext.setLogLevel('WARN')
    sc = spark.sparkContext
    main(inputs, output)
