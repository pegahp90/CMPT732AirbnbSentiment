from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType,DateType
from pyspark.sql.functions import col, to_date, month, year, lit, broadcast, date_sub
import os
import sys

inputs = sys.argv[1]
output = sys.argv[2]
spark = SparkSession.builder.appName("Project AirBnB").getOrCreate()
spark.sparkContext.setLogLevel('WARN')

# main_folder_path = 'D://Anila//SFU//Term 1//Big Data Lab CMPT 732//Project//usa'
# cities = ['New York City', 'Seattle', 'Chicago']
cities = [
   "Asheville", "Austin", "Bozeman", "Broward County", "Cambridge", "Chicago",
   "Clark County NV", "Columbus", "Dallas", "Denver", "Fort Worth", "Hawaii",
  "Jersey City", "Los Angeles", "Nashville", "New Orleans", "New York City",
   "Newark", "Oakland", "Pacific Grove", "Portland", "Rhode Island", "Salem",
   "San Diego", "San Francisco", "San Mateo County", "Santa Clara County", 
   "Seattle", "Twin Cities MSA", "Washington DC"
]

listing_file = 'listings.csv'
listing_file2 = 'listings_detailed.csv'
reviews_file = 'reviews_detailed.csv'

reviews_schema = StructType([
    StructField("listing_id", StringType(), True),
    StructField("id", StringType(), True),
    StructField("date", StringType(), True),
    StructField("reviewer_id", StringType(), True),
    StructField("reviewer_name", StringType(), True),
    StructField("comments", StringType(), True),
])

listings_schema = StructType([
    StructField("id", StringType(), True),
    StructField("name", StringType(), True),
    StructField("host_id", StringType(), True),
    StructField("host_name", StringType(), True),
    StructField("neighbourhood_group", StringType(), True),
    StructField("neighbourhood", StringType(), True),
    StructField("latitude", DoubleType(), True),
    StructField("longitude", DoubleType(), True),
    StructField("room_type", StringType(), True),
    StructField("price", IntegerType(), True),
    StructField("minimum_nights", IntegerType(), True),
    StructField("number_of_reviews", IntegerType(), True),
    StructField("last_review", DateType(), True),
    StructField("reviews_per_month", DoubleType(), True),
    StructField("calculated_host_listings_count", IntegerType(), True),
    StructField("availability_365", IntegerType(), True),
    StructField("number_of_reviews_ltm", IntegerType(), True),
    StructField("license", StringType(), True)
])

reviews_data = spark.createDataFrame([], schema=reviews_schema)
listings_data = spark.createDataFrame([], schema=listings_schema)
# listings_detailed_data = spark.createDataFrame([], schema=None)

# for subfolder in os.listdir(inputs):
for subfolder in cities:
    subfolder_path = os.path.join(inputs, subfolder)

    # Read reviews data
    file_path1 = os.path.join(subfolder_path, reviews_file)
    read_df_1 = spark.read.csv(file_path1, header=True, inferSchema=True, multiLine=True, escape='"')
    read_df_1 = read_df_1.withColumn("city", lit(subfolder))
    reviews_data = reviews_data.unionByName(read_df_1, allowMissingColumns=True)

    # Read listings data
    file_path2 = os.path.join(subfolder_path, listing_file)
    read_df_2 = spark.read.csv(file_path2, header=True, inferSchema=True, multiLine=True, escape='"')
    listings_data = listings_data.unionByName(read_df_2, allowMissingColumns=True)

    # # Read detailed listings data
    # file_path3 = os.path.join(subfolder_path, listing_file2)
    # read_df_3 = spark.read.csv(file_path3, header=True, inferSchema=True, multiLine=True, escape='"')
    # listings_detailed_data = listings_detailed_data.unionByName(read_df_3, allowMissingColumns=True)
print("listing IDs in reviews data:", reviews_data.select('listing_id').distinct().count())
reviews_data.show(5)
listings_data.show(5)
# listings_detailed_data.show(5)

# Extract month and year columns from the date column in reviews data
reviews_data = reviews_data.withColumn("date", to_date(col("date"), "yyyy-MM-dd"))
reviews_data = reviews_data.withColumn("date", date_sub(col("date"), 7)) 
reviews_data = reviews_data.withColumn("review_month", month(col("date")))
reviews_data = reviews_data.withColumn("review_year", year(col("date")))
reviews_data.cache()

listings_data = listings_data.withColumnRenamed("id", "listing_id")
reviews_data.show(5)
listings_data.show(5)

## Adding a details from listings data to the reviews data
reviews2 = reviews_data.join(
    broadcast(listings_data.select("listing_id", "name", "host_name", "neighbourhood", "price")),
    on="listing_id",
    how="left"
)

reviews2.cache()
reviews2.show(5)

reviews_data.write.mode('overwrite').parquet(os.path.join(output, "reviews_data.parquet"))
listings_data.write.mode('overwrite').parquet(os.path.join(output, "listings_data.parquet"))
reviews2.write.mode('overwrite').parquet(os.path.join(output, "reviews2.parquet"))

