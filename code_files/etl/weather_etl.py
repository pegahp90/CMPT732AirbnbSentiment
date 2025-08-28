from pyspark import SparkConf, SparkContext
import sys
import os
assert sys.version_info >= (3, 5) # make sure we have Python 3.5+

from pyspark.sql import SparkSession, types
from pyspark.sql.functions import col, lit, from_utc_timestamp, year, month, ceil
from pyspark.sql.types import StringType, FloatType, StructType, StructField

weather_schema = StructType([
    StructField('EventId', StringType()),
    StructField('Type', StringType()),
    StructField('Severity', StringType()),
    StructField('StartTime(UTC)', StringType()),
    StructField('EndTime(UTC)', StringType()),
    StructField('Precipitation(in)', FloatType()),
    StructField('TimeZone', StringType()),
    StructField('AirportCode', StringType()),
    StructField('LocationLat', StringType()),
    StructField('LocationLng', StringType()),
    StructField('City', StringType()),
    StructField('County', StringType()),
    StructField('State', StringType()),
    StructField('ZipCode', StringType()),
])

timezone_lst = [
    ('US/Eastern', 'EST'),
    ('US/Central', 'CST'),
    ('US/Mountain', 'MST'),
    ('US/Pacific', 'PST'),
]

cols_to_keep = [
    'EventId',
    'Type',
    'Severity',
    'StartTime',
    'EndTime',
    'Precipitation(in)',
    'State',
    'County',
    'City',
    'Year',
    'Month',
    'DurationDays',
]

SEC_IN_DAY = 86400

def main(inputs, output, spark):
    # Read inputs
    weather_df = spark.read.option("header", True).csv(inputs, schema=weather_schema)
    timezone_df = spark.createDataFrame(timezone_lst, ['TimeZone', 'ZoneID'])

    # Filter nulls
    weather_df = weather_df.where(col('Type').isNotNull() & col('Precipitation(in)').isNotNull() & col('City').isNotNull())

    # Interpret timezones
    weather_df = weather_df.join(timezone_df.hint("broadcast"), 'TimeZone', 'left')
    weather_df = weather_df.withColumn('StartTime', from_utc_timestamp(col('StartTime(UTC)'), col('ZoneID')))
    weather_df = weather_df.withColumn('EndTime', from_utc_timestamp(col('EndTime(UTC)'), col('ZoneID')))

    # Calculate additional cols
    weather_df = weather_df.withColumn('Year', year(col('StartTime'))) \
        .withColumn('Month', month(col('StartTime'))) \
        .withColumn('DurationDays', ceil((col("EndTime") - col("StartTime")).cast("long")/SEC_IN_DAY))
    weather_df = weather_df.select(cols_to_keep)
    
    # Write to output
    weather_df.write.mode('overwrite').parquet(os.path.join(output, "weather_data.parquet"))

if __name__ == '__main__':
    inputs = sys.argv[1]
    output = sys.argv[2]
    spark = SparkSession.builder.appName('Weather ETL').getOrCreate()
    assert spark.version >= '3.0' # make sure we have Spark 3.0+
    spark.sparkContext.setLogLevel('WARN')
    sc = spark.sparkContext
    main(inputs, output, spark)
