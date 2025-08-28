from pyspark import SparkConf, SparkContext
import sys
import os
assert sys.version_info >= (3, 5) # make sure we have Python 3.5+

from pyspark.sql import SparkSession, types
from pyspark.sql.functions import col, lit, avg, count, sum as sum_, max as max_, min as min_, when, date_format

def main(inputs, output, spark):
    # Read inputs
    weather_df = spark.read.parquet(inputs)
    weather_df.repartition(10)

    # Extract severity number
    weather_df = weather_df.withColumn('sev_weather', \
        when(weather_df['Severity'] == 'Severe', lit(1)) \
        .when(weather_df['Severity'] == 'Heavy', lit(0.5)) \
        .otherwise(lit(0)) \
    )
    weather_df.cache()

    # Pivot number of each event type
    pivot_df = weather_df.groupBy(['City', 'Year', 'Month']).pivot('Type').count().fillna(value=0)

    # Aggregate metrics
    agg_df = weather_df.groupBy(['City', 'Year', 'Month']) \
        .agg( \
            sum_(col('sev_weather')).alias('NumSevereEvent'), \
            avg(col('DurationDays')).alias('AvgDurationDays'), \
            avg(weather_df['Precipitation(in)']).alias('AvgPrecip'), \
            max_(weather_df['Precipitation(in)']).alias('MaxPrecip'), \
        ) \
        .join(pivot_df, ['City', 'Year', 'Month']) \
        .orderBy(['City', 'Year', 'Month'], ascending=True)
    
    # Write metrics to output
    agg_df.write.mode('overwrite').parquet(os.path.join(output, "weather_city_month_metrics"))

    # Extract calculate weather score for good bad weather comparisons
    month_metric_df = agg_df.groupBy(['City', 'Month']).agg( \
        avg(col('NumSevereEvent')).alias('NumSevereEvent'), \
        sum_(col('AvgPrecip')).alias('AvgPrecip'), \
        sum_(col('Rain')).alias('Rain'), \
        sum_(col('Snow')).alias('Snow'), \
        sum_(col('Fog')).alias('Fog'), \
        sum_(col('Storm')).alias('Storm'), \
    ).withColumn('Score', -(col('AvgPrecip')*100 + col('NumSevereEvent') + col('Rain') + col('Snow')*10 + col('Storm')*10))
    month_metric_df.cache()

    # Find best and worst months for each city
    score_df = month_metric_df.groupBy('City').agg(max_(col('Score')).alias('MaxScore'), min_(col('Score')).alias('MinScore'))
    score_df = score_df.join( \
        month_metric_df, \
        (score_df['City'] == month_metric_df['City']) & (score_df['MaxScore'] == month_metric_df['Score']), \
        'left', \
    ).select(score_df['City'], col('Month').alias('BestMonth'), score_df['MinScore'])
    score_df = score_df.join( \
        month_metric_df, \
        (score_df['City'] == month_metric_df['City']) & (score_df['MinScore'] == month_metric_df['Score']), \
        'left', \
    ).select(score_df['City'], col('Month').alias('WorstMonth'), score_df['BestMonth'])

    score_df.write.mode('overwrite').parquet(os.path.join(output, "weather_best_worst_months"))

    # Cities ranked by weather conditions
    city_metric_df = month_metric_df.groupBy('City').agg( \
        sum_(col('Score')).alias('Score'), \
        sum_(col('AvgPrecip')).alias('Precip'), \
        sum_(col('Snow')).alias('Snow'), \
        sum_(col('Fog')).alias('Fog'), \
        sum_(col('Storm')).alias('Storm'), \
    )
    city_metric_df.cache()
    ranking_df = city_metric_df.select(
        max_(col('Score')).alias('BestScore'), \
        min_(col('Score')).alias('WorstScore'), \
        max_(col('Precip')).alias('MaxPrecip'), \
        max_(col('Snow')).alias('MaxSnow'), \
        max_(col('Fog')).alias('MaxFog'), \
        max_(col('Storm')).alias('MaxStorm'), \
    )
    ranking_df = ranking_df.join(city_metric_df, ranking_df['BestScore'] == city_metric_df['Score'], 'left') \
        .select([*ranking_df.columns, col('City').alias('BestWeather')])
    ranking_df = ranking_df.join(city_metric_df, ranking_df['WorstScore'] == city_metric_df['Score'], 'left') \
        .select([*ranking_df.columns, col('City').alias('WorstWeather')])
    ranking_df = ranking_df.join(city_metric_df, ranking_df['MaxPrecip'] == city_metric_df['Precip'], 'left') \
        .select([*ranking_df.columns, col('City').alias('MostRainy')])
    ranking_df = ranking_df.join(city_metric_df, ranking_df['MaxSnow'] == city_metric_df['Snow'], 'left') \
        .select([*ranking_df.columns, col('City').alias('MostSnowy')])
    ranking_df = ranking_df.join(city_metric_df, ranking_df['MaxFog'] == city_metric_df['Fog'], 'left') \
        .select([*ranking_df.columns, col('City').alias('MostFoggy')])
    ranking_df = ranking_df.join(city_metric_df, ranking_df['MaxStorm'] == city_metric_df['Storm'], 'left') \
        .select([*ranking_df.columns, col('City').alias('MostStormy')])
    
    # row = ranking_df.collect()[0]
    # rankings = "\n".join([f"{col}: {row[col]}" for col in ranking_df.columns])
    # print(rankings)

    ranking_df.write.mode('overwrite').parquet(os.path.join(output, "weather_rankings"))

if __name__ == '__main__':
    inputs = sys.argv[1]
    output = sys.argv[2]
    spark = SparkSession.builder.appName('Weather ETL').getOrCreate()
    assert spark.version >= '3.0' # make sure we have Spark 3.0+
    spark.sparkContext.setLogLevel('WARN')
    sc = spark.sparkContext
    main(inputs, output, spark)