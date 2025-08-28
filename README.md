# CMPT732: Sentiment Analysis on Airbnb Reviews 

### Project Overview

This project focuses on analyzing Airbnb reviews with respect to the weather data to uncover trends and insights. By leveraging Natural Language Processing (NLP) techniques, we processed and analyzed text-heavy review data to extract meaningful patterns and sentiment insights. Combining this with weather data from local reports, we explored correlations and identified a few patterns on how the weather data impacted airbnb reviews

### Data Flow
<img src="https://github.sfu.ca/wza117/CMPT732AirbnbSentiment/blob/main/jobs.png" width="400" />

### Approach

1. Data Collection and Cleaning
We combined the Airbnb data from multiple city folders and merged these datasets, we performed basic cleaning and removed unnecessary fields. We also have the local weather data which required preprocessing such as cleaning, aggregating, and transforming the raw data to suit the airbnb data requirements and analyses. Our airbnb analysis is limied to only the US Cities.

2. Data Integration
To analyze the relationship between weather events and Airbnb reviews, we merged the two datasets based on common attributes: year, month, and city. This integration focused on the overlapping data period (2016–2022), ensuring a consistent timeframe for analysis.

3. Text Preprocessing
We performed the below text preprocessing on reviews data to extract sentiment and valuable keywords:
	• Removal of special characters, URLs, and non-alphabetic content.
	
	• Case conversion, removal of empty spaces
	
	• Stopword removal to filter out unnecessary words
	
	• Made sure important words such as negattion terms aren't filtered out during stopword removal

4. Tokenization and N-gram Processing
Tokenization broke the cleaned reviews into individual words to capture deeper insights during our visualization process. We implemented bi-gram and tri-gram processing which helped us understand contextual phrases that are crucial for understanding sentiments, especially negative reviews.

5. Sentiment Analysis
We applied sentiment analysis techniques, using the VADER sentiment model to determine the polarity of Airbnb reviews. Each review was classified as positive, negative, or neutral based on its sentiment score and has an overall compound score. The results were aggregated to match the granularity of the weather data (e.g., by city and year) for further analysis w.r.t the weather reports.

6. Data Visualizations
We created some great visualizations to highlight trends and patterns observed in the standalone weather and airbnb data along with the combining effects of both the data on sentiments. We used Matplotlib and Power BI to build the visualizations such as
    
	•City-Level Trends: Analysis of various features, such as price fluctuations and room types, across cities and years.
    	
	•Keyword Analysis: Identification of top bi-grams and tri-grams from negative reviews, presented at both an overall and city level.
	
	•Dashboards: Power BI dashboards provided a detailed view of relationships between weather conditions, review sentiments, and Airbnb metrics

### Folder Structure

```
|
|- code_files
  |- etl: contains code for performing ETL on source data
  |- analysis: contains code for data transformations to produce viewable metrics
  |- sentiment_analysis: contains code for sentiment scoring
  |- visualization: contains code for creating plots and graphs
|- visualizations outputs: contains images, pdf files, and pptx files of the visuals of our analysis
```

### Code Flow

1.	Combining_reviews_data.py  
2.	Etl-ppa67.py
3.	reviews_listings_analysis.py 
4.	weather_etl.py 
5.	weather_analysis.py 
6.	nlp_cleaning_reviews_data.py
7.	review_weather_join.py
8.	sentiment_scores.py
9.	visualization.py
10.	2_visualization_top_words_in_neg_reviews.py
11.	3_visualization_bigram.py


### Environment and Framework

•	Programming Language: Python
•	Pyspark
•	NLTK
•	Vader
•	Matplotlib
•	Plotly
