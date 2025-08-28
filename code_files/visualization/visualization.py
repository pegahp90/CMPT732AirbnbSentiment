from pyspark.sql import SparkSession
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import os
import sys


def save_local_or_hdfs(plot_output_dir):
    """Ensure the directory exists for local paths."""
    if not plot_output_dir.startswith("/user/"):  
        os.makedirs(plot_output_dir, exist_ok=True)


def visualize_airbnb_data(spark, output_dir):
    # Define paths
    agg_month_year_city_path = os.path.join(output_dir, "agg_month_year_city_df.parquet")
    avg_price_neighborhood_path = os.path.join(output_dir, "avg_price_neighborhood_df.parquet")
    room_type_counts_path = os.path.join(output_dir, "room_type_counts_df.parquet")
    seasonal_trends_path = os.path.join(output_dir, "seasonal_trends_df.parquet")
    agg_city_path = os.path.join(output_dir, "agg_city_df.parquet")
    host_path = os.path.join(output_dir, "host_revenue_df.parquet")

    # Read data using Spark and convert to Pandas
    agg_month_year_city_df = spark.read.parquet(agg_month_year_city_path).toPandas()
    avg_price_neighborhood_df = spark.read.parquet(avg_price_neighborhood_path).toPandas()
    room_type_counts_df = spark.read.parquet(room_type_counts_path).toPandas()
    seasonal_trends_df = spark.read.parquet(seasonal_trends_path).toPandas()
    agg_city_df = spark.read.parquet(agg_city_path).toPandas()
    host_revenue_type_df = spark.read.parquet(host_path).toPandas()


    # Output directory for plots
    plot_output_dir = "airbnb_visualizations"
    save_local_or_hdfs(plot_output_dir)

    # 1. Room Type Distribution (Changed to Pie Chart)

    room_type_counts_df_grouped = room_type_counts_df.groupby("room_type")["count"].sum().reset_index()
    fig = px.pie(
        room_type_counts_df_grouped,
        values="count",
        names="room_type",
        title="Room Type Distribution",
        hole=0.3
    )
    fig.write_html(os.path.join(plot_output_dir, "room_type_distribution_pie.html"))



    fig = px.line(
        seasonal_trends_df.sort_values(by=["city", "review_month"]),
        x="review_month",
        y="avg_price",
        color="city",
        title="Seasonal Trends: Average Price by City",
        markers=True,
        labels={"review_month": "Month", "avg_price": "Average Price ($)", "city": "City"}
    )
    fig.update_layout(title_x=0.5)
    fig.write_html(os.path.join(plot_output_dir, "seasonal_trends.html"))

    # 3. Average Price by Neighborhood (Enhanced Scatter Plot)
    fig = px.scatter(
        avg_price_neighborhood_df.sort_values(by="avg_price", ascending=False),
        x="city",
        y="neighbourhood",
        size="avg_price",
        color="avg_price",
        title="Average Price by Neighborhood and City",
        labels={"city": "City", "neighbourhood": "Neighborhood", "avg_price": "Average Price ($)"},
        color_continuous_scale="Viridis"  # Use a visually distinct color scale
    )
    # Customize marker properties for better visibility
    fig.update_traces(marker=dict(opacity=0.8, line=dict(width=1, color='DarkSlateGrey')))
    # Update layout for better spacing
    fig.update_layout(
        title_x=0.5,
        height=600,
        width=1000,
        xaxis=dict(title="City", tickangle=45),
        yaxis=dict(title="Neighborhood"),
    )
    fig.write_html(os.path.join(plot_output_dir, "avg_price_neighborhood.html"))


    # 4. Average Price by City (Sorted Bar Chart)
    if not agg_city_df.empty:
        fig1 = px.bar(
            agg_city_df.sort_values("avg_price_city", ascending=False),
            x="city",
            y="avg_price_city",
            title="Average Price by City",
            labels={"city": "City", "avg_price_city": "Average Price ($)"},
        )
        fig1.write_html(os.path.join(plot_output_dir, "avg_price_city.html"))

    # 5. Number of Reviews by City (Sorted Bar Chart)
    if not agg_city_df.empty:
        fig2 = px.bar(
            agg_city_df.sort_values("num_review_city", ascending=False),
            x="city",
            y="num_review_city",
            title="Number of Reviews by City",
            labels={"city": "City", "num_review_city": "Number of Reviews"},
        )
        fig2.write_html(os.path.join(plot_output_dir, "num_reviews_city.html"))
    if not agg_month_year_city_df.empty:
        metrics = {
            "avg_price": "Average Price",
            "max_price": "Maximum Price",
            "min_price": "Minimum Price",
            "num_reviews": "Number of Reviews",
            "total_availability": "Total Availability",
            "estimated_revenue": "Estimated Revenue",
        }

        for metric, title in metrics.items():
            # Sort the data for better readability
            df = agg_month_year_city_df.sort_values(by=metric, ascending=False)

            # Create a faceted bar chart without color mapping
            fig = px.bar(
                df,
                x="city",
                y=metric,
                facet_col="review_year",  # Facet by year
                facet_col_wrap=2,  # Wrap facets to 2 columns per row
                title=f"{title} by City and Year (Faceted by Year)",
                labels={"city": "City", metric: title, "review_year": "Year"},
                text_auto=False,  # Add text labels for better insight
            )

            # Customize the layout
            fig.update_layout(
                title_x=0.5,  # Center the title
                height=900,  # Increase overall height
                width=1200,  # Increase overall width
                xaxis=dict(title="City", tickangle=45),
                yaxis=dict(title=title),
            )

            # Save the chart
            fig.write_html(os.path.join(plot_output_dir, f"{metric}_city_year_facet_no_color.html"))


    if not agg_month_year_city_df.empty:
        metrics = {
            "avg_price": "Average Price",
            "max_price": "Maximum Price",
            "min_price": "Minimum Price",
            "num_reviews": "Number of Reviews",
            "total_availability": "Total Availability",
            "estimated_revenue": "Estimated Revenue",
        }

        for metric, title in metrics.items():
            # Sort the data for better readability
            df = agg_month_year_city_df.sort_values(by=metric, ascending=False)

            # Create a grouped bar chart
            fig = px.bar(
                df,
                x="city",
                y=metric,
                color="review_year",  # Use year for grouping
                title=f"{title} by City and Year (Grouped by Year)",
                labels={"city": "City", metric: title, "review_year": "Year"},
                barmode="group",  # Group bars by year
                text_auto=False,  # Add text labels for clarity
            )

            # Customize the layout
            fig.update_layout(
                title_x=0.5,  # Center the title
                height=600,
                width=1000,
                xaxis=dict(title="City", tickangle=45),
                yaxis=dict(title=title),
                legend_title="Year",  # Add a title to the legend
            )

            # Save the chart
            fig.write_html(os.path.join(plot_output_dir, f"{metric}_city_year_grouped.html"))

    fig = px.pie(
        host_revenue_type_df.groupby("host_type")["total_revenue"].sum().reset_index(),
        values="total_revenue",
        names="host_type",
        title="Total Revenue Share by Host Type",
        hole=0.3,  # Make it a donut chart
    )

    # Save the pie chart
    fig.write_html(os.path.join(plot_output_dir, "total_revenue_by_host_type_pie.html"))

    print(f"Visualizations saved in {plot_output_dir}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python script.py <airbnb_output_dir>")
        sys.exit(1)

    airbnb_output_dir = sys.argv[1]

    # Initialize Spark session
    spark = SparkSession.builder.appName("Visualization").getOrCreate()

    visualize_airbnb_data(spark, airbnb_output_dir)
