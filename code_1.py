import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("netflix_titles.csv")

print(df.info())

# chart ideas: Content Type Ratio and Growth Trend (Movies vs TV Shows over years) (bar)
# Top 10 Content Producting Countries and their Genre Preferences (heatmap)
# Content Freshness Distribution, Is Netflix adding new releases or back catologue? (histogram)

# Convert the date into datetime format and extract the year from it (chart1)
df["date_added_datetime"] = pd.to_datetime(df["date_added"], errors="coerce")
df["year_added"] = df["date_added_datetime"].dt.year
# Make it an integer
df["year_added"] = df["year_added"].round().astype("Int64")

# Titles that have multiple countries need to be exploded (chart2)
# else value_counts will make multiple countries count as one

df_exploded_countries = df.assign(country=df["country"].str.split(",").str.strip()).explode("country").reset_index(drop=True)
df_country = df_exploded_countries["country"]
print(df_country.head(10))

# Count top 10 (chart2)
top_countries = df_country.value_counts().head(10)

# Same thing for genres
df_exploded_genres = df.assign(genre=df["listed_in"].str.split(",")).explode("listed_in").reset_index(drop=True)
df_genre = df_exploded_genres["genre"]
top_genres = df_genre.value_counts().head(10)

# Column for age of content when it was added to Netflix (chart3)
df["age_at_add"] = df["year_added"] - df["release_year"]

# Removing negative values in the graph (chart3)
df_age = df[df["age_at_add"] >= 0].copy()

# chart time
# chart 1
# Plot bar chart using subset
trend = df.groupby(["year_added", "type"]).size().unstack(fill_value=0)
trend.plot(kind="bar", stacked=True, figsize=(12, 6), title="Trends in Content Type Growth", color=["#043f77", "#7DAFB3"])
plt.title("Netflix 2021 Catalogue: Trends in Content Type")
plt.xlabel("Year Added")
plt.ylabel("Count")
# bbox makes sure everything fits, dpi higher resolution
plt.savefig("content_type_growth_bar.png", dpi=300, bbox_inches="tight")
plt.show()

# chart 2 
# For the heatmap, both fields have to be exploded simultaneously
df_copy = df.copy()
df_copy["country"] = df_copy["country"].str.split(",")
df_copy["listed_in"] = df_copy["listed_in"].str.split(",")
# also drop na values
df_copy = df_copy.explode("country").explode("listed_in").dropna(subset=["country", "listed_in"])
# Strip whitespace to avoid duplicates
df_copy["country"] = df_copy["country"].str.strip()
df_copy["listed_in"] = df_copy["listed_in"].str.strip()

# Get data to a country x genre matrix
top_10_countries = df_copy["country"].value_counts().head(10).index
top_10_genres = df_copy["listed_in"].value_counts().head(10).index
matrix = df_copy[df_copy["country"].isin(top_10_countries) & df_copy["listed_in"].isin(top_10_genres)]

# Now get data from that matrix
heatmap_data = matrix.groupby(["country", "listed_in"]).size().unstack(fill_value=0)

# Plot the heatmap
plt.figure(figsize=(16, 8))
sns.heatmap(heatmap_data, annot=True, fmt="d", cmap="YlGnBu")
# Rotate x-axis labels for readability
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
# Stops overlapping
plt.tight_layout()
plt.title("Top 10 Content Producing Countries and their Genre Preferences")
plt.xlabel("Genre")
plt.ylabel("Country")
# And to make sure nothing is cropped out (the title was originally) we use bbox_inches="tight"
plt.savefig("genre_preferences_heatmap.png", dpi=300, bbox_inches="tight")
plt.show()

# chart 3
# Plot the histogram
sns.histplot(data=df_age, x="age_at_add", bins=30, kde=True, palette="viridis")
plt.xlim(0, 30)
plt.xlabel("Years Between Release and Netflix Addition")
plt.ylabel("Number of Titles")
plt.title("Freshness of Netflix's Catalogue")
plt.tight_layout()
plt.savefig("freshness_histogram.png", dpi=300, bbox_inches="tight")
plt.show() 
