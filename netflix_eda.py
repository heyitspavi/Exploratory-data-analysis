"""
Netflix Movies and TV Shows - Exploratory Data Analysis
Beginner-friendly project script.

Run:
    pip install -r requirements.txt
    python netflix_eda.py

The script downloads the public CSV dataset if data/netflix_titles.csv is missing.
All charts and the cleaned CSV are saved in the project folder.
"""
from pathlib import Path
import urllib.request
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
GRAPH_DIR = BASE / "graphs"
DATA_DIR.mkdir(exist_ok=True)
GRAPH_DIR.mkdir(exist_ok=True)
CSV_PATH = DATA_DIR / "netflix_titles.csv"
DATA_URL = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2021/2021-04-20/netflix_titles.csv"

# 1. Load dataset
if not CSV_PATH.exists():
    print("Downloading Netflix dataset...")
    urllib.request.urlretrieve(DATA_URL, CSV_PATH)

df = pd.read_csv(CSV_PATH)
print("\\nDATASET OVERVIEW")
print("Rows and columns:", df.shape)
print(df.head())
print("\\nColumn information:")
print(df.info())
print("\\nStatistical summary:")
print(df.describe(include="all").T)

# 2. Data cleaning
print("\\nMissing values before cleaning:")
print(df.isnull().sum())
df = df.drop_duplicates()
df["date_added"] = pd.to_datetime(df["date_added"].str.strip(), errors="coerce")
df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce")
df["duration_number"] = pd.to_numeric(
    df["duration"].astype(str).str.extract(r"(\d+)")[0], errors="coerce"
)
df["year_added"] = df["date_added"].dt.year
df["country_clean"] = df["country"].fillna("Unknown")
df["rating_clean"] = df["rating"].fillna("Not Rated")
df["listed_in_clean"] = df["listed_in"].fillna("Unknown")

print("\\nMissing values after selected cleaning:")
print(df[["date_added", "release_year", "duration_number"]].isnull().sum())

# 3. Content type distribution
plt.figure(figsize=(7, 5))
type_counts = df["type"].value_counts()
plt.bar(type_counts.index, type_counts.values)
plt.title("Movies vs TV Shows on Netflix")
plt.xlabel("Content type")
plt.ylabel("Number of titles")
plt.tight_layout()
plt.savefig(GRAPH_DIR / "content_type.png", dpi=150)
plt.close()

# 4. Top countries (first country listed for each title)
countries = df["country"].dropna().str.split(",").str[0].str.strip()
top_countries = countries.value_counts().head(10)
plt.figure(figsize=(9, 5))
sns.barplot(x=top_countries.values, y=top_countries.index)
plt.title("Top 10 Countries by Netflix Titles")
plt.xlabel("Number of titles")
plt.ylabel("Country")
plt.tight_layout()
plt.savefig(GRAPH_DIR / "top_countries.png", dpi=150)
plt.close()

# 5. Content added to Netflix by year
added_year = df["year_added"].dropna().astype(int).value_counts().sort_index()
plt.figure(figsize=(9, 5))
plt.plot(added_year.index, added_year.values, marker="o")
plt.title("Netflix Titles Added by Year")
plt.xlabel("Year added")
plt.ylabel("Number of titles")
plt.tight_layout()
plt.savefig(GRAPH_DIR / "titles_added_by_year.png", dpi=150)
plt.close()

# 6. Most common genres (a title can have more than one genre)
genres = df["listed_in"].dropna().str.split(",").explode().str.strip()
top_genres = genres.value_counts().head(10)
plt.figure(figsize=(9, 5))
sns.barplot(x=top_genres.values, y=top_genres.index)
plt.title("Top 10 Genres")
plt.xlabel("Number of appearances")
plt.ylabel("Genre")
plt.tight_layout()
plt.savefig(GRAPH_DIR / "top_genres.png", dpi=150)
plt.close()

# 7. Rating distribution
top_ratings = df["rating_clean"].value_counts().head(10)
plt.figure(figsize=(9, 5))
sns.barplot(x=top_ratings.values, y=top_ratings.index)
plt.title("Most Common Content Ratings")
plt.xlabel("Number of titles")
plt.ylabel("Rating")
plt.tight_layout()
plt.savefig(GRAPH_DIR / "ratings.png", dpi=150)
plt.close()

# 8. Movie duration distribution
movie_minutes = df.loc[df["type"] == "Movie", "duration"].astype(str).str.extract(r"(\d+)")[0]
movie_minutes = pd.to_numeric(movie_minutes, errors="coerce").dropna()
plt.figure(figsize=(9, 5))
plt.hist(movie_minutes, bins=25, edgecolor="black")
plt.title("Distribution of Movie Durations")
plt.xlabel("Duration (minutes)")
plt.ylabel("Number of movies")
plt.tight_layout()
plt.savefig(GRAPH_DIR / "movie_duration.png", dpi=150)
plt.close()

# 9. Correlation heatmap for numeric columns
numeric = df[["release_year", "duration_number", "year_added"]].dropna()
if not numeric.empty:
    plt.figure(figsize=(6, 4))
    sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()

# 10. Save cleaned dataset and text summary
df.to_csv(DATA_DIR / "netflix_cleaned.csv", index=False)
with open(BASE / "analysis_summary.txt", "w", encoding="utf-8") as f:
    f.write("NETFLIX EDA SUMMARY\\n")
    f.write(f"Rows after duplicate removal: {len(df)}\\n")
    f.write(f"Columns: {len(df.columns)}\\n\\n")
    f.write("Content type counts:\\n")
    f.write(type_counts.to_string())
    f.write("\\n\\nTop countries (first country listed):\\n")
    f.write(top_countries.to_string())
    f.write("\\n\\nTop genres:\\n")
    f.write(top_genres.to_string())

print("\\nAnalysis completed successfully!")
print("Graphs saved in:", GRAPH_DIR)
print("Cleaned data saved in:", DATA_DIR / "netflix_cleaned.csv")
