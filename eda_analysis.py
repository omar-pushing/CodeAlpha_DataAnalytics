# Task 2: Exploratory Data Analysis (EDA)
# Dataset: Books scraped from books.toscrape.com (Task 1 output)
# Goal: understand the structure, spot patterns, and surface useful insights

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
import os
from pathlib import Path

warnings.filterwarnings("ignore")

# 0. Load the data
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DATA_PATH = PROJECT_ROOT / "task1_webscraping" / "output" / "books_scraped.csv"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Could not find dataset at {DATA_PATH}")

df = pd.read_csv(DATA_PATH)
if "genre" not in df.columns:
    df["genre"] = "Unknown"

print("=" * 60)
print("  Exploratory Data Analysis - Bookstore Dataset")
print("=" * 60)


# 1. Basic structure
print("\n[1] DATASET OVERVIEW")
print(f"  Shape: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"\n  Column types:")
print(df.dtypes.to_string())

print(f"\n  First 5 rows:")
print(df.head().to_string(index=False))


# 2. Missing values
print("\n[2] MISSING VALUES")
missing = df.isnull().sum()
if missing.sum() == 0:
    print("  No missing values found dataset is clean.")
else:
    print(missing[missing > 0])


# 3. Descriptive statistics
print("\n[3] DESCRIPTIVE STATISTICS")
print(df.describe().round(2).to_string())


# 4. Categorical breakdowns
print("\n[4] CATEGORICAL COLUMNS")

print("\n  Availability:")
avail_counts = df["availability"].value_counts()
for val, count in avail_counts.items():
    pct = 100 * count / len(df)
    print(f"    {val}: {count} ({pct:.1f}%)")

print("\n  Genre distribution:")
genre_counts = df["genre"].value_counts()
for genre, count in genre_counts.items():
    pct = 100 * count / len(df)
    print(f"    {genre}: {count} ({pct:.1f}%)")

print("\n  Rating distribution:")
rating_counts = df["rating"].value_counts().sort_index()
for rating, count in rating_counts.items():
    bar = "*" * rating + "o" * (5 - rating)
    print(f"    {bar}  ({rating}/5): {count} books")





# 5. Price analysis
print("\n[5] PRICE ANALYSIS")
print(f"  Cheapest book : £{df['price_gbp'].min():.2f}")
print(f"  Most expensive: £{df['price_gbp'].max():.2f}")
print(f"  Mean price    : £{df['price_gbp'].mean():.2f}")
print(f"  Median price  : £{df['price_gbp'].median():.2f}")
print(f"  Std deviation : £{df['price_gbp'].std():.2f}")

# Skewness tells us if pricing is lopsided
skew = df["price_gbp"].skew()
print(f"  Skewness      : {skew:.3f} ({'right-skewed - a few pricey books' if skew > 0.5 else 'left-skewed' if skew < -0.5 else 'roughly symmetric'})")

# Identify price outliers using IQR
Q1 = df["price_gbp"].quantile(0.25)
Q3 = df["price_gbp"].quantile(0.75)
IQR = Q3 - Q1
outliers = df[(df["price_gbp"] < Q1 - 1.5 * IQR) | (df["price_gbp"] > Q3 + 1.5 * IQR)]
print(f"\n  Price outliers (IQR method): {len(outliers)} books")
if len(outliers) > 0:
    print(outliers[["title", "price_gbp"]].to_string(index=False))


# 6. Hypothesis tests
print("\n[6] HYPOTHESIS TESTING")

# Q: Do higher-rated books cost more?
corr, p_val = stats.pearsonr(df["price_gbp"], df["rating"])
print(f"\n  Correlation between price and rating:")
print(f"    Pearson r = {corr:.4f}, p-value = {p_val:.4f}")
if p_val < 0.05:
    print(f"    -> Statistically significant correlation (p < 0.05)")
else:
    print(f"    -> No significant correlation found (p >= 0.05)")
    print(f"    -> Rating and price appear to be independent on this site")

# Q: Is there a price difference between in-stock and out-of-stock books?
in_stock = df[df["availability"] == "In stock"]["price_gbp"]
out_stock = df[df["availability"] == "Out of stock"]["price_gbp"]
t_stat, p_ttest = stats.ttest_ind(in_stock, out_stock)
print(f"\n  Price difference: In stock vs Out of stock:")
print(f"    In stock mean    : £{in_stock.mean():.2f}")
print(f"    Out of stock mean: £{out_stock.mean():.2f}")
print(f"    t-statistic = {t_stat:.4f}, p-value = {p_ttest:.4f}")
if p_ttest < 0.05:
    print("    -> Significant price difference between availability groups")
else:
    print("    -> No significant price difference (availability doesn't predict price)")


# 7. Genre-level insights
print("\n[7] GENRE-LEVEL INSIGHTS")
genre_stats = df.groupby("genre").agg(
    count=("title", "count"),
    avg_price=("price_gbp", "mean"),
    avg_rating=("rating", "mean")
).round(2).sort_values("avg_price", ascending=False)
print(genre_stats.to_string())


# 8. Visualizations
print("\n[8] GENERATING VISUALIZATIONS...")

plt.style.use("seaborn-v0_8-whitegrid")
colors = ["#3B82F6", "#8B5CF6", "#EC4899", "#10B981", "#F59E0B", "#EF4444", "#14B8A6", "#F97316"]

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Bookstore EDA - books.toscrape.com", fontsize=15, fontweight="bold", y=0.98)


# Plot 1: Price distribution
ax1 = axes[0, 0]
ax1.hist(df["price_gbp"], bins=20, color="#3B82F6", edgecolor="white", alpha=0.85)
ax1.axvline(df["price_gbp"].mean(), color="#EF4444", linestyle="--", label=f"Mean £{df['price_gbp'].mean():.2f}")
ax1.axvline(df["price_gbp"].median(), color="#F59E0B", linestyle="--", label=f"Median £{df['price_gbp'].median():.2f}")
ax1.set_title("Price Distribution")
ax1.set_xlabel("Price (£)")
ax1.set_ylabel("Number of Books")
ax1.legend(fontsize=8)


# Plot 2: Rating distribution
ax2 = axes[0, 1]
rating_vals = df["rating"].value_counts().sort_index()
bars = ax2.bar(rating_vals.index, rating_vals.values, color=colors[:5], edgecolor="white", width=0.6)
ax2.set_title("Rating Distribution")
ax2.set_xlabel("Star Rating (1–5)")
ax2.set_ylabel("Number of Books")
ax2.set_xticks([1, 2, 3, 4, 5])
for bar, val in zip(bars, rating_vals.values):
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
             str(val), ha="center", va="bottom", fontsize=9, fontweight="bold")


# Plot 3: Price by rating (box plot)
ax3 = axes[0, 2]
groups = [df[df["rating"] == r]["price_gbp"].values for r in sorted(df["rating"].unique())]
bp = ax3.boxplot(groups, labels=sorted(df["rating"].unique()), patch_artist=True)
for patch, color in zip(bp["boxes"], colors[:5]):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax3.set_title("Price Distribution by Rating")
ax3.set_xlabel("Star Rating")
ax3.set_ylabel("Price (£)")


# Plot 4: Genre count
ax4 = axes[1, 0]
genre_counts_sorted = df["genre"].value_counts()
bars = ax4.barh(genre_counts_sorted.index, genre_counts_sorted.values,
                color=colors[:len(genre_counts_sorted)], edgecolor="white")
ax4.set_title("Books per Genre")
ax4.set_xlabel("Number of Books")
for bar, val in zip(bars, genre_counts_sorted.values):
    ax4.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2,
             str(val), va="center", fontsize=8)


# Plot 5: Average price by genre
ax5 = axes[1, 1]
avg_price_genre = df.groupby("genre")["price_gbp"].mean().sort_values(ascending=False)
bars = ax5.barh(avg_price_genre.index, avg_price_genre.values,
                color="#8B5CF6", alpha=0.8, edgecolor="white")
ax5.set_title("Average Price by Genre")
ax5.set_xlabel("Average Price (£)")
for bar, val in zip(bars, avg_price_genre.values):
    ax5.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2,
             f"£{val:.2f}", va="center", fontsize=8)


# Plot 6: Availability pie
ax6 = axes[1, 2]
avail_data = df["availability"].value_counts()
ax6.pie(avail_data.values, labels=avail_data.index,
        autopct="%1.1f%%", colors=["#10B981", "#EF4444"],
        startangle=90, wedgeprops={"edgecolor": "white", "linewidth": 2})
ax6.set_title("Availability Breakdown")


plt.tight_layout()
out_path = os.path.join(OUTPUT_DIR, "eda_overview.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: {out_path}")


# Scatter: price vs rating with trend line
fig2, ax = plt.subplots(figsize=(8, 5))
ax.scatter(df["rating"], df["price_gbp"], alpha=0.55, color="#3B82F6",
           edgecolors="white", s=70, label="Books")
m, b = np.polyfit(df["rating"], df["price_gbp"], 1)
x_line = np.linspace(df["rating"].min(), df["rating"].max(), 100)
ax.plot(x_line, m * x_line + b, color="#EF4444", linewidth=2, linestyle="--",
        label=f"Trend line (slope={m:.2f})")
ax.set_title("Price vs. Star Rating", fontsize=13)
ax.set_xlabel("Rating (stars)")
ax.set_ylabel("Price (£)")
ax.legend()
scatter_path = os.path.join(OUTPUT_DIR, "price_vs_rating.png")
plt.savefig(scatter_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: {scatter_path}")

print("\n EDA complete. All charts saved to output/")
