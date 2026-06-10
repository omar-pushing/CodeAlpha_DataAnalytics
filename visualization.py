# Task 3: Data Visualization
# Dataset: Books scraped from books.toscrape.com (Task 1 output)
# Goal: build compelling, clear visualizations that tell a story about the data
# Author: CodeAlpha Data Analytics Internship

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# Setup
# ─────────────────────────────────────────────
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

# Custom color palette — consistent across all charts
PALETTE = {
    "blue":   "#3B82F6",
    "purple": "#8B5CF6",
    "pink":   "#EC4899",
    "green":  "#10B981",
    "amber":  "#F59E0B",
    "red":    "#EF4444",
    "teal":   "#14B8A6",
    "orange": "#F97316",
}
COLOR_LIST = list(PALETTE.values())
GENRE_COLORS = {
    genre: COLOR_LIST[i % len(COLOR_LIST)]
    for i, genre in enumerate(sorted(df["genre"].unique()))
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
})


# ─────────────────────────────────────────────
# Chart 1: The Main Dashboard (3x2 grid)
# ─────────────────────────────────────────────
print("Building Chart 1: Main Dashboard...")

fig = plt.figure(figsize=(18, 12))
fig.patch.set_facecolor("#F8FAFC")

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

# --- Subplot A: Average price per genre (horizontal bar) ---
ax_a = fig.add_subplot(gs[0, 0])
avg_price = df.groupby("genre")["price_gbp"].mean().sort_values()
genre_cols = [GENRE_COLORS[g] for g in avg_price.index]
bars = ax_a.barh(avg_price.index, avg_price.values, color=genre_cols,
                 edgecolor="white", linewidth=0.8, height=0.65)
ax_a.set_title("Avg Price by Genre")
ax_a.set_xlabel("Price (£)")
ax_a.axvline(df["price_gbp"].mean(), color="#94A3B8", linestyle="--",
             linewidth=1.2, label=f"Overall avg £{df['price_gbp'].mean():.2f}")
ax_a.legend(fontsize=7, loc="lower right")
for bar, val in zip(bars, avg_price.values):
    ax_a.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
              f"£{val:.0f}", va="center", fontsize=8, color="#475569")
ax_a.set_facecolor("#F8FAFC")

# --- Subplot B: Rating distribution (donut chart) ---
ax_b = fig.add_subplot(gs[0, 1])
rating_counts = df["rating"].value_counts().sort_index()
star_labels = [f"{'*'*r} ({r})" for r in rating_counts.index]
wedges, texts, autotexts = ax_b.pie(
    rating_counts.values,
    labels=star_labels,
    autopct="%1.0f%%",
    colors=COLOR_LIST[:5],
    startangle=120,
    pctdistance=0.80,
    wedgeprops={"edgecolor": "white", "linewidth": 2, "width": 0.55}
)
for at in autotexts:
    at.set_fontsize(8)
    at.set_fontweight("bold")
# Donut center label
ax_b.text(0, 0, f"avg\n{df['rating'].mean():.1f}*", ha="center", va="center",
          fontsize=11, fontweight="bold", color="#1E293B")
ax_b.set_title("Rating Distribution")

# --- Subplot C: Price distribution (KDE + histogram) ---
ax_c = fig.add_subplot(gs[0, 2])
ax_c.hist(df["price_gbp"], bins=18, color=PALETTE["blue"], alpha=0.5,
          edgecolor="white", density=True, label="Frequency")
from scipy.stats import gaussian_kde
kde = gaussian_kde(df["price_gbp"])
x_range = np.linspace(df["price_gbp"].min(), df["price_gbp"].max(), 200)
ax_c.plot(x_range, kde(x_range), color=PALETTE["purple"], linewidth=2.5, label="KDE")
ax_c.axvline(df["price_gbp"].mean(), color=PALETTE["red"], linestyle="--",
             linewidth=1.5, label=f"Mean £{df['price_gbp'].mean():.0f}")
ax_c.set_title("Price Distribution")
ax_c.set_xlabel("Price (£)")
ax_c.set_ylabel("Density")
ax_c.legend(fontsize=7)
ax_c.set_facecolor("#F8FAFC")

# --- Subplot D: Genre x Rating heatmap ---
ax_d = fig.add_subplot(gs[1, 0])
pivot = df.pivot_table(index="genre", columns="rating", values="title",
                        aggfunc="count", fill_value=0)
cmap = LinearSegmentedColormap.from_list("bp", ["#EFF6FF", "#3B82F6", "#1D4ED8"])
im = ax_d.imshow(pivot.values, aspect="auto", cmap=cmap)
ax_d.set_xticks(range(len(pivot.columns)))
ax_d.set_xticklabels([f"{int(c)}*" for c in pivot.columns], fontsize=8)
ax_d.set_yticks(range(len(pivot.index)))
ax_d.set_yticklabels(pivot.index, fontsize=8)
ax_d.set_title("Genre x Rating Heatmap")
ax_d.set_xlabel("Rating")
for i in range(len(pivot.index)):
    for j in range(len(pivot.columns)):
        val = pivot.values[i, j]
        if val > 0:
            ax_d.text(j, i, str(val), ha="center", va="center",
                      fontsize=8, color="white" if val > 5 else "#1E293B",
                      fontweight="bold")

# --- Subplot E: In-stock vs out-of-stock split by genre ---
ax_e = fig.add_subplot(gs[1, 1])
avail_genre = df.groupby(["genre", "availability"]).size().unstack(fill_value=0)
avail_genre = avail_genre.sort_values("In stock", ascending=True)
bar_width = 0.6
genres_sorted = avail_genre.index.tolist()
y_pos = range(len(genres_sorted))

in_vals = avail_genre["In stock"].values
out_vals = avail_genre.get("Out of stock", pd.Series(0, index=avail_genre.index)).values

ax_e.barh(y_pos, in_vals, color=PALETTE["green"], edgecolor="white", height=0.55, label="In stock")
ax_e.barh(y_pos, out_vals, left=in_vals, color=PALETTE["red"], edgecolor="white", height=0.55, label="Out of stock")
ax_e.set_yticks(list(y_pos))
ax_e.set_yticklabels(genres_sorted, fontsize=8)
ax_e.set_title("Stock Status by Genre")
ax_e.set_xlabel("Number of Books")
ax_e.legend(fontsize=8)
ax_e.set_facecolor("#F8FAFC")

# --- Subplot F: Price vs Rating scatter ---
ax_f = fig.add_subplot(gs[1, 2])
for genre in df["genre"].unique():
    subset = df[df["genre"] == genre]
    ax_f.scatter(subset["rating"], subset["price_gbp"],
                 color=GENRE_COLORS[genre], alpha=0.65, s=55,
                 edgecolors="white", linewidth=0.5, label=genre)
m, b = np.polyfit(df["rating"], df["price_gbp"], 1)
x_fit = np.linspace(1, 5, 100)
ax_f.plot(x_fit, m * x_fit + b, color="#64748B", linewidth=1.5,
          linestyle="--", alpha=0.7, label="Trend")
ax_f.set_title("Price vs. Rating (by Genre)")
ax_f.set_xlabel("Star Rating")
ax_f.set_ylabel("Price (£)")
ax_f.set_xticks([1, 2, 3, 4, 5])
ax_f.legend(fontsize=6, loc="upper right", ncol=2)
ax_f.set_facecolor("#F8FAFC")

# Title banner
fig.text(0.5, 0.98, "Bookstore Analytics Dashboard - books.toscrape.com",
         ha="center", va="top", fontsize=15, fontweight="bold", color="#0F172A")
fig.text(0.5, 0.955, "100 books · 8 genres · scraped with BeautifulSoup",
         ha="center", va="top", fontsize=9, color="#64748B")

dashboard_path = OUTPUT_DIR / "dashboard.png"
plt.savefig(dashboard_path, dpi=150, bbox_inches="tight", facecolor="#F8FAFC")
plt.close()
print(f"  Saved: {dashboard_path}")


# ─────────────────────────────────────────────
# Chart 2: Price range bands (storytelling chart)
# ─────────────────────────────────────────────
print("Building Chart 2: Price Bands...")

df["price_band"] = pd.cut(df["price_gbp"],
                           bins=[0, 20, 35, 50, 100],
                           labels=["Budget (< £20)", "Mid-range (£20–35)",
                                   "Premium (£35–50)", "High-end (> £50)"])

fig2, axes2 = plt.subplots(1, 2, figsize=(14, 6))
fig2.patch.set_facecolor("#F8FAFC")
fig2.suptitle("Price Bands - Who Buys What?", fontsize=14, fontweight="bold",
              color="#0F172A", y=1.01)

# Left: book count per price band
band_counts = df["price_band"].value_counts().reindex(
    ["Budget (< £20)", "Mid-range (£20–35)", "Premium (£35–50)", "High-end (> £50)"])
band_colors = [PALETTE["green"], PALETTE["blue"], PALETTE["purple"], PALETTE["red"]]
bars = axes2[0].bar(range(len(band_counts)), band_counts.values,
                    color=band_colors, edgecolor="white", width=0.6)
axes2[0].set_xticks(range(len(band_counts)))
axes2[0].set_xticklabels(band_counts.index, rotation=12, fontsize=9, ha="right")
axes2[0].set_title("Books per Price Band")
axes2[0].set_ylabel("Number of Books")
axes2[0].set_facecolor("#F8FAFC")
for bar, val in zip(bars, band_counts.values):
    axes2[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4,
                  str(val), ha="center", va="bottom", fontsize=10, fontweight="bold")

# Right: avg rating per price band
band_ratings = df.groupby("price_band", observed=True)["rating"].mean().reindex(
    ["Budget (< £20)", "Mid-range (£20–35)", "Premium (£35–50)", "High-end (> £50)"])
bars2 = axes2[1].bar(range(len(band_ratings)), band_ratings.values,
                     color=band_colors, edgecolor="white", width=0.6)
axes2[1].set_xticks(range(len(band_ratings)))
axes2[1].set_xticklabels(band_ratings.index, rotation=12, fontsize=9, ha="right")
axes2[1].set_title("Average Rating per Price Band")
axes2[1].set_ylabel("Average Star Rating")
axes2[1].set_ylim(0, 5.5)
axes2[1].set_facecolor("#F8FAFC")
for bar, val in zip(bars2, band_ratings.values):
    axes2[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.08,
                  f"{'*' * round(val)}\n{val:.2f}", ha="center", va="bottom",
                  fontsize=8, fontweight="bold")

plt.tight_layout()
pricebands_path = OUTPUT_DIR / "price_bands.png"
plt.savefig(pricebands_path, dpi=150, bbox_inches="tight", facecolor="#F8FAFC")
plt.close()
print(f"  Saved: {pricebands_path}")


# ─────────────────────────────────────────────
# Chart 3: Genre spotlight - radar-style comparison
# ─────────────────────────────────────────────
print("Building Chart 3: Genre Comparison Radar...")

top_genres = df["genre"].value_counts().head(5).index.tolist()
metrics = ["avg_price", "avg_rating", "in_stock_pct", "book_count"]

genre_summary = []
for g in top_genres:
    sub = df[df["genre"] == g]
    genre_summary.append({
        "genre": g,
        "avg_price": sub["price_gbp"].mean(),
        "avg_rating": sub["rating"].mean(),
        "in_stock_pct": 100 * (sub["availability"] == "In stock").mean(),
        "book_count": len(sub),
    })
gdf = pd.DataFrame(genre_summary)

# Normalize to 0–1 for radar
normalized = gdf.copy()
for col in metrics:
    col_min, col_max = gdf[col].min(), gdf[col].max()
    normalized[col] = (gdf[col] - col_min) / (col_max - col_min) if col_max > col_min else 0.5

labels = ["Avg Price", "Avg Rating", "In-Stock %", "# Books"]
num_vars = len(labels)
angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
angles += angles[:1]   # close the polygon

fig3, ax3 = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})
fig3.patch.set_facecolor("#F8FAFC")
ax3.set_facecolor("#F8FAFC")

for i, row in normalized.iterrows():
    vals = row[metrics].tolist()
    vals += vals[:1]
    color = COLOR_LIST[i % len(COLOR_LIST)]
    ax3.plot(angles, vals, "o-", linewidth=2, color=color, label=row["genre"])
    ax3.fill(angles, vals, alpha=0.12, color=color)

ax3.set_xticks(angles[:-1])
ax3.set_xticklabels(labels, fontsize=11, fontweight="bold")
ax3.set_yticks([0.25, 0.5, 0.75, 1.0])
ax3.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=7, color="#94A3B8")
ax3.set_ylim(0, 1)
ax3.grid(color="#CBD5E1", linestyle="--", linewidth=0.6)
ax3.set_title("Genre Comparison (normalized)", fontsize=13, fontweight="bold",
              pad=20, color="#0F172A")
ax3.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=10)

radar_path = OUTPUT_DIR / "genre_radar.png"
plt.savefig(radar_path, dpi=150, bbox_inches="tight", facecolor="#F8FAFC")
plt.close()
print(f"  Saved: {radar_path}")


# ─────────────────────────────────────────────
# Done
# ─────────────────────────────────────────────
print("\nAll visualizations saved to output/")
print("  - output/dashboard.png       - full 6-panel analytics dashboard")
print("  - output/price_bands.png     - price segmentation story")
print("  - output/genre_radar.png     - genre comparison radar chart")
