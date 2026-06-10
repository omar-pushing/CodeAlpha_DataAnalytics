# CodeAlpha Data Analytics Internship — Task Submission

**Name:** [Your Name]  
**Internship Domain:** Data Analytics  
**GitHub Repo:** `CodeAlpha_DataAnalytics`

---

## Overview

This submission covers three of the four internship tasks using a consistent dataset — books scraped from [books.toscrape.com](https://books.toscrape.com), a publicly available sandbox site designed for scraping practice. All three projects are connected: Task 1 collects the data, Task 2 explores it, and Task 3 tells the visual story.

---

## Task 1 — Web Scraping

**File:** `task1_webscraping/scraper.py`  
**Output:** `task1_webscraping/output/books_scraped.csv`

Scrapes book titles, prices, star ratings, and availability across multiple pages of books.toscrape.com using `requests` and `BeautifulSoup`. The script handles pagination automatically, converts word-based ratings (e.g. "Three") to numeric values, cleans up encoding artifacts in prices, and adds a small delay between requests to be respectful to the server.

**How to run:**
```bash
cd task1_webscraping
pip install requests beautifulsoup4 pandas
python scraper.py
```

---

## Task 2 — Exploratory Data Analysis

**File:** `task2_eda/eda_analysis.py`  
**Output:** `task2_eda/output/eda_overview.png`, `price_vs_rating.png`

A full EDA on the scraped books dataset. Covers:
- Dataset structure and data types
- Missing value check
- Descriptive statistics (mean, median, std, skewness)
- Rating and genre breakdowns
- IQR-based outlier detection on price
- Pearson correlation test: does rating predict price?
- Independent t-test: do in-stock and out-of-stock books differ in price?
- Genre-level aggregated stats
- 6 visualizations covering distribution, ratings, availability, and genre

**Key finding:** Rating and price are essentially uncorrelated on this site (r ≈ -0.03, p = 0.76), meaning a 5-star book is priced no differently than a 2-star one — pricing appears independent of quality.

**How to run:**
```bash
cd task2_eda
pip install pandas numpy matplotlib seaborn scipy
python eda_analysis.py
```

---

## Task 3 — Data Visualization

**File:** `task3_visualization/visualization.py`  
**Output:** `task3_visualization/output/` (3 charts)

Three publication-quality charts:

| Chart | Description |
|---|---|
| `dashboard.png` | Full 6-panel analytics dashboard: avg price by genre, rating donut, price KDE, genre×rating heatmap, stock status by genre, price vs rating scatter |
| `price_bands.png` | Price segmentation story — how books distribute across budget/mid/premium/high-end, and whether expensive books actually rate better |
| `genre_radar.png` | Radar chart comparing top 5 genres across 4 normalized metrics: avg price, avg rating, in-stock percentage, and book count |

**Design choices:** Consistent color palette across all charts, no top/right spines, subtle gridlines, and annotated data labels to make charts readable without needing axis-reading.

**How to run:**
```bash
cd task3_visualization
pip install pandas numpy matplotlib seaborn scipy
python visualization.py
```

---

## Project Structure

```
CodeAlpha_DataAnalytics/
├── README.md
├── task1_webscraping/
│   ├── scraper.py
│   └── output/
│       └── books_scraped.csv
├── task2_eda/
│   ├── eda_analysis.py
│   └── output/
│       ├── eda_overview.png
│       └── price_vs_rating.png
└── task3_visualization/
    ├── visualization.py
    └── output/
        ├── dashboard.png
        ├── price_bands.png
        └── genre_radar.png
```

---

## Requirements

```
requests>=2.28
beautifulsoup4>=4.11
pandas>=1.5
numpy>=1.23
matplotlib>=3.6
seaborn>=0.12
scipy>=1.9
```

Install all at once:
```bash
pip install requests beautifulsoup4 pandas numpy matplotlib seaborn scipy
```
