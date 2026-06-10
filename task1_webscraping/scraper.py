# Task 1: Web Scraping
# Target: books.toscrape.com "specifically made for scraping practice"
# Goal: collect book titles, prices, ratings, and availability across multiple pages

import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import os
from pathlib import Path
from urllib.parse import urljoin

BASE_URL = "https://books.toscrape.com/catalogue/"
START_URL = "https://books.toscrape.com/catalogue/page-1.html"

# Map the word-based star ratings to numbers so we can work with them numerically
RATING_MAP = {
    "One": 1,
    "Two": 2,
    "Three": 3,
    "Four": 4,
    "Five": 5
}


def scrape_genre(product_url):
    """Extract the book genre from the product page breadcrumb."""
    response = requests.get(product_url, timeout=10)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    breadcrumb = soup.select("ul.breadcrumb li")
    if len(breadcrumb) >= 3:
        return breadcrumb[-2].get_text(strip=True)
    return "Unknown"


def scrape_page(url):
    """Pull all book data from a single catalogue page."""
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    books = []
    for article in soup.select("article.product_pod"):
        title = article.h3.a["title"]
        product_href = article.h3.a["href"]
        product_url = urljoin(url, product_href)
        genre = scrape_genre(product_url)

        # Clean up the price string — the site sometimes has a weird Â character
        raw_price = article.select_one("p.price_color").text.strip()
        price = float(raw_price.replace("£", "").replace("Â", "").strip())

        # The rating is stored as a CSS class on the <p> tag, e.g. class="star-rating Three"
        rating_word = article.p["class"][1]
        rating = RATING_MAP.get(rating_word, 0)

        availability = article.select_one("p.availability").text.strip()

        books.append({
            "title": title,
            "price_gbp": price,
            "rating": rating,
            "availability": availability,
            "genre": genre,
        })

    return books, soup


def get_next_page(soup):
    """Return the URL for the next page, or None if we've reached the end."""
    next_btn = soup.select_one("li.next a")
    if next_btn:
        return BASE_URL + next_btn["href"]
    return None


def run_scraper(max_pages=5):
    """
    Scrape up to max_pages pages from books.toscrape.com.
    Capping at 5 here to keep runtime manageable — the full site has 50 pages,
    so just bump max_pages if you want the full dataset.
    """
    all_books = []
    url = START_URL

    for page_num in range(1, max_pages + 1):
        print(f"Scraping page {page_num}: {url}")

        books, soup = scrape_page(url)
        all_books.extend(books)
        print(f"  -> Found {len(books)} books (running total: {len(all_books)})")

        next_url = get_next_page(soup)
        if not next_url:
            print("Reached the last page, stopping.")
            break

        url = next_url
        time.sleep(1)  # small pause to be respectful to the server

    return all_books


if __name__ == "__main__":
    print("=" * 55)
    print("  Web Scraper — books.toscrape.com")
    print("=" * 55)

    books = run_scraper(max_pages=5)
    df = pd.DataFrame(books)

    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "books_scraped.csv"
    df.to_csv(output_path, index=False)

    print(f"\n Done! Scraped {len(df)} books total.")
    print(f" Data saved to {output_path}\n")

    print("--- Quick Stats ---")
    print(f"Price range  : £{df['price_gbp'].min():.2f} – £{df['price_gbp'].max():.2f}")
    print(f"Average price: £{df['price_gbp'].mean():.2f}")
    print(f"Average rating: {df['rating'].mean():.2f} / 5")
    print(f"\nAvailability breakdown:")
    print(df["availability"].value_counts().to_string())

    print("\n--- First 10 Books ---")
    print(df.head(10).to_string(index=False))
