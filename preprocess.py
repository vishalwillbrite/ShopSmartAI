import pandas as pd
import json

print("Loading dataset...")

df = pd.read_csv(
    "data/amazon.csv",
    sep=",",
    engine="python",
    encoding="utf-8"
)

print("Extracting price from JSON...")

def extract_price(price_str):
    try:
        prices = json.loads(price_str)
        if isinstance(prices, list) and len(prices) > 0:
            return prices[0].get("amountMax")
    except:
        return None

df["price"] = df["prices"].apply(extract_price)

print("Aggregating reviews per product...")

grouped = df.groupby("asins").agg({
    "name": "first",
    "brand": "first",
    "categories": "first",
    "price": "first",
    "reviews.rating": "mean",
    "reviews.text": lambda x: " ".join(x.dropna().head(5))
}).reset_index()

grouped.rename(columns={
    "reviews.rating": "avg_rating",
    "reviews.text": "summary"
}, inplace=True)

grouped.to_csv("data/clean_products.csv", index=False)

print("✅ Clean product dataset created successfully.")
print("Total unique products:", len(grouped))
