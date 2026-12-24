import time
import numpy as np
import pandas as pd

df = pd.read_csv("retail_sales.csv", encoding="utf-8")
print("=== Original Dataset ===")
print("Shape:", df.shape)
print(df)

print("\n=== Dataset Information ===")
df.info()

print("\n=== Missing Values (Raw) ===")
print(df.isnull().sum())
print("Duplicate Rows:", df.duplicated().sum())

# 1. Remove duplicates
df = df.drop_duplicates().reset_index(drop=True).copy()

# 2. Fix incorrect data types ($ symbol and 'abc' text -> NaN)
df["Date"] = pd.to_datetime(df["Date"])
df["Price"] = pd.to_numeric(
    df["Price"].astype(str).str.replace("$", "", regex=False),
    errors="coerce"
)

# 3. Fill missing values
df["City"] = df["City"].fillna(df["City"].mode()[0])
df["Quantity"] = df["Quantity"].fillna(df["Quantity"].median()).astype(int)
df["Price"] = df["Price"].fillna(df["Price"].median())

# 4. Add Revenue column
df["Revenue"] = df["Quantity"] * df["Price"]

print("\n=== Dataset Description ===")
print(df[["Quantity", "Price", "Revenue"]].describe().round(2))

print("\n=== Cleaned Dataset ===")
print("Shape:", df.shape, "| Missing Values:", int(df.isnull().sum().sum()))
print("\nData Types:\n", df.dtypes, sep="")
print("\n", df)

# 5. Filter & Sort
print("\n=== High-Value Orders (Revenue >= 1500) ===")
high_sales = df[df["Revenue"] >= 1500].sort_values("Revenue", ascending=False)
print(high_sales[["OrderID", "Product", "Category", "City", "Revenue"]])

# 6. Group & Aggregate
print("\n=== Category Summary ===")
summary = df.groupby("Category").agg(
    Orders=("OrderID", "count"),
    Total_Qty=("Quantity", "sum"),
    Total_Revenue=("Revenue", "sum"),
    Avg_Price=("Price", "mean")
).round(2)
print(summary)

# Save cleaned dataset
df.to_csv("cleaned_retail_sales.csv", index=False)
print("\nSaved cleaned file: cleaned_retail_sales.csv")

# 7. NumPy Vectorized vs Python Loop
rng = np.random.default_rng(42)
qty = rng.integers(1, 10, size=1_000_000)
price = rng.uniform(100, 5000, size=1_000_000)
qty_list, price_list = qty.tolist(), price.tolist()

t0 = time.perf_counter()
rev_loop = [q * p for q, p in zip(qty_list, price_list)]
loop_time = time.perf_counter() - t0

t0 = time.perf_counter()
rev_np = qty * price
np_time = time.perf_counter() - t0

print("\n=== NumPy Vectorized vs Python Loop ===")
print(f"Python loop time : {loop_time:.4f} s")
print(f"NumPy vector time: {np_time:.4f} s")
print(f"Speedup          : {loop_time / np_time:.1f}x faster")
print(f"Results match    : {np.allclose(rev_loop, rev_np)}")