"""Task 1: Data Cleaning & Preprocessing on Coffee Quality ratings."""
import matplotlib
matplotlib.use("Agg")  # save charts to files without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

TARGET = "total_cup_points"
CATEGORICAL = ["species", "country_of_origin", "processing_method", "color"]
NUMERIC = ["altitude_mean_meters", "moisture", "category_one_defects",
           "category_two_defects", "quakers"]
OUTLIER_COLS = ["altitude_mean_meters", "moisture"]

# 1. Import the data and explore it
raw = pd.read_csv("coffee.csv")
print("Shape:", raw.shape)
print("\nData types:\n", raw.dtypes.to_string())
print("\nMissing values:\n", raw.isnull().sum().to_string())
print("\nSummary statistics:\n", raw.describe().T.round(2).to_string())
print("\nDuplicate rows:", raw.duplicated().sum())

# The sensory scores (aroma, flavor, ...) add up to the target, so they are left out
df = raw[[TARGET] + CATEGORICAL + NUMERIC].copy()

plt.figure(figsize=(8, 5))
(df.isnull().mean() * 100).plot(kind="bar")
plt.ylabel("% missing")
plt.title("Missing values by column")
plt.tight_layout()
plt.savefig("1_missing_values.png", dpi=150)
plt.close()

# 2. Fix impossible values, then handle missing values
df = df[df[TARGET] > 0].copy()  # a total score of 0 is a bad record
alt = "altitude_mean_meters"
bad_altitude = df[alt].notna() & ~df[alt].between(100, 4000)
zero_moisture = df["moisture"] == 0
print(f"\nImpossible altitudes: {bad_altitude.sum()}, zero moisture: {zero_moisture.sum()}")
df.loc[bad_altitude, alt] = np.nan
df.loc[zero_moisture, "moisture"] = np.nan  # treated as not recorded

df["country_of_origin"] = df["country_of_origin"].fillna("Unknown")
df["processing_method"] = df["processing_method"].fillna("Unknown")
df["color"] = df["color"].fillna("Unknown").replace("Blue-Green", "Bluish-Green")

# Altitude depends on the country, so use the country median first
df[alt] = df[alt].fillna(df.groupby("country_of_origin")[alt].transform("median"))
for col in [alt, "moisture", "quakers"]:
    df[col] = df[col].fillna(df[col].median())
print("Missing values after cleaning:", df.isnull().sum().sum())


# 3. Encode categorical features
df["species"] = df["species"].map({"Arabica": 0, "Robusta": 1})  # label encoding
top = df["country_of_origin"].value_counts().head(8).index  # group rare countries
df["country_of_origin"] = df["country_of_origin"].where(df["country_of_origin"].isin(top), "Other")
df = pd.get_dummies(df, columns=["country_of_origin", "processing_method", "color"], dtype=int)

# 4. Standardise numerical features (mean 0, standard deviation 1)
df[NUMERIC] = (df[NUMERIC] - df[NUMERIC].mean()) / df[NUMERIC].std(ddof=0)
print("\nAfter standardisation:\n", df[NUMERIC].describe().T.round(2).to_string())

# 5. Visualise outliers and remove them (IQR rule)
def boxplots(data, title, path):
    fig, axes = plt.subplots(1, len(OUTLIER_COLS), figsize=(9, 4))
    for ax, col in zip(axes, OUTLIER_COLS):
        sns.boxplot(y=data[col], ax=ax)
        ax.set_title(col)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


boxplots(df, "Before outlier removal", "2_boxplots_before.png")

keep = pd.Series(True, index=df.index)
for col in OUTLIER_COLS:
    q1, q3 = df[col].quantile([0.25, 0.75])
    low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    inside = df[col].between(low, high)
    print(f"{col}: limits {low:.3f} to {high:.3f}, outliers {(~inside).sum()}")
    keep &= inside

rows_before = len(df)
df = df[keep].reset_index(drop=True)
print(f"Rows: {rows_before} -> {len(df)} (removed {rows_before - len(df)})")
boxplots(df, "After outlier removal", "3_boxplots_after.png")

df.to_csv("coffee_cleaned.csv", index=False)
print("\nFinal shape:", df.shape)
