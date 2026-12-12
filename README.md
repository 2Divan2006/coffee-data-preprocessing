# Task 1: Data Cleaning & Preprocessing (Coffee Quality Ratings)

AI & ML internship task: turn messy coffee grading data into clean, numeric data ready for predicting the quality score.

**Tools:** Python, Pandas, NumPy, Matplotlib, Seaborn

## How to run
```bash
pip install -r requirements.txt
python preprocessing.py
```

## Files
| Path | Contents |
|---|---|
| `preprocessing.py` | All the steps, commented |
| `coffee.csv` | Raw data (1,339 rows, 43 columns), Coffee Quality Institute ratings via [TidyTuesday](https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-07-07) |
| `coffee_cleaned.csv` | Cleaned data (1,162 rows, 25 columns) |
| `*.png` | Missing values chart and boxplots |
| `console_output.txt` | Printed results of a run |

## What I did
1. **Explored** the data and chose `total_cup_points` as the target, with 9 features. Sensory scores (aroma, flavor, etc.) add up to the target, so keeping them would leak the answer.
2. **Fixed bad values:** dropped 1 row with a score of 0, and marked 25 impossible altitudes (outside 100 to 4,000 m) and 264 zero moisture readings as missing.
3. **Missing values:** filled altitude with the country median, `moisture` and `quakers` with the median, and text columns with `Unknown`.
4. **Encoding:** label encoded `species`; one-hot encoded country (top 8 plus `Other`), processing method and colour. `Blue-Green` and `Bluish-Green` were merged.
5. **Scaling:** standardised the 5 numerical features. The target is unchanged.
6. **Outliers:** drew boxplots for altitude and moisture and removed rows outside 1.5 x IQR (176 rows). The boxplots show standardised values.

## Limitations
- Scaling comes before outlier removal, following the task hints, so the final columns do not have a mean of exactly 0 and a standard deviation of exactly 1.
- Moisture values are tightly packed, so the IQR rule also removes some realistic readings. A wider limit set from coffee knowledge may be better.
- Many moisture values were filled with one median, which narrows the spread further.
- Defect counts are mostly zero, so they were not filtered for outliers.
- Before training a model, split into train and test sets first, then compute medians, outlier limits and scaling values from the training set only. This avoids data leakage.

## Interview questions

**1. What are the different types of missing data?**
- *MCAR (Missing Completely At Random):* the gap is unrelated to any data, e.g. a form lost by chance.
- *MAR (Missing At Random):* the gap depends on other observed columns, e.g. altitude missing more often for some countries.
- *MNAR (Missing Not At Random):* the gap depends on the missing value itself, e.g. high earners not reporting income.

**2. How do you handle categorical variables?**
Convert them to numbers. Use label or ordinal encoding when categories have an order or there are only two, and one-hot encoding when there is no order. For many categories, use frequency or target encoding.

**3. What is the difference between normalization and standardization?**
Normalization (min-max) rescales values to a fixed range, usually 0 to 1: `(x - min) / (max - min)`. Standardization gives mean 0 and standard deviation 1: `(x - mean) / std`. Normalization is more sensitive to outliers. Neither changes the shape of the distribution.

**4. How do you detect outliers?**
Boxplots and scatter plots, the IQR rule (beyond 1.5 x IQR from the quartiles), z-scores (often beyond 3), or methods such as Isolation Forest.

**5. Why is preprocessing important in ML?**
Raw data has gaps, text, errors and very different scales. Many algorithms cannot handle these, or learn poorly from them.

**6. What is one-hot encoding vs label encoding?**
Label encoding gives each category a number in one column (Washed=0, Natural=1, Honey=2), which can suggest a false order. One-hot encoding makes a separate 0/1 column for each category, which avoids that but adds columns.

**7. How do you handle data imbalance?**
Oversample the minority class (e.g. SMOTE), undersample the majority class, or use class weights. Judge with precision, recall and F1 rather than accuracy alone. Resample only the training data.

**8. Can preprocessing affect model accuracy?**
Yes. Good imputation, encoding and scaling can improve it, especially for KNN, SVM and neural networks. Tree-based models are much less affected by scaling. Mistakes such as data leakage can make accuracy look better than it really is.
