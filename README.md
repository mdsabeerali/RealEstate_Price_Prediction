# Hyderabad Real Estate Price Prediction

Predicts the **sale price (₹)** of Hyderabad properties from listing data (property type, area, bedrooms, age, furnishing, floors, amenities and more) with a Random Forest regressor. The model is off by **13% on a typical listing**.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)

---

## Dataset

`hyderabad.csv`: **9,487 property listings** with 55 columns covering property type, transaction type, ownership, bedrooms, area (min and max sq. ft.), furnishing, facing, property age, total floors, price fields and the listing description.

## Approach

1. **Scope:** kept only **sale** listings (7,927 of them). The raw data also contains rentals and PG listings, whose "prices" are monthly rents.
2. **Target:** the numeric listing price in ₹ (midpoint of the min and max price). Removed "Price on Request" listings, placeholder values and the top and bottom 0.5% of outliers, leaving **7,776 listings** (median ₹93 lakh).
3. **No leakage:** dropped price-per-sq.ft. and min/max price, because they are derived from the target.
4. **Feature engineering:** area in sq. ft. (log-transformed), amenity and feature counts, and flags for *ready to move*, *under construction*, *resale* and *new booking*
5. **Log target:** trained on log(price) because prices are heavily skewed, and converted predictions back to ₹ for evaluation
6. **Models:** a Ridge regression baseline and a Random Forest (300 trees) with an 80/20 train/test split

## Results (test set, 1,556 listings)

| Model | R² (log price) | R² (₹) | MAE | Median % error |
|---|---|---|---|---|
| Ridge (baseline) | 0.57 | — | ₹82.6 lakh | 33.1% |
| **Random Forest** | **0.85** | **0.72** | **₹40.4 lakh** | **13.4%** |

**Most important features:** area (46%), property type (19%), bedrooms (10%), nearby landmark count (7%) and property age (4%).

**Why median % error:** prices run from ₹5 lakh to ₹23 crore, so a few luxury listings dominate MAE. The median percentage error is a better guide to how far off a typical prediction is.

## Next steps

- Compare Random Forest with linear regression and XGBoost
- Add location (locality) as a feature, which is the biggest missing price driver
- Hyperparameter tuning and cross-validation
- Use the free-text `DESCRIPTION` field (amenities, RERA approval) as features

## Run

```bash
pip install pandas numpy scikit-learn seaborn matplotlib
jupyter notebook project.ipynb
```
