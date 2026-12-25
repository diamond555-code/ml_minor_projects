# Project 4: Used Car Price Prediction — Project Report

## 1. Introduction
Estimating the fair market value of a pre-owned vehicle is a practical regression problem in the automotive resale market. Buyers want to avoid overpaying for a used car, while sellers want to price their vehicles competitively. Using machine learning regression models, we can learn pricing patterns from historical listings and predict a vehicle's selling price from its attributes.

## 2. Problem Statement
Develop and compare machine learning regression models to predict the `selling_price` (in INR) of a used car based on its brand, manufacturing year (`year`), engineered age (`car_age`), kilometres driven (`km_driven`), fuel type (`fuel`), seller type (`seller_type`), transmission (`transmission`), and ownership history (`owner`).

## 3. Dataset Description
- **Dataset:** Vehicle Dataset (CarDekho) — `CAR DETAILS FROM CAR DEKHO.csv`
- **Source:** [Kaggle - Vehicle Dataset from CarDekho](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho)
- **Raw Size:** 4,340 rows and 8 columns (`name`, `year`, `selling_price`, `km_driven`, `fuel`, `seller_type`, `transmission`, `owner`)
- **Target Variable:** `selling_price` (continuous numerical value in INR)

## 4. Data Preprocessing
- **Missing Values:** Checked all 8 columns; 0 missing values were present.
- **Duplicate Removal:** Identified and removed 763 duplicate rows, leaving **3,577 unique car listings**.
- **Feature Engineering:**
  - Extracted `brand` (29 unique brands) from the first token of `name`.
  - Computed `car_age = (max_year + 1) - year` (with `max_year = 2020`, reference year `2021`).
  - Grouped rare brands with fewer than 10 listings into `'Other'` to reduce sparse high-cardinality noise.
- **Encoding & Scaling:** Built a `ColumnTransformer` applying `StandardScaler` to numerical features (`year`, `car_age`, `km_driven`) and `OneHotEncoder(handle_unknown='ignore')` to categorical features (`brand`, `fuel`, `seller_type`, `transmission`, `owner`).
- **Train/Test Split:** 80% training (2,861 samples) and 20% testing (716 samples) with `random_state=42`.

## 5. Exploratory Data Analysis (EDA)
- **Selling Price:** Mean = ₹473,912.54; Median = ₹350,000.00; Min = ₹20,000.00; Max = ₹8,900,000.00 (right-skewed distribution).
- **Top Brands:** Maruti (1,072 listings, mean ₹332,031) and Hyundai (637 listings, mean ₹413,341) dominate the dataset, while Toyota (mean ₹838,918) and Mahindra (mean ₹584,780) command higher average prices.
- **Correlations:** `year` correlates positively with `selling_price` (`r = 0.424`), while `car_age` (`r = -0.424`) and `km_driven` (`r = -0.187`) correlate negatively.

## 6. Data Visualisation
Visualisations generated in [used_car_price_prediction.ipynb](../notebooks/used_car_price_prediction.ipynb) using Matplotlib and Seaborn:
- Histogram + KDE of `selling_price` (in Lakhs INR)
- Scatter plot of `selling_price` vs `year` segmented by `transmission`
- Boxplot of `selling_price` by `fuel` type
- Bar chart of average selling price across the top 10 brands
- Correlation heatmap of numerical features
- Actual vs. Predicted scatter plots for all three models

## 7. Model Implementation
Implemented three regression algorithms inside scikit-learn `Pipeline` objects:
1. **Linear Regression** (`LinearRegression`)
2. **Decision Tree Regressor** (`DecisionTreeRegressor(max_depth=12, min_samples_split=5, random_state=42)`)
3. **Random Forest Regressor** (`RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_split=4, random_state=42)`)

## 8. Results
Evaluation on the held-out test set (716 listings):

| Model | MAE (INR) | MSE | RMSE (INR) | R² Score |
| --- | ---: | ---: | ---: | ---: |
| **Random Forest Regressor** | **153,194.15** | **129,236,972,525.66** | **359,495.44** | **0.5988** |
| Linear Regression | 186,307.42 | 154,368,163,988.96 | 392,897.14 | 0.5208 |
| Decision Tree Regressor | 177,729.90 | 168,470,842,489.17 | 410,452.00 | 0.4770 |

## 9. Conclusion
**Random Forest Regressor** achieved the best performance across every metric (highest R² Score of **0.5988**, lowest MAE of **₹153,194.15**, and lowest RMSE of **₹359,495.44**). Ensemble averaging effectively captures non-linear depreciation and brand-level pricing interactions while controlling variance compared to a single Decision Tree.
