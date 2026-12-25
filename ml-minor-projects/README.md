# Machine Learning Minor Projects (Regression, Classification & Clustering)

This repository contains three end-to-end Machine Learning projects developed following the **Minor Project Assignment** guidelines, covering **Data Cleaning & Preprocessing**, **Exploratory Data Analysis (EDA)**, **Data Visualisation**, **Model Implementation**, **Model Evaluation & Comparison**, and **Structured Project Reports**.

## Projects Included

| Category | Project | Dataset | Algorithms Compared | Best Model & Key Metric |
| --- | --- | --- | --- | --- |
| **Regression** | [Project 4: Used Car Price Prediction](project-04-used-car-price-prediction/notebooks/used_car_price_prediction.ipynb) | [Vehicle Dataset (CarDekho)](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho) | Linear Regression, Decision Tree Regressor, Random Forest Regressor | **Random Forest Regressor** (R² = `0.5988`, RMSE = `359,495.44`) |
| **Classification** | [Project 7: Heart Disease Prediction](project-07-heart-disease-prediction/notebooks/heart_disease_prediction.ipynb) | [Heart Disease Dataset (UCI)](https://archive.ics.uci.edu/dataset/45/heart+disease) | Logistic Regression, KNN, Decision Tree, Random Forest | **Random Forest** (Accuracy = `88.52%`, F1 = `0.8814`, Recall = `92.86%`) |
| **Clustering** | [Project 13: Online Retail Customer Segmentation](project-13-online-retail-customer-segmentation/notebooks/online_retail_customer_segmentation.ipynb) | [Online Retail Dataset (UCI)](https://archive.ics.uci.edu/dataset/352/online+retail) | K-Means, Hierarchical Clustering, DBSCAN | **K-Means (k=4)** (Silhouette Score = `0.3375`) |

## Repository Structure

```text
ml-minor-projects/
├── README.md
├── requirements.txt
├── .gitignore
├── project-04-used-car-price-prediction/
│   ├── data/CAR DETAILS FROM CAR DEKHO.csv
│   ├── notebooks/used_car_price_prediction.ipynb
│   └── reports/project_report.md
├── project-07-heart-disease-prediction/
│   ├── data/processed.cleveland.data
│   ├── notebooks/heart_disease_prediction.ipynb
│   └── reports/project_report.md
└── project-13-online-retail-customer-segmentation/
    ├── data/Online Retail.xlsx
    ├── notebooks/online_retail_customer_segmentation.ipynb
    └── reports/project_report.md
```

## Setup & Usage

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Open any `.ipynb` notebook in Jupyter / VS Code to view the executed code, visualisations, and conclusions, or re-run it:
   ```bash
   python -m jupyter nbconvert --to notebook --execute --inplace <notebook_path>
   ```
