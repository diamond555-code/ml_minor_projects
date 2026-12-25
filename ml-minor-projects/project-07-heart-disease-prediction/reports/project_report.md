# Project 7: Heart Disease Prediction — Project Report

## 1. Introduction
Cardiovascular disease is a leading cause of mortality worldwide. Early risk screening using routine clinical and demographic measurements allows healthcare providers to identify high-risk patients and recommend timely diagnostic testing or lifestyle interventions.

## 2. Problem Statement
Build and compare supervised classification models to predict whether a patient is likely to have heart disease (`1` = Yes, `0` = No) using clinical attributes such as age, sex, chest pain type, resting blood pressure, serum cholesterol, fasting blood sugar, ECG results, and maximum heart rate achieved.

## 3. Dataset Description
- **Dataset:** Heart Disease Dataset (Cleveland) — `processed.cleveland.data`
- **Source:** [UCI Machine Learning Repository - Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)
- **Size:** 303 patient records and 14 attributes (`age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`, `num`)
- **Target Variable:** Binary `target` derived from `num` (`0` = No Disease, `1..4` = Heart Disease)

## 4. Data Preprocessing
- **Missing Values:** Parsed `'?'` as `NaN`; found minor missing values in `ca` and `thal`, which were imputed using each column's mode.
- **Duplicates:** Checked for duplicate rows; all 303 records were retained.
- **Target Binarisation:** Converted `num` into binary `target` (`0` vs `1`).
- **Train/Test Split:** Stratified 80/20 split (`random_state=42`) yielding 242 training samples (54.1% class 0, 45.9% class 1) and 61 testing samples (54.1% class 0, 45.9% class 1).
- **Feature Scaling:** Applied `StandardScaler` inside pipelines for Logistic Regression and KNN.

## 5. Exploratory Data Analysis (EDA)
- Patients with heart disease tend to have lower maximum heart rate (`thalach` correlation with target = `-0.417`), higher ST depression (`oldpeak`), exercise-induced angina (`exang`), and asymptomatic chest pain (`cp = 4`).
- The class distribution is well balanced (~54.1% No Disease, ~45.9% Heart Disease).

## 6. Data Visualisation
Visualisations generated in [heart_disease_prediction.ipynb](../notebooks/heart_disease_prediction.ipynb) using Matplotlib and Seaborn:
- Target class count plot
- Age distribution by heart disease status (histogram + KDE)
- Chest pain type (`cp`) vs. heart disease count plot
- Scatter plot of `thalach` vs. `age` coloured by target
- Full 14-feature correlation heatmap
- Metric comparison bar chart and Confusion Matrix heatmaps for all four classifiers

## 7. Model Implementation
Implemented four classification algorithms:
1. **Logistic Regression** (`StandardScaler` + `LogisticRegression(max_iter=1000, random_state=42)`)
2. **K-Nearest Neighbours (KNN)** (`StandardScaler` + `KNeighborsClassifier(n_neighbors=7)`)
3. **Decision Tree** (`DecisionTreeClassifier(max_depth=5, min_samples_split=5, random_state=42)`)
4. **Random Forest** (`RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)`)

## 8. Results
Evaluation on the stratified test set (61 patients):

| Model | Accuracy | Precision | Recall | F1-Score |
| --- | ---: | ---: | ---: | ---: |
| **Random Forest** | **0.8852** | **0.8387** | **0.9286** | **0.8814** |
| Logistic Regression | 0.8689 | 0.8125 | 0.9286 | 0.8667 |
| K-Nearest Neighbours (KNN) | 0.8361 | 0.7647 | 0.9286 | 0.8387 |
| Decision Tree | 0.7705 | 0.7333 | 0.7857 | 0.7586 |

## 9. Conclusion
**Random Forest** achieved the highest overall Accuracy (**88.52%**) and F1-Score (**0.8814**), tied with Logistic Regression and KNN on Recall (**92.86%**). Because missing a positive heart disease case (false negative) is costly in clinical screening, high Recall alongside strong Precision makes **Random Forest** and **Logistic Regression** the strongest candidates for early heart disease risk screening.
