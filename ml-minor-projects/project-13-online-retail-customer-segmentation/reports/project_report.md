# Project 13: Online Retail Customer Segmentation — Project Report

## 1. Introduction
Customer segmentation enables e-commerce and retail businesses to understand distinct purchasing behaviours across their customer base. Rather than treating all shoppers identically, businesses can tailor loyalty rewards, targeted promotions, and re-engagement campaigns to each segment.

## 2. Problem Statement
Apply unsupervised clustering algorithms to segment online retail customers based on **Recency** (days since last purchase), **Frequency** (number of unique orders), and **Monetary** (total spending), and compare the resulting clusters to identify high-value loyal shoppers and inactive customers.

## 3. Dataset Description
- **Dataset:** Online Retail Dataset — `Online Retail.xlsx`
- **Source:** [UCI Machine Learning Repository - Online Retail Dataset](https://archive.ics.uci.edu/dataset/352/online+retail)
- **Raw Size:** 541,909 transaction rows and 8 columns (`InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`)

## 4. Data Preprocessing
- Removed 135,080 rows with missing `CustomerID`.
- Excluded cancelled transactions (`InvoiceNo` starting with `'C'`).
- Filtered out non-positive `Quantity` and `UnitPrice` values and dropped duplicate rows, resulting in **392,692 clean transactions** across **4,338 unique customers**.
- Engineered **RFM** features per customer (`Recency`, `Frequency`, `Monetary` where `TotalPrice = Quantity * UnitPrice`).
- Applied `np.log1p` transformation to reduce right-skewness and `StandardScaler` to normalize RFM features.

## 5. Exploratory Data Analysis (EDA)
- **Recency:** Mean = 92.54 days, Median = 51 days (range: 1 to 374 days).
- **Frequency:** Mean = 4.27 orders, Median = 2 orders (max: 209 orders).
- **Monetary:** Mean = £2,048.69, Median = £668.57 (max: £280,206.02).
- `Frequency` and `Monetary` are positively correlated (`r = 0.553`), while `Recency` is negatively correlated with `Frequency` (`r = -0.261`).

## 6. Data Visualisation
Visualisations generated in [online_retail_customer_segmentation.ipynb](../notebooks/online_retail_customer_segmentation.ipynb) using Matplotlib and Seaborn:
- Histograms + KDE of Recency, Frequency, and Monetary distributions
- Top 10 countries by transaction count
- Elbow Method (inertia) and Silhouette Score plots for `k = 2..8`
- Ward linkage Dendrogram (500-customer sample)
- 2D PCA cluster scatter plots (93.87% variance explained) comparing K-Means, Hierarchical Clustering, and DBSCAN
- Boxplots of Recency, Frequency, and Monetary by K-Means cluster

## 7. Model Implementation
Implemented three unsupervised clustering algorithms on the scaled RFM features:
1. **K-Means Clustering** (`KMeans(n_clusters=4, random_state=42, n_init=10)`)
2. **Hierarchical Clustering** (`AgglomerativeClustering(n_clusters=4, linkage='ward')`)
3. **DBSCAN** (`DBSCAN(eps=0.55, min_samples=15)`)

## 8. Results
Comparison of clustering algorithms:

| Algorithm | Clusters Found | Silhouette Score | Notes |
| --- | ---: | ---: | --- |
| **K-Means (k=4)** | **4** | **0.3375** | All 4,338 customers assigned |
| DBSCAN (`eps=0.55, min_samples=15`) | 2 | 0.2946 | 1.9% noise (`-1`) excluded |
| Hierarchical (Ward, `k=4`) | 4 | 0.2800 | All 4,338 customers assigned |

K-Means (`k=4`) identified four actionable customer segments:
- **Cluster 0 (713 customers — Champions / High-Value Loyalists):** Mean Recency = 12.17 days, Mean Frequency = 13.75 orders.
- **Cluster 2 (837 customers — Recent / Promising Shoppers):** Mean Recency = 17.70 days, Mean Frequency = 2.19 orders.
- **Cluster 3 (1,166 customers — Regular / Core Customers):** Mean Recency = 71.64 days, Mean Frequency = 4.08 orders.
- **Cluster 1 (1,622 customers — At-Risk / Inactive Customers):** Mean Recency = 181.51 days, Mean Frequency = 1.32 orders.

## 9. Conclusion
**K-Means Clustering (`k=4`)** achieved the highest Silhouette Score (**0.3375**) and produced the most balanced, interpretable customer segments. Businesses can immediately use these segments to reward Champions (Cluster 0), nurture Recent Shoppers (Cluster 2), cross-sell Regular Customers (Cluster 3), and run win-back campaigns for At-Risk/Inactive Customers (Cluster 1).
