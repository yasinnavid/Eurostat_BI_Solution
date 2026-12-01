# Eurostat Asylum Analytics

### End-to-End Business Intelligence, Data Engineering & Machine Learning Solution

An end-to-end analytics solution for exploring and analyzing European asylum application trends using data from the **Eurostat API**.

The project demonstrates a complete analytical workflow:

**Eurostat API → Python ETL → DuckDB Data Warehouse → Machine Learning → Power BI**

It combines automated data extraction and transformation, analytical data warehousing, interactive business intelligence, time-series forecasting, and unsupervised machine learning in a single solution.

---

## 📌 Project Overview

European asylum statistics contain multiple dimensions including country of asylum, country of citizenship, age, sex and reporting period.

This project transforms raw Eurostat asylum data into an analysis-ready environment designed for historical analysis, interactive visualization, forecasting and country profiling.

The solution covers monthly asylum application data beginning in **2015**, with a dynamically updated pipeline for the latest available data.

The ETL configuration uses Eurostat dataset **`migr_asyappctzm`**, monthly frequency and first-time applicant data, with dimensions including citizenship, sex, age and geography.

---

## 🏗️ Solution Architecture

```text
                     EUROSTAT
                   SDMX REST API
                         │
                         ▼
                ┌─────────────────┐
                │   Python ETL    │
                │ Pandas / NumPy  │
                └────────┬────────┘
                         │
              Clean • Transform • Map
                         │
                         ▼
                ┌─────────────────┐
                │     DuckDB      │
                │ Data Warehouse  │
                └────────┬────────┘
                         │
             ┌───────────┴───────────┐
             │                       │
             ▼                       ▼
       Machine Learning           Power BI
             │                       │
      ┌──────┼──────┐         Interactive
      │      │      │         Dashboards &
   Prophet XGBoost K-Means        Analytics
```

The ETL layer connects directly to Eurostat's SDMX API, retrieves the requested data in citizenship chunks, transforms SDMX dimensions into analytical fields, maps geographic codes to readable country names and reshapes the data into a monthly analytical structure.

---

## 🔄 ETL Pipeline

The data pipeline is implemented in **Python** and designed to separate historical processing from incremental updates.

### 1. Extract

Data is retrieved directly from the **Eurostat SDMX 3.0 API**.

The extraction process:

- Builds API requests dynamically from a JSON configuration
- Retrieves monthly asylum application data
- Processes citizenships in configurable chunks
- Supports multiple age and sex categories
- Retrieves multiple asylum and citizenship countries
- Separates historical and current-period extraction

### 2. Transform

Raw Eurostat data is converted into an analytics-ready structure through:

- SDMX key decomposition
- Handling of Eurostat statistical flags
- Age-category standardization
- Sex-category standardization
- Country-code mapping
- Conversion from wide to long format
- Standardized monthly date fields
- Duplicate handling and data-type conversion

The resulting analytical dataset contains dimensions such as:

```text
Country of Asylum
Country of Citizenship
Sex
Age Group
Month
Applications
```

### 3. Build Historical Dataset

Historical extracts covering **2015–2019** and **2020–2024** are combined into a consolidated dataset. The build process validates the expected schema, removes exact duplicates, sorts records deterministically and creates a standardized monthly date field.

### 4. Incremental Refresh

The current-period pipeline dynamically determines the latest extraction period using a configurable lag rather than requiring a fixed end date.

The latest data is refreshed inside DuckDB by replacing only the relevant current-year slice instead of rebuilding the entire warehouse. The pipeline also records extraction, transformation and loading runtimes as well as memory usage and output size.

---

## 🗄️ DuckDB Data Warehouse

**DuckDB** is used as the analytical warehouse between the ETL and reporting/ML layers.

The central asylum application dataset provides a structured historical source that can be queried directly by downstream analytical processes.

The main analytical table is:

```text
eurostat.asylum_applications
```

The incremental ETL process uses database transactions to refresh the current-period data safely.

DuckDB is also used to persist outputs from the machine-learning layer, allowing analytical and predictive data to be consumed from the same environment.

---

## 🤖 Machine Learning

The project extends beyond descriptive BI by implementing three machine-learning approaches.

### 🔮 Prophet Forecasting

**Prophet** is used for time-series forecasting of monthly asylum applications.

The forecasting process:

- Trains primarily on **2015–2024** historical data
- Models the highest-volume asylum geographies
- Uses logarithmic transformation to reduce the impact of extreme observations
- Incorporates monthly seasonality
- Generates **24-month forecasts**
- Generates prediction intervals
- Uses a seasonal-naive fallback where Prophet is not suitable
- Stores forecasting and cross-validation metrics in DuckDB

Evaluation includes:

- MAE
- RMSE
- MAPE
- Prediction-interval coverage

A separate backtesting implementation trains through **2023** and predicts 2024, allowing forecasts to be compared with known observations.

### 🌲 XGBoost Forecasting

A second forecasting approach uses **XGBoost regression**.

The model transforms the monthly time series into a supervised-learning problem using:

- 12 lag features
- 3-month rolling averages
- 6-month rolling averages
- First differences
- Calendar month
- Year
- Time trend

The target is modeled using a `log1p` transformation and forecasts are generated recursively for a **24-month horizon**.

Model evaluation uses time-series cross-validation with:

**MAE • RMSE • MAPE**

The results are stored back in the DuckDB analytical environment for downstream analysis.

### 🎯 K-Means Country Profiling

**K-Means clustering** is used to identify similarities between asylum countries based on the composition of applicants' countries of citizenship.

For each year, the model:

1. Identifies the top 20 citizenship groups
2. Calculates their share within each asylum country
3. Standardizes these features
4. Groups asylum countries into **5 clusters**
5. Attempts to preserve cluster consistency between years
6. Stores both cluster assignments and centroid characteristics in DuckDB

The clustering analysis covers **2020–2025**.

This provides a different perspective from traditional reporting by identifying countries with similar asylum-origin profiles.

---

## 📊 Power BI Analytics

The final analytical layer uses **Power BI** to turn the processed data warehouse into an interactive BI environment.

The reporting layer supports analysis across dimensions such as:

- Asylum applications over time
- Country of asylum
- Country of citizenship
- Age groups
- Sex
- Geographic patterns
- Historical trends
- Forecasted application levels
- Country profiles and clustering results

This separates data preparation from visualization: transformation and analytical logic are handled upstream, while Power BI focuses on exploration, visualization and decision support.

---

## 📁 Project Structure

```text
eurostat-asylum-analytics/
│
├── config/
│   └── 00_config.json
│
├── etl/
│   ├── 01_ETL_Asylum_2015_2019.py
│   ├── 01_ETL_Asylum_2020_2024.py
│   ├── 02_ETL_Asylum_2025.py
│   ├── 04_build.py
│   └── 05_load.py
│
├── machine_learning/
│   ├── 01_prophet_v4.py
│   ├── 01_prophet_v4_evaluation.py
│   ├── 02_k-means_profile.py
│   └── 04_XGBoost.py
│
├── architecture/
│   └── BI Architecture.pdf
│
├── powerbi/
│   └── [Power BI files / screenshots]
│
├── reference/
│   └── Country_codes.csv
│
├── requirements.txt
└── README.md
```

---

## 🛠️ Technology Stack

| Area | Technologies |
|---|---|
| Data Source | Eurostat SDMX API |
| ETL | Python, Pandas, NumPy |
| Data Warehouse | DuckDB |
| Data Processing | Pandas, SQL |
| BI & Visualization | Power BI |
| Forecasting | Prophet, XGBoost |
| Clustering | Scikit-learn K-Means |
| Model Evaluation | Time-Series Cross-Validation, MAE, RMSE, MAPE |
| Configuration | JSON |
| Version Control | Git / GitHub |

---

## 📈 Analytical Capabilities

The solution supports questions such as:

- How have asylum applications evolved since 2015?
- Which countries receive the highest numbers of applications?
- Which citizenship groups account for the largest asylum flows?
- How do asylum patterns differ by age and sex?
- How does seasonality affect monthly asylum applications?
- What are projected asylum application levels?
- How do Prophet and XGBoost forecasts compare?
- Which asylum countries display similar citizenship-origin profiles?
- How do these profiles change over time?

---

## ⚙️ Running the Project

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd eurostat-asylum-analytics
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Typical dependencies include:

```text
pandas
numpy
duckdb
prophet
xgboost
scikit-learn
psutil
matplotlib
seaborn
```

### 3. Configure the pipeline

Update:

```text
config/00_config.json
```

with the appropriate local paths and extraction parameters.

### 4. Run the ETL pipeline

Run the historical extraction scripts followed by the build/load processes.

For subsequent refreshes, the dynamic ETL pipeline retrieves the newest available Eurostat monthly data and replaces the relevant current-year slice in DuckDB.

### 5. Run machine-learning models

Run the Prophet, XGBoost and K-Means scripts after the warehouse has been populated.

### 6. Connect Power BI

Connect Power BI to the analytical warehouse and use the resulting tables for reporting, forecasting and exploratory analysis.

---

## 🎓 Academic Context

This project was developed as part of a **Master's Thesis** and demonstrates the design and implementation of a complete Business Intelligence solution using official European statistical data.

It brings together concepts from:

- Business Intelligence
- Data Engineering
- ETL architecture
- Analytical data warehousing
- Data visualization
- Time-series forecasting
- Machine learning
- Statistical analysis

The project was designed not only to visualize historical asylum statistics, but to demonstrate how an end-to-end analytical system can move from **raw public API data to structured information, predictive analytics and interactive BI insights**.

---

## 🚀 Future Improvements

Potential extensions include:

- Automated pipeline scheduling
- Containerization with Docker
- Cloud-based analytical storage
- Automated data-quality validation
- Additional forecasting algorithms
- Formal model comparison and selection
- CI/CD with GitHub Actions
- Automated Power BI dataset refresh
- Model monitoring and forecast-drift analysis

---

## 👤 Author

**Yasin Navid**

*Master's Thesis Project | Business Intelligence • Data Engineering • Machine Learning*
