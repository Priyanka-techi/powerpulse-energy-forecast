# ⚡ PowerPulse: Household Energy Usage Forecast

## 📌 Project Overview
PowerPulse is a machine learning project focused on forecasting household electricity consumption using historical energy usage data. The goal is to help households and energy providers better understand usage patterns, predict future demand, and improve energy efficiency and planning.

By analyzing time-series energy data, the system builds regression models to predict **Global Active Power (kW)** and provides insights into consumption behavior.

---

## 🎯 Problem Statement
Accurate prediction of household energy consumption is essential for:
- Reducing electricity costs
- Optimizing energy distribution
- Detecting abnormal usage patterns
- Supporting smart grid systems

This project builds a predictive ML model that estimates household power consumption based on historical data and engineered features.

---

## 🧠 Key Objectives
- Analyze household energy usage patterns
- Build regression models for energy prediction
- Compare multiple ML algorithms
- Evaluate model performance using standard metrics
- Extract insights from feature importance

---

## 🏢 Domain
Energy and Utilities

---

## 📊 Dataset
**Individual Household Electric Power Consumption Dataset**

- Time-series data of household electricity usage
- Includes measurements like:
  - Global Active Power
  - Voltage
  - Sub-metering values
  - Reactive power
  - Intensity

---

## ⚙️ Approach

### 1. Data Understanding & EDA
- Load dataset and inspect structure
- Handle missing values
- Visualize trends and distributions
- Identify correlations and outliers

### 2. Data Preprocessing
- Convert Date & Time into datetime format
- Handle missing values using forward/backward fill
- Normalize numerical values

### 3. Feature Engineering
- Time-based features (hour, day, month)
- Cyclical encoding (sin/cos transformations)
- Rolling statistics (mean, std)
- Lag features for time dependency
- Sub-metering based derived features

### 4. Model Building
Models used:
- Linear Regression
- Ridge Regression
- Random Forest Regressor
- Gradient Boosting Regressor

### 5. Model Evaluation
Metrics:
- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- R² Score
- Cross-validation RMSE

### 6. Deployment Dashboard
- Built using **Streamlit**
- Interactive visualizations
- Live prediction system
- Model performance comparison

---

## 📈 Results
- Best performing model selected based on RMSE
- Clear visualization of predicted vs actual consumption
- Feature importance analysis shows key drivers of energy usage
- Seasonal and hourly consumption patterns identified

---

## 📊 Evaluation Metrics
- **RMSE** → Prediction accuracy
- **MAE** → Average error magnitude
- **R² Score** → Model explanation strength
- **Feature Importance** → Influential factors in prediction

---

## 🛠️ Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn
- Streamlit
- Joblib

---

## 📂 Project Structure
```

PowerPulse/
│
├── household_power_consumption.txt
├── powerpulse_eda.py
├── powerpulse_model.py
├── powerpulse_dashboard.py
│
├── outputs/
│   ├── model_comparison.csv
│   ├── best_model.pkl
│   ├── feature_importance.csv
│   └── plots/
│
└── README.md

````

---

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
````

### 2. Run EDA

```bash
python powerpulse_eda.py
```

### 3. Train Model

```bash
python powerpulse_model.py
```

### 4. Launch Dashboard

```bash
streamlit run powerpulse_dashboard.py
```

---

## 📌 Key Insights

* Energy usage varies strongly by hour of the day
* Seasonal variations significantly affect consumption
* Sub-metering data helps identify appliance-level usage
* Lag features improve prediction accuracy significantly

---

## 📍 Future Improvements

* Integrate weather data for better forecasting
* Deploy model using cloud services
* Add real-time IoT sensor integration
* Implement deep learning models (LSTM/GRU)

---

