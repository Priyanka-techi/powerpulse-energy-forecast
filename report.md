# ⚡ PowerPulse: Household Energy Usage Forecast

## 📌 1. Project Overview

PowerPulse is a machine learning-based project designed to forecast household electricity consumption using historical time-series data. The goal is to help households and energy providers understand usage patterns and optimize energy consumption.

---

## 🎯 2. Problem Statement

Accurate prediction of household energy consumption is essential for:

* Reducing electricity costs
* Improving energy efficiency
* Supporting smart grid systems
* Detecting abnormal usage patterns

This project builds regression models to predict **Global Active Power (kW)** using historical energy usage data.

---

## 📊 3. Dataset Description

Dataset: **Individual Household Electric Power Consumption**

### Features:

* Global_active_power (target)
* Global_reactive_power
* Voltage
* Global_intensity
* Sub_metering_1 (Kitchen)
* Sub_metering_2 (Laundry)
* Sub_metering_3 (HVAC)

### Data Characteristics:

* Time-series data (minute-level)
* Contains missing values ("?")
* Covers multiple years of household energy usage

---

## 🔍 4. Exploratory Data Analysis (EDA)

### Key Insights:

* Energy consumption varies significantly across hours of the day
* Peak usage observed during evening hours
* Sub-metering shows different appliance-level consumption patterns
* Seasonal variations affect power usage

### Visualizations:

(Add images from outputs folder)

* Monthly Average Power → `01_monthly_avg_power.png`
* Distribution Plot → `02_distribution_active_power.png`
* Hourly Usage → `03_hourly_avg_power.png`
* Weekly Trends → `05_sub_metering_trend.png`
* Correlation Heatmap → `06_correlation_heatmap.png`

---

## ⚙️ 5. Data Preprocessing

* Converted Date & Time → Datetime format
* Handled missing values using forward/backward fill
* Converted all numerical columns properly
* Resampled data to hourly level for modeling

---

## 🧠 6. Feature Engineering

### Created Features:

* Time-based:

  * Hour, Day of Week, Month
* Cyclical Encoding:

  * Hour (sin, cos)
  * Month (sin, cos)
* Rolling Features:

  * Rolling mean (30, 60)
  * Rolling standard deviation
* Lag Features:

  * lag_1, lag_5, lag_30
* Derived Feature:

  * Active Energy Unmetered

👉 These features improved model performance significantly.

---

## 🤖 7. Model Building

### Models Used:

* Linear Regression
* Ridge Regression
* Random Forest Regressor
* Gradient Boosting Regressor

---

## 📈 8. Model Evaluation

### Metrics Used:

* RMSE (Root Mean Squared Error)
* MAE (Mean Absolute Error)
* R² Score
* Cross-validation RMSE

### Model Comparison:

(Attach table or paste from `model_comparison.csv`)

---

## 🏆 9. Best Model Selection

Best Model: **(Replace with your model name)**

### Reason:

* Lowest RMSE
* Better generalization (CV score)
* Higher R² score

---

## 📊 10. Results & Insights

* Accurate prediction of energy consumption achieved
* Peak consumption occurs during specific hours
* Sub-metering data helps identify appliance usage
* Lag features improved prediction accuracy
* Seasonal trends clearly visible

---

## 🔮 11. Dashboard

A Streamlit dashboard was developed with:

* EDA visualizations
* Temporal analysis
* Sub-metering insights
* Model evaluation results
* Live prediction system

---

## 🚀 12. Conclusion

This project successfully demonstrates:

* End-to-end ML pipeline
* Effective feature engineering for time-series data
* Strong predictive performance
* Practical real-world application in energy management

---

## 🔧 13. Future Improvements

* Integrate weather data
* Use deep learning (LSTM/GRU)
* Deploy model on cloud
* Real-time IoT integration

---

## 📂 14. Project Deliverables

* Python Scripts (EDA, Model, Dashboard)
* Trained Model (`best_model.pkl`)
* Visualizations (outputs folder)
* Streamlit App
* Report Document

---

## ✅ 15. Summary

PowerPulse provides a complete solution for analyzing and forecasting household energy usage, enabling better decision-making for both consumers and energy providers.
