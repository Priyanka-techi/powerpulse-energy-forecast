"""
PowerPulse: Household Energy Usage Forecast
============================================
Step 3: Streamlit Dashboard
Run: streamlit run powerpulse_dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

sns.set_theme(style="whitegrid", palette="muted")

# ─────────────────────────────────────────
# PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────
st.set_page_config(
    page_title="PowerPulse – Energy Forecast",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ PowerPulse: Household Energy Usage Forecast")
st.markdown("Interactive dashboard for exploring energy consumption patterns and model results.")

# ─────────────────────────────────────────
# DATA LOADERS
# FIX: load_raw returns a COPY so callers can mutate without corrupting the cache
# ─────────────────────────────────────────
@st.cache_data
def load_raw():
    df = pd.read_csv(
        "household_power_consumption.txt",
        sep=";",
        na_values=["?", ""],
        low_memory=False,
    )
    df["Datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S"
    )
    df.drop(columns=["Date", "Time"], inplace=True)
    df.set_index("Datetime", inplace=True)
    num_cols = [
        "Global_active_power", "Global_reactive_power", "Voltage",
        "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.ffill(inplace=True)
    df.bfill(inplace=True)
    return df      # cached original; views work on df.copy()


@st.cache_data
def load_processed():
    path = "outputs/processed_hourly.csv"
    if os.path.exists(path):
        return pd.read_csv(path, index_col=0, parse_dates=True)
    return None


@st.cache_resource
def load_model():
    path = "outputs/best_model.pkl"
    if os.path.exists(path):
        return joblib.load(path)
    return None


# ── load once ──
_df_raw = load_raw()
df_proc  = load_processed()
model    = load_model()

# ─────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────
st.sidebar.header("🔧 Settings")
view = st.sidebar.radio("Select View", [
    "📊 Overview & EDA",
    "⏱ Temporal Patterns",
    "🔌 Sub-metering Analysis",
    "🤖 Model Results",
    "🔮 Live Prediction",
])

# ═══════════════════════════════════════════════════
# VIEW 1 : OVERVIEW & EDA
# ═══════════════════════════════════════════════════
if view == "📊 Overview & EDA":
    df = _df_raw.copy()   # FIX: work on copy to avoid mutating cached object
    st.header("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Records",    f"{len(df):,}")
    col2.metric("Date Range",
                f"{df.index.min().strftime('%Y-%m')} → {df.index.max().strftime('%Y-%m')}")
    col3.metric("Avg Active Power", f"{df['Global_active_power'].mean():.3f} kW")
    col4.metric("Peak Active Power",f"{df['Global_active_power'].max():.3f} kW")

    st.subheader("Sample Data")
    # FIX: use_container_width still valid in st.dataframe — kept
    st.dataframe(df.head(50), use_container_width=True)

    st.subheader("Descriptive Statistics")
    st.dataframe(df.describe().round(3), use_container_width=True)

    st.subheader("Correlation Heatmap")
    num_cols = [
        "Global_active_power", "Global_reactive_power", "Voltage",
        "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
    ]
    corr = df[num_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="coolwarm",
        mask=mask, ax=ax, linewidths=0.5, vmin=-1, vmax=1,
    )
    ax.set_title("Feature Correlation")
    st.pyplot(fig, use_container_width=True)
    plt.close()

# ═══════════════════════════════════════════════════
# VIEW 2 : TEMPORAL PATTERNS
# ═══════════════════════════════════════════════════
elif view == "⏱ Temporal Patterns":
    df = _df_raw.copy()
    st.header("Temporal Energy Patterns")

    resample_opt = st.selectbox("Resample frequency", ["Daily", "Weekly", "Monthly"])
    freq_map     = {"Daily": "D", "Weekly": "W", "Monthly": "MS"}
    freq         = freq_map[resample_opt]

    ts = df["Global_active_power"].resample(freq).mean()
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(ts.index, ts.values, color="#E07B39", linewidth=1.2)
    ax.set_title(f"{resample_opt} Average – Global Active Power", fontweight="bold")
    ax.set_ylabel("kW")
    st.pyplot(fig, use_container_width=True)
    plt.close()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("By Hour of Day")
        df["hour"] = df.index.hour
        hourly = df.groupby("hour")["Global_active_power"].mean()
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(hourly.index, hourly.values, color="#3A7EBF")
        ax.set_xlabel("Hour")
        ax.set_ylabel("Avg kW")
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col2:
        st.subheader("By Day of Week")
        df["dow"] = df.index.dayofweek
        dow_avg   = df.groupby("dow")["Global_active_power"].mean()
        fig, ax   = plt.subplots(figsize=(7, 4))
        ax.bar(["Mon","Tue","Wed","Thu","Fri","Sat","Sun"], dow_avg.values, color="#5BAD6F")
        ax.set_ylabel("Avg kW")
        st.pyplot(fig, use_container_width=True)
        plt.close()

    st.subheader("Seasonal Distribution")
    df["month"]  = df.index.month
    season_map   = {
        12:"Winter", 1:"Winter",  2:"Winter",
        3: "Spring", 4:"Spring",  5:"Spring",
        6: "Summer", 7:"Summer",  8:"Summer",
        9: "Autumn", 10:"Autumn", 11:"Autumn",
    }
    df["season"] = df["month"].map(season_map)
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.boxplot(
        data=df, x="season", y="Global_active_power",
        order=["Winter","Spring","Summer","Autumn"],
        ax=ax, fliersize=1,
    )
    ax.set_ylabel("kW")
    st.pyplot(fig, use_container_width=True)
    plt.close()

# ═══════════════════════════════════════════════════
# VIEW 3 : SUB-METERING
# ═══════════════════════════════════════════════════
elif view == "🔌 Sub-metering Analysis":
    df = _df_raw.copy()
    st.header("Sub-metering Analysis")

    sub_weekly = df[["Sub_metering_1","Sub_metering_2","Sub_metering_3"]].resample("W").mean()
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(sub_weekly.index, sub_weekly["Sub_metering_1"], label="Kitchen (SM1)",     linewidth=1)
    ax.plot(sub_weekly.index, sub_weekly["Sub_metering_2"], label="Laundry (SM2)",     linewidth=1)
    ax.plot(sub_weekly.index, sub_weekly["Sub_metering_3"], label="HVAC/Heater (SM3)", linewidth=1)
    ax.set_title("Weekly Average Sub-metering (Wh)", fontweight="bold")
    ax.legend()
    ax.set_ylabel("Energy (Wh)")
    st.pyplot(fig, use_container_width=True)
    plt.close()

    st.subheader("Average Sub-metering by Hour")
    df["hour"] = df.index.hour
    sm_hourly  = df.groupby("hour")[
        ["Sub_metering_1","Sub_metering_2","Sub_metering_3"]
    ].mean()
    fig, ax = plt.subplots(figsize=(10, 4))
    sm_hourly.plot(ax=ax)
    ax.set_xlabel("Hour")
    ax.set_ylabel("Energy (Wh)")
    ax.legend(["Kitchen","Laundry","HVAC"])
    st.pyplot(fig, use_container_width=True)
    plt.close()

    st.subheader("Average Energy Share by Sub-meter")
    means  = [df["Sub_metering_1"].mean(),
              df["Sub_metering_2"].mean(),
              df["Sub_metering_3"].mean()]
    labels = ["Kitchen", "Laundry", "HVAC/Heater"]
    colors = ["#3A7EBF", "#5BAD6F", "#E07B39"]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.pie(means, labels=labels, colors=colors, autopct="%1.1f%%", startangle=90)
    ax.set_title("Energy Share by Sub-meter")
    st.pyplot(fig, use_container_width=True)
    plt.close()

# ═══════════════════════════════════════════════════
# VIEW 4 : MODEL RESULTS
# ═══════════════════════════════════════════════════
elif view == "🤖 Model Results":
    st.header("Model Training & Evaluation Results")

    csv_path = "outputs/model_comparison.csv"
    if os.path.exists(csv_path):
        cmp = pd.read_csv(csv_path, index_col=0)

        # FIX: cast numeric columns before styling to avoid Styler errors
        for col in ["RMSE", "MAE", "R2", "CV_RMSE_mean", "CV_RMSE_std"]:
            if col in cmp.columns:
                cmp[col] = pd.to_numeric(cmp[col], errors="coerce")

        st.subheader("Model Comparison Table")
        styled = (
            cmp.style
            .highlight_min(subset=["RMSE","MAE"],  color="#d4f7d4", axis=0)
            .highlight_max(subset=["R2"],           color="#d4f7d4", axis=0)
            .format("{:.4f}", subset=["RMSE","MAE","R2","CV_RMSE_mean","CV_RMSE_std"])
        )
        st.dataframe(styled, use_container_width=True)

        st.subheader("RMSE Comparison")
        fig, ax   = plt.subplots(figsize=(8, 4))
        bar_colors = ["#3A7EBF","#E07B39","#5BAD6F","#9B59B6"]
        ax.bar(cmp.index, cmp["RMSE"], color=bar_colors[: len(cmp)], edgecolor="white")
        ax.set_ylabel("RMSE (kW)")
        ax.tick_params(axis="x", rotation=15)
        st.pyplot(fig, use_container_width=True)
        plt.close()

    else:
        st.warning("Run `python powerpulse_model.py` first to generate model outputs.")

    # Feature importance chart
    fi_path = "outputs/feature_importance.csv"
    if os.path.exists(fi_path):
        st.subheader("Feature Importance (Random Forest)")
        fi        = pd.read_csv(fi_path)
        fi_sorted = fi.sort_values("Importance", ascending=True)
        fig, ax   = plt.subplots(figsize=(9, 6))
        ax.barh(
            fi_sorted["Feature"], fi_sorted["Importance"],
            color=plt.cm.viridis(np.linspace(0.2, 0.85, len(fi_sorted))),
        )
        ax.set_xlabel("Importance")
        st.pyplot(fig, use_container_width=True)
        plt.close()

    # Pre-generated PNG plots
    # FIX: st.image width param — use use_column_width=True (valid in all Streamlit versions)
    for png, caption in [
        ("outputs/09_actual_vs_predicted.png", "Actual vs Predicted"),
        ("outputs/10_residuals.png",           "Residual Analysis"),
    ]:
        if os.path.exists(png):
            st.subheader(caption)
            st.image(png, use_column_width=True)

# ═══════════════════════════════════════════════════
# VIEW 5 : LIVE PREDICTION
# ═══════════════════════════════════════════════════
elif view == "🔮 Live Prediction":
    st.header("Live Prediction – Adjust Inputs")

    if model is None:
        st.warning("Run `python powerpulse_model.py` first to train and save the model.")
    else:
        st.markdown("Adjust the feature values below to predict **Global Active Power (kW)**.")

        col1, col2, col3 = st.columns(3)
        with col1:
            hour       = st.slider("Hour of Day", 0, 23, 12)
            month      = st.slider("Month", 1, 12, 6)
            is_weekend = int(st.selectbox("Is Weekend?", ["No (0)", "Yes (1)"]) == "Yes (1)")
        with col2:
            voltage     = st.number_input("Voltage (V)",                  220.0, 255.0, 240.0, step=0.5)
            global_int  = st.number_input("Global Intensity (A)",           0.0,  40.0,   5.0, step=0.1)
            react_power = st.number_input("Global Reactive Power (kVAR)",   0.0,   1.5,   0.1, step=0.01)
        with col3:
            sm1 = st.number_input("Sub-metering 1 – Kitchen (Wh)", 0.0, 80.0,  1.0)
            sm2 = st.number_input("Sub-metering 2 – Laundry (Wh)", 0.0, 80.0,  1.0)
            sm3 = st.number_input("Sub-metering 3 – HVAC (Wh)",    0.0, 80.0, 17.0)

        st.markdown("---")
        col4, col5 = st.columns(2)
        with col4:
            roll_mean_30 = st.number_input("Rolling Mean 30 min (kW)", 0.0, 12.0, 1.5, step=0.1)
            roll_std_30  = st.number_input("Rolling Std 30 min",       0.0,  5.0, 0.3, step=0.05)
            roll_mean_60 = st.number_input("Rolling Mean 60 min (kW)", 0.0, 12.0, 1.5, step=0.1)
        with col5:
            lag_1    = st.number_input("Lag 1 min (kW)",              0.0, 12.0, 1.5, step=0.1)
            lag_5    = st.number_input("Lag 5 min (kW)",              0.0, 12.0, 1.5, step=0.1)
            lag_30   = st.number_input("Lag 30 min (kW)",             0.0, 12.0, 1.5, step=0.1)
            unmetered= st.number_input("Active Energy Unmetered (Wh)",0.0,100.0,10.0, step=0.5)

        # Cyclical encoding
        hour_sin  = np.sin(2 * np.pi * hour  / 24)
        hour_cos  = np.cos(2 * np.pi * hour  / 24)
        month_sin = np.sin(2 * np.pi * month / 12)
        month_cos = np.cos(2 * np.pi * month / 12)

        feat = np.array([[
            react_power, voltage, global_int,
            sm1, sm2, sm3,
            hour_sin, hour_cos, month_sin, month_cos,
            is_weekend, roll_mean_30, roll_std_30, roll_mean_60,
            lag_1, lag_5, lag_30, unmetered,
        ]])

        if st.button("⚡ Predict"):
            pred = model.predict(feat)[0]
            st.success(f"**Predicted Global Active Power: {pred:.3f} kW**")
            if pred < 0.5:
                st.info("🟢 Low consumption – well within normal range")
            elif pred < 2.0:
                st.info("🟡 Moderate consumption")
            else:
                st.warning("🔴 High consumption – consider load optimisation")
