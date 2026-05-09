"""
PowerPulse: Household Energy Usage Forecast
============================================
Step 2: Feature Engineering + Model Training & Evaluation
Run: python powerpulse_model.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
import joblib

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted")
OUTPUTS      = "outputs"
os.makedirs(OUTPUTS, exist_ok=True)
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ─────────────────────────────────────────
# 1. LOAD & PREPROCESS
# ─────────────────────────────────────────
print("=" * 60)
print("  PowerPulse – Feature Engineering & Modelling")
print("=" * 60)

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

# ─────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────
print("\n[INFO] Engineering features …")

df["hour"]       = df.index.hour
df["dayofweek"]  = df.index.dayofweek
df["month"]      = df.index.month
df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

# Cyclical encoding – preserves periodicity
df["hour_sin"]   = np.sin(2 * np.pi * df["hour"]  / 24)
df["hour_cos"]   = np.cos(2 * np.pi * df["hour"]  / 24)
df["month_sin"]  = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"]  = np.cos(2 * np.pi * df["month"] / 12)

# Rolling statistics (on minute-level data)
df["roll_mean_30"] = df["Global_active_power"].rolling(30, min_periods=1).mean()
df["roll_std_30"]  = df["Global_active_power"].rolling(30, min_periods=1).std().fillna(0)
df["roll_mean_60"] = df["Global_active_power"].rolling(60, min_periods=1).mean()

# Lag features
df["lag_1"]  = df["Global_active_power"].shift(1)
df["lag_5"]  = df["Global_active_power"].shift(5)
df["lag_30"] = df["Global_active_power"].shift(30)

# Unmetered active energy (clip negatives to 0)
df["active_energy_unmetered"] = (
    df["Global_active_power"] * 1000 / 60
    - df["Sub_metering_1"]
    - df["Sub_metering_2"]
    - df["Sub_metering_3"]
).clip(lower=0)

df.dropna(inplace=True)
print(f"   Shape after feature engineering : {df.shape}")

# ─────────────────────────────────────────
# 3. RESAMPLE TO HOURLY
# ─────────────────────────────────────────
df_hourly = df.resample("h").mean()
df_hourly.dropna(inplace=True)
print(f"   Shape after hourly resample     : {df_hourly.shape}")

FEATURE_COLS = [
    "Global_reactive_power", "Voltage", "Global_intensity",
    "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
    "hour_sin", "hour_cos", "month_sin", "month_cos",
    "is_weekend", "roll_mean_30", "roll_std_30", "roll_mean_60",
    "lag_1", "lag_5", "lag_30",
    "active_energy_unmetered",
]
TARGET = "Global_active_power"

X = df_hourly[FEATURE_COLS].values
y = df_hourly[TARGET].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, shuffle=False
)
print(f"\n   Train size : {X_train.shape[0]:,}  |  Test size : {X_test.shape[0]:,}")

# ─────────────────────────────────────────
# 4. MODEL DEFINITIONS
# ─────────────────────────────────────────
models = {
    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model",  LinearRegression()),
    ]),
    "Ridge Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model",  Ridge(alpha=1.0)),
    ]),
    "Random Forest": Pipeline([
        ("scaler", StandardScaler()),
        # FIX: remove n_jobs from inner RF to avoid nested parallelism with CV
        ("model",  RandomForestRegressor(
            n_estimators=200, max_depth=15,
            min_samples_leaf=5, random_state=RANDOM_STATE,
        )),
    ]),
    "Gradient Boosting": Pipeline([
        ("scaler", StandardScaler()),
        ("model",  GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05,
            max_depth=5, subsample=0.8,
            random_state=RANDOM_STATE,
        )),
    ]),
}

# ─────────────────────────────────────────
# 5. TRAIN & EVALUATE
# ─────────────────────────────────────────
print("\n[INFO] Training models …\n")
kf = KFold(n_splits=5, shuffle=False)

results = {}
for name, pipe in models.items():
    print(f"  → {name}")
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)

    cv_scores = cross_val_score(
        pipe, X_train, y_train, cv=kf,
        scoring="neg_mean_squared_error",
    )
    cv_rmse = np.sqrt(-cv_scores)

    results[name] = {
        "RMSE":         round(rmse, 4),
        "MAE":          round(mae,  4),
        "R2":           round(r2,   4),
        "CV_RMSE_mean": round(cv_rmse.mean(), 4),
        "CV_RMSE_std":  round(cv_rmse.std(),  4),
        "y_pred":       y_pred,
    }
    print(
        f"     RMSE={rmse:.4f}  MAE={mae:.4f}  R²={r2:.4f}  "
        f"CV-RMSE={cv_rmse.mean():.4f} ± {cv_rmse.std():.4f}"
    )

# ─────────────────────────────────────────
# 6. RESULTS TABLE
# ─────────────────────────────────────────
summary = pd.DataFrame(
    {k: {m: v for m, v in v.items() if m != "y_pred"} for k, v in results.items()}
).T
summary.index.name = "Model"

# FIX: cast RMSE to float before idxmin to avoid string-comparison bugs
summary["RMSE"] = summary["RMSE"].astype(float)
summary["MAE"]  = summary["MAE"].astype(float)
summary["R2"]   = summary["R2"].astype(float)

print("\n" + "=" * 60)
print("  Model Comparison Summary")
print("=" * 60)
print(summary.to_string())
summary.to_csv(f"{OUTPUTS}/model_comparison.csv")
print(f"\n[Saved] outputs/model_comparison.csv")

# ─────────────────────────────────────────
# 7. SAVE BEST MODEL
# ─────────────────────────────────────────
best_name = summary["RMSE"].idxmin()
best_pipe  = models[best_name]
joblib.dump(best_pipe, f"{OUTPUTS}/best_model.pkl")
print(f"[Saved] Best model: {best_name}  →  outputs/best_model.pkl")

# ─────────────────────────────────────────
# 8. VISUALISATIONS
# ─────────────────────────────────────────

# 8a. Model comparison bar chart
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
bar_colors = ["#3A7EBF", "#E07B39", "#5BAD6F", "#9B59B6"]
for idx, metric in enumerate(["RMSE", "MAE", "R2"]):
    axes[idx].bar(summary.index, summary[metric], color=bar_colors, edgecolor="white")
    axes[idx].set_title(f"Model Comparison – {metric}", fontsize=11, fontweight="bold")
    axes[idx].set_ylabel(metric)
    axes[idx].tick_params(axis="x", rotation=20)
plt.suptitle("Model Evaluation Metrics", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(f"{OUTPUTS}/08_model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("[Saved] 08_model_comparison.png")

# 8b. Actual vs Predicted – best model
y_pred_best = results[best_name]["y_pred"]
sample      = min(500, len(y_test))
idx_s       = np.linspace(0, len(y_test) - 1, sample, dtype=int)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(y_test[idx_s],       label="Actual",    alpha=0.7, linewidth=1)
axes[0].plot(y_pred_best[idx_s],  label="Predicted", alpha=0.7, linewidth=1, linestyle="--")
axes[0].set_title(f"Actual vs Predicted – {best_name}", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Time Step")
axes[0].set_ylabel("Global Active Power (kW)")
axes[0].legend()

axes[1].scatter(y_test[idx_s], y_pred_best[idx_s], alpha=0.4, s=10, color="#3A7EBF")
lims = [
    min(y_test.min(), y_pred_best.min()),
    max(y_test.max(), y_pred_best.max()),
]
axes[1].plot(lims, lims, "r--", linewidth=1.5, label="Ideal")
axes[1].set_title(f"Scatter – {best_name}", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Actual")
axes[1].set_ylabel("Predicted")
axes[1].legend()

plt.tight_layout()
plt.savefig(f"{OUTPUTS}/09_actual_vs_predicted.png", dpi=150)
plt.close()
print("[Saved] 09_actual_vs_predicted.png")

# 8c. Residuals
residuals = y_test - y_pred_best
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(residuals, bins=80, color="#E07B39", edgecolor="none", alpha=0.85)
axes[0].axvline(0, color="black", linestyle="--")
axes[0].set_title("Residual Distribution", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Residual (kW)")
axes[0].set_ylabel("Count")

axes[1].scatter(y_pred_best[idx_s], residuals[idx_s], alpha=0.3, s=8, color="#9B59B6")
axes[1].axhline(0, color="black", linestyle="--")
axes[1].set_title("Residuals vs Predicted", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Residual (kW)")

plt.tight_layout()
plt.savefig(f"{OUTPUTS}/10_residuals.png", dpi=150)
plt.close()
print("[Saved] 10_residuals.png")

# 8d. Feature Importance (Random Forest)
rf_model    = models["Random Forest"].named_steps["model"]
importances = rf_model.feature_importances_
feat_df     = pd.DataFrame({"Feature": FEATURE_COLS, "Importance": importances})
feat_df.sort_values("Importance", ascending=True, inplace=True)

fig, ax = plt.subplots(figsize=(9, 7))
ax.barh(
    feat_df["Feature"], feat_df["Importance"],
    color=plt.cm.viridis(np.linspace(0.2, 0.85, len(feat_df))),
)
ax.set_title("Feature Importance – Random Forest", fontsize=13, fontweight="bold")
ax.set_xlabel("Importance")
plt.tight_layout()
plt.savefig(f"{OUTPUTS}/11_feature_importance.png", dpi=150)
plt.close()
print("[Saved] 11_feature_importance.png")

feat_df.sort_values("Importance", ascending=False).to_csv(
    f"{OUTPUTS}/feature_importance.csv", index=False
)
print("[Saved] feature_importance.csv")

# ─────────────────────────────────────────
# 9. SAVE PROCESSED DATA
# ─────────────────────────────────────────
df_hourly[[TARGET] + FEATURE_COLS].to_csv(f"{OUTPUTS}/processed_hourly.csv")
print("[Saved] processed_hourly.csv")

print("\n✅  Modelling complete!")
print(f"   Best model : {best_name}")
print(f"   RMSE       : {results[best_name]['RMSE']}")
print(f"   MAE        : {results[best_name]['MAE']}")
print(f"   R²         : {results[best_name]['R2']}")
print("\n   All outputs saved to outputs/")
