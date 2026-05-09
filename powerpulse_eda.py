"""
PowerPulse: Household Energy Usage Forecast
============================================
Step 1: Exploratory Data Analysis (EDA)
Run: python powerpulse_eda.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import warnings
import os

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted")
OUTPUTS = "outputs"
os.makedirs(OUTPUTS, exist_ok=True)

# ─────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────
print("=" * 60)
print("  PowerPulse – EDA")
print("=" * 60)

df = pd.read_csv(
    "household_power_consumption.txt",
    sep=";",
    na_values=["?", ""],
    low_memory=False,
)

print(f"\nRaw shape : {df.shape}")
print(f"Columns   : {list(df.columns)}")
print("\nFirst 5 rows:")
print(df.head())

# ─────────────────────────────────────────
# 2. PARSE DATETIME
# ─────────────────────────────────────────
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

print(f"\nAfter datetime parse — shape: {df.shape}")

# ─────────────────────────────────────────
# 3. MISSING VALUES
# ─────────────────────────────────────────
missing     = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
mv_df       = pd.DataFrame({"Missing": missing, "Pct (%)": missing_pct})
print("\nMissing values:")
print(mv_df[mv_df["Missing"] > 0])

df.ffill(inplace=True)
df.bfill(inplace=True)
print(f"\nMissing after fill: {df.isnull().sum().sum()}")

# ─────────────────────────────────────────
# 4. BASIC STATISTICS
# ─────────────────────────────────────────
print("\nDescriptive statistics:")
print(df.describe().round(3))

# ─────────────────────────────────────────
# 5. VISUALISATIONS
# ─────────────────────────────────────────

# 5a. Monthly average active power
# FIX: use "MS" (MonthStart) — fully compatible across pandas versions
monthly_avg = df["Global_active_power"].resample("MS").mean()
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(monthly_avg.index, monthly_avg.values, marker="o", linewidth=1.5, color="#E07B39")
ax.set_title("Monthly Average – Global Active Power (kW)", fontsize=14, fontweight="bold")
ax.set_xlabel("Month")
ax.set_ylabel("Avg Power (kW)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(f"{OUTPUTS}/01_monthly_avg_power.png", dpi=150)
plt.close()
print("\n[Saved] 01_monthly_avg_power.png")

# 5b. Distribution of Global Active Power
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(df["Global_active_power"].dropna(), bins=100, color="#3A7EBF", edgecolor="none")
axes[0].set_title("Distribution – Global Active Power")
axes[0].set_xlabel("kW")
axes[0].set_ylabel("Count")

# FIX: replace deprecated vert=False with orientation="horizontal"
axes[1].boxplot(
    df["Global_active_power"].dropna(),
    orientation="horizontal",
    patch_artist=True,
    boxprops=dict(facecolor="#3A7EBF", color="#3A7EBF"),
)
axes[1].set_title("Boxplot – Global Active Power")
axes[1].set_xlabel("kW")
plt.tight_layout()
plt.savefig(f"{OUTPUTS}/02_distribution_active_power.png", dpi=150)
plt.close()
print("[Saved] 02_distribution_active_power.png")

# 5c. Average power by Hour of Day
df["hour"] = df.index.hour
hourly = df.groupby("hour")["Global_active_power"].mean()
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(hourly.index, hourly.values, color="#5BAD6F", edgecolor="white")
ax.set_title("Average Global Active Power by Hour of Day", fontsize=13, fontweight="bold")
ax.set_xlabel("Hour")
ax.set_ylabel("Avg Power (kW)")
ax.set_xticks(range(24))
plt.tight_layout()
plt.savefig(f"{OUTPUTS}/03_hourly_avg_power.png", dpi=150)
plt.close()
print("[Saved] 03_hourly_avg_power.png")

# 5d. Average power by Day of Week
df["dayofweek"] = df.index.dayofweek
dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
dow_avg = df.groupby("dayofweek")["Global_active_power"].mean()
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(dow_labels, dow_avg.values, color="#9B59B6", edgecolor="white")
ax.set_title("Average Global Active Power by Day of Week", fontsize=13, fontweight="bold")
ax.set_xlabel("Day")
ax.set_ylabel("Avg Power (kW)")
plt.tight_layout()
plt.savefig(f"{OUTPUTS}/04_dow_avg_power.png", dpi=150)
plt.close()
print("[Saved] 04_dow_avg_power.png")

# 5e. Sub-metering weekly trend
sub_weekly = df[["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]].resample("W").mean()
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(sub_weekly.index, sub_weekly["Sub_metering_1"], label="Kitchen",          linewidth=1)
ax.plot(sub_weekly.index, sub_weekly["Sub_metering_2"], label="Laundry",          linewidth=1)
ax.plot(sub_weekly.index, sub_weekly["Sub_metering_3"], label="HVAC/Water heater", linewidth=1)
ax.set_title("Weekly Average Sub-metering (Wh)", fontsize=13, fontweight="bold")
ax.set_xlabel("Date")
ax.set_ylabel("Energy (Wh)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUTPUTS}/05_sub_metering_trend.png", dpi=150)
plt.close()
print("[Saved] 05_sub_metering_trend.png")

# 5f. Correlation heatmap
fig, ax = plt.subplots(figsize=(8, 6))
corr = df[num_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(
    corr, annot=True, fmt=".2f", cmap="coolwarm",
    mask=mask, linewidths=0.5, ax=ax, vmin=-1, vmax=1,
)
ax.set_title("Feature Correlation Heatmap", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUTPUTS}/06_correlation_heatmap.png", dpi=150)
plt.close()
print("[Saved] 06_correlation_heatmap.png")

# 5g. Seasonal boxplot
# FIX: pass fliersize instead of deprecated flierprops marker/alpha combo in seaborn
df["month"]  = df.index.month
season_map   = {
    12: "Winter", 1: "Winter",  2: "Winter",
    3:  "Spring", 4: "Spring",  5: "Spring",
    6:  "Summer", 7: "Summer",  8: "Summer",
    9:  "Autumn", 10: "Autumn", 11: "Autumn",
}
df["season"] = df["month"].map(season_map)
order        = ["Winter", "Spring", "Summer", "Autumn"]
palette      = {"Winter": "#4A90D9", "Spring": "#5BAD6F", "Summer": "#E07B39", "Autumn": "#9B59B6"}

fig, ax = plt.subplots(figsize=(9, 5))
sns.boxplot(
    data=df, x="season", y="Global_active_power",
    order=order, palette=palette, ax=ax, fliersize=1,
)
ax.set_title("Global Active Power by Season", fontsize=13, fontweight="bold")
ax.set_xlabel("Season")
ax.set_ylabel("Power (kW)")
plt.tight_layout()
plt.savefig(f"{OUTPUTS}/07_seasonal_boxplot.png", dpi=150)
plt.close()
print("[Saved] 07_seasonal_boxplot.png")

print("\n✅  EDA complete — all plots saved to outputs/")
print("    Next step → run: python powerpulse_model.py")
