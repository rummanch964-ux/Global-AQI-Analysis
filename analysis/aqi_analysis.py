"""
AQI Analysis Script
Reads data/raw_aqi_data.csv, cleans it, analyzes it, and exports data/results.json
for the frontend dashboard to consume.
"""

import pandas as pd
import numpy as np
import json
import os

# STEP 1: Load the dataset

CSV_PATH = "data/raw_aqi_data.csv"
OUTPUT_PATH = "data/results.json"

df = pd.read_csv(CSV_PATH)

print("Columns found in CSV:", df.columns.tolist())
print("Shape:", df.shape)
print(df.head())

# STEP 2: Auto-detect the important columns
# (different AQI datasets name columns slightly differently)

def find_column(possible_names, columns):
    for name in possible_names:
        for col in columns:
            if name.lower() == col.lower():
                return col
    # fallback: partial match
    for name in possible_names:
        for col in columns:
            if name.lower() in col.lower():
                return col
    return None

cols = df.columns.tolist()

city_col = find_column(["City", "city", "location"], cols)
country_col = find_column(["Country", "country"], cols)
aqi_col = find_column(["AQI Value", "AQI", "aqi_value", "aqi"], cols)
date_col = find_column(["Date", "date", "Datetime"], cols)

pm25_col = find_column(["PM2.5 AQI Value", "pm2_5", "pm25"], cols)
co_col = find_column(["CO AQI Value", "co"], cols)
ozone_col = find_column(["Ozone AQI Value", "ozone", "o3"], cols)
no2_col = find_column(["NO2 AQI Value", "no2"], cols)

print("\nDetected columns:")
print("City:", city_col)
print("Country:", country_col)
print("AQI:", aqi_col)
print("Date:", date_col)
print("PM2.5:", pm25_col)
print("CO:", co_col)
print("Ozone:", ozone_col)
print("NO2:", no2_col)

if city_col is None or aqi_col is None:
    raise ValueError(
        "Could not detect City or AQI column automatically. "
        "Please check the printed column list above and edit this script manually."
    )

# STEP 3: Clean the data

df = df.dropna(subset=[city_col, aqi_col])
df[aqi_col] = pd.to_numeric(df[aqi_col], errors="coerce")
df = df.dropna(subset=[aqi_col])
df = df.drop_duplicates(subset=[city_col])

if country_col is None:
    df["Country"] = "Unknown"
    country_col = "Country"

# STEP 4: AQI category bucketing (matches frontend color scale)

def categorize(aqi):
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Moderate"
    elif aqi <= 150:
        return "Unhealthy for Sensitive Groups"
    elif aqi <= 200:
        return "Unhealthy"
    elif aqi <= 300:
        return "Very Unhealthy"
    else:
        return "Hazardous"

df["category"] = df[aqi_col].apply(categorize)

# STEP 5: Core analysis

# Top 5 most polluted + top 3 cleanest (8 total, matches frontend design)
top_polluted = df.nlargest(5, aqi_col)
top_clean = df.nsmallest(3, aqi_col)
city_sample = pd.concat([top_polluted, top_clean])

cities = [
    {
        "name": str(row[city_col]),
        "country": str(row[country_col]),
        "aqi": int(row[aqi_col])
    }
    for _, row in city_sample.iterrows()
]

# Category distribution (% of all cities in each bucket)
category_counts = df["category"].value_counts(normalize=True) * 100
category_distribution = {
    "Good": round(category_counts.get("Good", 0), 1),
    "Moderate": round(category_counts.get("Moderate", 0), 1),
    "Unhealthy for Sensitive Groups": round(category_counts.get("Unhealthy for Sensitive Groups", 0), 1),
    "Unhealthy": round(category_counts.get("Unhealthy", 0), 1),
    "Very Unhealthy": round(category_counts.get("Very Unhealthy", 0), 1),
    "Hazardous": round(category_counts.get("Hazardous", 0), 1),
}

# % unhealthy or worse
pct_unhealthy_or_worse = round(
    category_distribution["Unhealthy"]
    + category_distribution["Very Unhealthy"]
    + category_distribution["Hazardous"],
    1
)

# Correlation between pollutants and overall AQI (if columns exist)
pm25_correlation = None
if pm25_col:
    corr_val = df[[aqi_col, pm25_col]].corr().iloc[0, 1]
    pm25_correlation = round(float(corr_val), 2) if not np.isnan(corr_val) else None

# STEP 6: Seasonal analysis (only if a date column exists)

seasonal_available = False
seasonal_trend = None
winter_summer_ratio = None
peak_city = str(top_polluted.iloc[0][city_col])
peak_monthly_aqi = int(top_polluted.iloc[0][aqi_col])
peak_month = None

if date_col:
    try:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        rep_city_name = peak_city
        rep_city_df = df[df[city_col] == rep_city_name].dropna(subset=[date_col])

        if len(rep_city_df) > 5:
            rep_city_df["month"] = rep_city_df[date_col].dt.month_name()
            monthly_avg = rep_city_df.groupby("month")[aqi_col].mean()

            month_order = ["January","February","March","April","May","June",
                            "July","August","September","October","November","December"]
            monthly_avg = monthly_avg.reindex(month_order).dropna()

            if len(monthly_avg) >= 6:
                seasonal_available = True
                seasonal_trend = {
                    "city": rep_city_name,
                    "months": [m[:3] for m in monthly_avg.index.tolist()],
                    "aqi_by_month": [round(float(v), 1) for v in monthly_avg.values]
                }
                peak_month = monthly_avg.idxmax()
                peak_monthly_aqi = round(float(monthly_avg.max()), 1)

                winter_months = [m for m in ["December","January","February"] if m in monthly_avg.index]
                summer_months = [m for m in ["June","July","August"] if m in monthly_avg.index]
                if winter_months and summer_months:
                    winter_avg = monthly_avg[winter_months].mean()
                    summer_avg = monthly_avg[summer_months].mean()
                    if summer_avg > 0:
                        winter_summer_ratio = round(float(winter_avg / summer_avg), 2)
    except Exception as e:
        print("Seasonal analysis skipped:", e)

# STEP 7: Build insights (dynamic based on what data is available)

insights = []

if pm25_correlation is not None:
    insights.append({
        "tag": "Correlation",
        "figure": f"r = {pm25_correlation}",
        "text": f"PM2.5 shows a correlation of {pm25_correlation} with overall AQI in this dataset."
    })

insights.append({
    "tag": "Coverage",
    "figure": f"{pct_unhealthy_or_worse}%",
    "text": f"{pct_unhealthy_or_worse}% of analyzed cities fall into Unhealthy or worse categories."
})

if winter_summer_ratio is not None:
    insights.append({
        "tag": "Seasonality",
        "figure": f"{winter_summer_ratio}×",
        "text": f"Winter months average {winter_summer_ratio}x higher AQI than summer months in {peak_city}."
    })

insights.append({
    "tag": "Peak City",
    "figure": str(peak_monthly_aqi),
    "text": f"{peak_city} recorded the highest AQI in this dataset at {peak_monthly_aqi}."
})

# STEP 8: Build final JSON matching the frontend contract

result = {
    "generated_at": pd.Timestamp.now().strftime("%Y-%m-%d"),
    "seasonal_available": seasonal_available,
    "stats": {
        "peak_monthly_aqi": peak_monthly_aqi,
        "peak_city": peak_city,
        "peak_month": peak_month if peak_month else "N/A",
        "winter_summer_ratio": winter_summer_ratio if winter_summer_ratio else 0,
        "pm25_correlation": pm25_correlation if pm25_correlation else 0,
        "pct_unhealthy_or_worse": pct_unhealthy_or_worse
    },
    "cities": cities,
    "category_distribution": category_distribution,
    "insights": insights[:3]  # keep top 3 for the dashboard cards
}

if seasonal_available:
    result["seasonal_trend"] = seasonal_trend

# STEP 9: Save

os.makedirs("data", exist_ok=True)
with open(OUTPUT_PATH, "w") as f:
    json.dump(result, f, indent=2)

print(f"\n✅ Done! Real results exported to {OUTPUT_PATH}")
print(f"Seasonal data available: {seasonal_available}")