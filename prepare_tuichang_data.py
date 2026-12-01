import pandas as pd
import numpy as np

EXCEL_FILE = r"D:\Mizoram\River Water Discharge_Tuichang.xlsx"
RAIN_FILE = r"D:\Mizoram\mizoram_daily_rainfall_1901_2025.csv"
FULL_OUT = r"D:\Mizoram\tuichang_observed_daily_2005_2025.csv"
OUT_2024 = r"D:\Mizoram\observed_discharge_2024.csv"
AREA_KM2 = 1489.38

# 1. Load the discharge sheet (header is on Excel row 7 -> index 6)
df = pd.read_excel(EXCEL_FILE, sheet_name="River Water Discharge - River W", header=6)

# Keep Date and Value, drop footer/disclaimer rows
df = df[["Data Time", "Data Value"]].copy()
df["Date"] = pd.to_datetime(df["Data Time"], errors="coerce").dt.normalize()
df["Discharge_cms"] = pd.to_numeric(df["Data Value"], errors="coerce")
df = df.dropna(subset=["Date", "Discharge_cms"])

# Average any duplicate timestamps on the same day and sort chronologically
df = df.groupby("Date", as_index=False)["Discharge_cms"].mean().sort_values("Date")
df.to_csv(FULL_OUT, index=False)

print(f"Saved clean full series: {FULL_OUT}")
print(f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()} | Total valid days: {len(df)}")
print(f"Min: {df['Discharge_cms'].min():.2f} cms | Mean: {df['Discharge_cms'].mean():.2f} cms | Max: {df['Discharge_cms'].max():.2f} cms")

# 2. Merge with IMD daily rainfall to check annual completeness & runoff ratio
rain = pd.read_csv(RAIN_FILE)
rain.columns = ["Date", "Rain_mm"]
rain["Date"] = pd.to_datetime(rain["Date"])

merged = pd.merge(df, rain, on="Date", how="inner")
merged["Year"] = merged["Date"].dt.year
# Convert daily discharge (m3/s) to catchment runoff depth (mm/day)
merged["Runoff_mm"] = (merged["Discharge_cms"] * 86400) / (AREA_KM2 * 1e6) * 1000

yearly = merged.groupby("Year").agg(
    Valid_Days=("Discharge_cms", "count"),
    Rain_mm=("Rain_mm", "sum"),
    Runoff_mm=("Runoff_mm", "sum"),
    Mean_Q=("Discharge_cms", "mean"),
    Peak_Q=("Discharge_cms", "max"),
    Min_Q=("Discharge_cms", "min"),
)
yearly["Runoff_Ratio"] = yearly["Runoff_mm"] / yearly["Rain_mm"]

print("\n=== Year-by-Year Data Completeness & Water Balance (2005–2025) ===")
print(yearly.round(2).to_string())

# 3. Export 2024 observed data for calibrate_hms.py
df_2024 = df[df["Date"].dt.year == 2024][["Date", "Discharge_cms"]].copy()
df_2024.to_csv(OUT_2024, index=False)
print(f"\nSaved 2024 observed series ({len(df_2024)} days) -> {OUT_2024}")

# 4. Show top 10 highest observed flow days in 2024 (to spot storm events)
if not df_2024.empty:
    print("\n=== Top 10 Observed Discharge Days in 2024 ===")
    print(df_2024.nlargest(10, "Discharge_cms").to_string(index=False))