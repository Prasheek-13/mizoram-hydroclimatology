import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

OBS_FILE = r"D:\Mizoram\tuichang_observed_daily_2005_2025.csv"
RAIN_FILE = r"D:\Mizoram\mizoram_daily_rainfall_1901_2025.csv"
AUDIT_PLOT = r"D:\Mizoram\Figure_9_Tuichang_Data_Audit.png"
EVENTS_CSV = r"D:\Mizoram\candidate_storm_events.csv"
AREA_KM2 = 1489.38

# 1. Load and merge observed discharge + IMD rainfall
obs = pd.read_csv(OBS_FILE, parse_dates=["Date"])
rain = pd.read_csv(RAIN_FILE)
rain.columns = ["Date", "Rain_mm"]
rain["Date"] = pd.to_datetime(rain["Date"])

df = pd.merge(obs, rain, on="Date", how="inner").sort_values("Date").reset_index(drop=True)
df["Year"] = df["Date"].dt.year
df["Runoff_mm"] = (df["Discharge_cms"] * 86400) / (AREA_KM2 * 1e6) * 1000

# 2. Plot Data Audit (2005–2025) highlighting the post-2020 anomaly
yearly = df.groupby("Year").agg(
    Rain_mm=("Rain_mm", "sum"),
    Runoff_mm=("Runoff_mm", "sum"),
    Valid_Days=("Discharge_cms", "count"),
).reset_index()
yearly["Runoff_Ratio"] = yearly["Runoff_mm"] / yearly["Rain_mm"]
yearly = yearly[yearly["Valid_Days"] >= 200]  # exclude partial years < 200 days

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), gridspec_kw={"height_ratios": [1.2, 1]})

ax1.plot(df["Date"], df["Discharge_cms"], color="#1f77b4", linewidth=0.9, label="Observed Daily Discharge")
ax1.axvline(pd.Timestamp("2020-01-01"), color="#d62728", linestyle="--", linewidth=1.6, label="2020 Regime Break")
ax1.axvspan(pd.Timestamp("2020-01-01"), df["Date"].max(), color="#d62728", alpha=0.08)
ax1.set_title("Tuichang Station (CWC) — Observed Discharge Audit (2005–2025)", fontsize=13, fontweight="bold")
ax1.set_ylabel("Discharge (m³/s)")
ax1.grid(True, linestyle="--", alpha=0.4)
ax1.legend(loc="upper right")

colors = ["#2ca02c" if y < 2020 else "#d62728" for y in yearly["Year"]]
ax2.bar(yearly["Year"], yearly["Runoff_Ratio"], color=colors, alpha=0.85, edgecolor="black", linewidth=0.5)
ax2.axhline(yearly[yearly["Year"] < 2020]["Runoff_Ratio"].mean(), color="#2ca02c", linestyle="--",
            label=f"2005–2019 Mean RR = {yearly[yearly['Year'] < 2020]['Runoff_Ratio'].mean():.2f}")
ax2.axhline(yearly[yearly["Year"] >= 2020]["Runoff_Ratio"].mean(), color="#d62728", linestyle=":",
            label=f"2020–2025 Mean RR = {yearly[yearly['Year'] >= 2020]['Runoff_Ratio'].mean():.2f}")
ax2.set_title("Annual Runoff Ratio (Runoff / IMD Rainfall)", fontsize=12, fontweight="bold")
ax2.set_xlabel("Year")
ax2.set_ylabel("Runoff Ratio (-)")
ax2.set_xticks(yearly["Year"])
ax2.tick_params(axis="x", rotation=45)
ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
ax2.legend()

plt.tight_layout()
plt.savefig(AUDIT_PLOT, dpi=300)
print(f"Saved data audit figure -> {AUDIT_PLOT}")

# 3. Identify clean storm events in reliable years (2006–2019)
# Look for local peak discharge > 250 m3/s separated by at least 20 days
rel = df[(df["Year"] >= 2006) & (df["Year"] <= 2019)].copy().reset_index(drop=True)
events = []
i = 10
while i < len(rel) - 10:
    window = rel.iloc[i - 7 : i + 10]
    if rel.loc[i, "Discharge_cms"] == window["Discharge_cms"].max() and rel.loc[i, "Discharge_cms"] >= 250:
        ev = rel.iloc[i - 5 : i + 10].copy()  # 15-day event window
        # Check for continuous daily dates (no missing days)
        if (ev["Date"].iloc[-1] - ev["Date"].iloc[0]).days == 14:
            total_rain = ev["Rain_mm"].sum()
            total_runoff = ev["Runoff_mm"].sum()
            init_q = ev["Discharge_cms"].iloc[0]
            peak_q = ev["Discharge_cms"].max()
            # Quick check: rain peaks 0-2 days before Q peak
            rain_peak_date = ev.loc[ev["Rain_mm"].idxmax(), "Date"]
            q_peak_date = ev.loc[ev["Discharge_cms"].idxmax(), "Date"]
            lag_days = (q_peak_date - rain_peak_date).days
            ev_rr = total_runoff / total_rain if total_rain > 0 else np.nan

            if 0 <= lag_days <= 2 and 0.25 <= ev_rr <= 0.85:
                events.append({
                    "Start_Date": ev["Date"].iloc[0].strftime("%Y-%m-%d"),
                    "Peak_Date": q_peak_date.strftime("%Y-%m-%d"),
                    "End_Date": ev["Date"].iloc[-1].strftime("%Y-%m-%d"),
                    "Init_Q_cms": round(init_q, 1),
                    "Peak_Q_cms": round(peak_q, 1),
                    "Rain_mm": round(total_rain, 1),
                    "Runoff_mm": round(total_runoff, 1),
                    "Event_RR": round(ev_rr, 2),
                    "Lag_Days": lag_days,
                })
                i += 20
                continue
    i += 1

ev_df = pd.DataFrame(events).sort_values("Peak_Q_cms", ascending=False)
ev_df.to_csv(EVENTS_CSV, index=False)
print(f"\n=== Top Clean Candidate Storm Events (2006–2019) for Stage 1 Event Modeling ===")
print(ev_df.head(12).to_string(index=False))