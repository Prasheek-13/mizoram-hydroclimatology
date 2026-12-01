import glob
import os
import re
import subprocess
import numpy as np
import pandas as pd
from scipy.stats import norm, theilslopes
import matplotlib.pyplot as plt

PROJECT_DIR = r"D:\Mizoram\Mizoram_Basin"
DSS_FILE = os.path.join(PROJECT_DIR, "Mizoram_Basin.dss")
DSS_OUT = os.path.join(PROJECT_DIR, "Run_2024.dss")
CONTROL_FILE = os.path.join(PROJECT_DIR, "Control_2024.control")
HMS_CMD = r"C:\Program Files\HEC\HEC-HMS\4.13\HEC-HMS.cmd"
JYTHON_SCRIPT = os.path.join(PROJECT_DIR, "run_century.script")

RAIN_CSV = r"D:\Mizoram\mizoram_daily_rainfall_1901_2025.csv"
OBS_CSV = r"D:\Mizoram\tuichang_observed_daily_2005_2025.csv"
STAGE1_CSV = r"D:\Mizoram\stage1_event_results.csv"
STAGE2_CSV = r"D:\Mizoram\stage2_continuous_results.csv"

CLEAN_RAIN_TMP = os.path.join(PROJECT_DIR, "imd_1901_2025_clean.csv")
SIM_CENTURY_CSV = os.path.join(PROJECT_DIR, "century_sim_out.csv")
ANNUAL_OUT_CSV = r"D:\Mizoram\century_annual_runoff_1903_2025.csv"
PLOT_FILE = r"D:\Mizoram\Figure_12_Century_Runoff_And_Regime_Audit.png"
EXCEL_OUT = r"D:\Mizoram\Mizoram_Hydrology_Results.xlsx"

CATCHMENT_AREA_KM2 = 1489.38


def prepare_rainfall_and_windows():
    """Formats 1901–2025 IMD daily rainfall and updates .gage and .control windows."""
    rain = pd.read_csv(RAIN_CSV)
    rain.columns = ["Date", "Rain_mm"]
    rain["Date"] = pd.to_datetime(rain["Date"])
    rain = rain.sort_values("Date").drop_duplicates("Date")
    rain["Rain_mm"] = rain["Rain_mm"].fillna(0.0).clip(lower=0.0)

    clean = pd.DataFrame({
        "Y": rain["Date"].dt.year,
        "M": rain["Date"].dt.month,
        "D": rain["Date"].dt.day,
        "Rain": rain["Rain_mm"].round(3),
    })
    clean.to_csv(CLEAN_RAIN_TMP, index=False, header=False)

    for gage_file in glob.glob(os.path.join(PROJECT_DIR, "*.gage")):
        with open(gage_file, "r") as f:
            gtxt = f.read()
        gtxt = re.sub(r"Start Date:.*", "Start Date: 1 January 1901", gtxt)
        gtxt = re.sub(r"End Date:.*", "End Date: 31 December 2025", gtxt)
        with open(gage_file, "w") as f:
            f.write(gtxt)

    with open(CONTROL_FILE, "r") as f:
        ctxt = f.read()
    ctxt = re.sub(r"Start Date:.*", "Start Date: 31 December 1900", ctxt)
    ctxt = re.sub(r"End Date:.*", "End Date: 31 December 2025", ctxt)
    with open(CONTROL_FILE, "w") as f:
        f.write(ctxt)

    return rain


def run_century_hms():
    """Loads 1901–2025 rainfall into DSS, runs HEC-HMS 4.13, and exports simulated flow."""
    if os.path.exists(DSS_OUT):
        os.remove(DSS_OUT)
    if os.path.exists(SIM_CENTURY_CSV):
        os.remove(SIM_CENTURY_CSV)

    jython = f"""from hms.model.JythonHms import *
from hec.heclib.dss import HecDss
from hec.heclib.util import HecTime
import csv, jarray

MONTHS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

dss_in = HecDss.open(r"{DSS_FILE}")
in_paths = [p for p in dss_in.getCatalogedPathnames() if "PRECIP" in p.upper()]
ts_rain = dss_in.get(in_paths[0], True)

ht = HecTime()
times = []
vals = []
with open(r"{CLEAN_RAIN_TMP}", "r") as f:
    for row in csv.reader(f):
        y, m, d, val = int(row[0]), int(row[1]), int(row[2]), float(row[3])
        ht.set("%02d%s%04d, 2400" % (d, MONTHS[m - 1], y))
        times.append(ht.value())
        vals.append(val)

ts_rain.startTime = times[0]
ts_rain.numberValues = len(times)
ts_rain.times = jarray.array(times, "i")
ts_rain.values = jarray.array(vals, "d")
dss_in.put(ts_rain)
dss_in.done()

OpenProject("Mizoram_Basin", r"{PROJECT_DIR}")
Compute("Run_2024")

dss_out = HecDss.open(r"{DSS_OUT}")
out_paths = [
    p for p in dss_out.getCatalogedPathnames()
    if "MIZORAM_SUBBASIN" in p.upper() and len(p.split("/")) > 3 and p.split("/")[3].upper() == "FLOW"
]
ts_flow = dss_out.get(out_paths[0], True)

with open(r"{SIM_CENTURY_CSV}", "wb") as f:
    w = csv.writer(f)
    w.writerow(["Date", "Sim_cms"])
    for t, v in zip(ts_flow.times, ts_flow.values):
        ht.set(t)
        w.writerow([ht.dateAndTime(4), v])

dss_out.done()
Exit(0)
"""
    with open(JYTHON_SCRIPT, "w") as f:
        f.write(jython)

    res = subprocess.run(
        [HMS_CMD, "-script", JYTHON_SCRIPT],
        cwd=os.path.dirname(HMS_CMD),
        capture_output=True,
        text=True,
    )
    if not os.path.exists(SIM_CENTURY_CSV):
        raise RuntimeError(f"HEC-HMS century run failed:\n{res.stdout[-1500:]}\n{res.stderr[-1500:]}")

    df = pd.read_csv(SIM_CENTURY_CSV)
    df["Date"] = pd.to_datetime(df["Date"].str.split(",").str[0], format="%d%b%Y")
    return df


def mann_kendall_sen(y):
    """Computes Mann-Kendall Z, two-sided p-value, and Theil-Sen slope per decade."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    s = 0
    for i in range(n - 1):
        s += np.sum(np.sign(y[i + 1:] - y[i]))
    var_s = n * (n - 1) * (2 * n + 5) / 18.0
    z = (s - 1) / np.sqrt(var_s) if s > 0 else ((s + 1) / np.sqrt(var_s) if s < 0 else 0.0)
    p = 2.0 * (1.0 - norm.cdf(abs(z)))
    slope_yr, intercept, _, _ = theilslopes(y, np.arange(n))
    return z, p, slope_yr * 10.0, slope_yr, intercept


def main():
    print("Step 1: Preparing 1901–2025 daily rainfall and updating HEC-HMS windows...")
    rain_df = prepare_rainfall_and_windows()

    print("Step 2: Executing 125-year HEC-HMS SMA reconstruction (1901–2025)...")
    sim_df = run_century_hms()

    full = pd.merge(rain_df, sim_df, on="Date", how="inner")
    full["Year"] = full["Date"].dt.year
    full["Month"] = full["Date"].dt.month

    # Convert daily cms to daily runoff depth (mm/day) over 1489.38 km²
    full["Sim_Runoff_mm"] = full["Sim_cms"] * 86400.0 / (CATCHMENT_AREA_KM2 * 1e6) * 1000.0

    # Exclude 1901–1902 spin-up -> 1903–2025 (123 years)
    analysis = full[full["Year"] >= 1903].copy()
    jjas = analysis[analysis["Month"].isin([6, 7, 8, 9])]

    ann = analysis.groupby("Year").agg(
        Annual_Rain_mm=("Rain_mm", "sum"),
        Annual_Runoff_mm=("Sim_Runoff_mm", "sum"),
        Mean_Discharge_cms=("Sim_cms", "mean"),
        Peak_Discharge_cms=("Sim_cms", "max"),
    ).reset_index()

    jjas_ann = jjas.groupby("Year").agg(
        JJAS_Rain_mm=("Rain_mm", "sum"),
        JJAS_Runoff_mm=("Sim_Runoff_mm", "sum"),
    ).reset_index()

    ann = pd.merge(ann, jjas_ann, on="Year")
    ann["Runoff_Coeff"] = (ann["Annual_Runoff_mm"] / ann["Annual_Rain_mm"]).round(3)
    ann.to_csv(ANNUAL_OUT_CSV, index=False)

    # Century-scale Mann-Kendall & Sen's slope trends
    trend_rows = []
    for col, label in [
        ("Annual_Rain_mm", "Annual Rainfall (mm/yr)"),
        ("Annual_Runoff_mm", "Simulated Annual Runoff (mm/yr)"),
        ("JJAS_Runoff_mm", "Simulated Monsoon JJAS Runoff (mm/yr)"),
        ("Peak_Discharge_cms", "Simulated Annual Max Peak Flow (m³/s)"),
    ]:
        z, p, dec_slope, yr_slope, intercept = mann_kendall_sen(ann[col].values)
        trend_rows.append({
            "Variable": label,
            "Mean_1903_2025": round(ann[col].mean(), 2),
            "MK_Z": round(z, 3),
            "p_value": round(p, 4),
            "Sen_Slope_per_Decade": round(dec_slope, 2),
        })
    trend_df = pd.DataFrame(trend_rows)
    print("\n=== Century-Scale Hydroclimatic Trend Summary (1903–2025) ===")
    print(trend_df.to_string(index=False))

    # Post-2020 Regime-Shift Audit (2006–2019 Reliable vs 2020–2025 Anomalous)
    obs = pd.read_csv(OBS_CSV, parse_dates=["Date"])
    comp = pd.merge(obs, full[["Date", "Rain_mm", "Sim_cms", "Sim_Runoff_mm"]], on="Date", how="inner")
    comp["Year"] = comp["Date"].dt.year

    audit_rows = []
    for era, sub in [
        ("Reliable Baseline (2006–2019)", comp[(comp["Year"] >= 2006) & (comp["Year"] <= 2019)]),
        ("Post-2020 Anomaly Window (2020–2025)", comp[(comp["Year"] >= 2020) & (comp["Year"] <= 2025)]),
    ]:
        obs_q = sub["Discharge_cms"].dropna()
        sim_q = sub.loc[obs_q.index, "Sim_cms"]
        bias = (sim_q.mean() - obs_q.mean()) / obs_q.mean() * 100.0
        audit_rows.append({
            "Era": era,
            "N_Days": len(obs_q),
            "Mean_Rain_mm_yr": round(sub.groupby("Year")["Rain_mm"].sum().mean(), 1),
            "Obs_Mean_Q_cms": round(obs_q.mean(), 2),
            "Sim_Mean_Q_cms": round(sim_q.mean(), 2),
            "Obs_Max_Q_cms": round(obs_q.max(), 1),
            "Sim_Max_Q_cms": round(sim_q.max(), 1),
            "Sim_vs_Obs_Bias_pct": round(bias, 1),
        })
    audit_df = pd.DataFrame(audit_rows)
    print("\n=== Post-2020 Tuichang Regime-Shift Audit ===")
    print(audit_df.to_string(index=False))

    # Plot Figure 12: Century Reconstruction + Post-2020 Regime Shift Audit
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9.5))

    # Panel A: 1903–2025 Simulated Annual Runoff & Sen's Slope
    ax1.bar(ann["Year"], ann["Annual_Runoff_mm"], color="#5dade2", alpha=0.65, label="Simulated Annual Runoff (mm)")
    _, _, dec_r, yr_r, int_r = mann_kendall_sen(ann["Annual_Runoff_mm"].values)
    x_idx = np.arange(len(ann))
    ax1.plot(
        ann["Year"],
        int_r + yr_r * x_idx,
        color="#c0392b",
        linewidth=2.2,
        linestyle="--",
        label=f"Theil–Sen Trend ({dec_r:+.1f} mm/decade)",
    )
    ax1.set_title("(a) 1903–2025 Reconstructed Annual Runoff Depth — Mizoram Basin (1,489.38 km²)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Runoff Depth (mm/yr)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=9)

    # Panel B: 2005–2025 Monthly Observed vs. Physically Simulated Discharge
    comp_m = comp.set_index("Date")[["Discharge_cms", "Sim_cms"]].resample("ME").mean()
    ax2.plot(comp_m.index, comp_m["Discharge_cms"], color="black", linewidth=1.4, label="Observed India-WRIS (Tuichang)")
    ax2.plot(comp_m.index, comp_m["Sim_cms"], color="#1f77b4", linestyle="--", linewidth=1.4, label="Physically Simulated (HEC-HMS SMA)")
    ax2.axvspan(pd.to_datetime("2020-01-01"), pd.to_datetime("2025-12-31"), color="#f5b7b1", alpha=0.30, label="Post-2020 Gauge Regime Shift")
    ax2.set_title("(b) 2005–2025 Monthly Discharge & Post-2020 Observation Regime-Shift Audit", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Monthly Mean Discharge (m³/s)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=9)

    plt.suptitle("Stage 3 Century-Scale Hydrological Reconstruction & Observation Audit (1901–2025)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(PLOT_FILE, dpi=300)
    print(f"\nSaved Stage 3 figure      -> {PLOT_FILE}")

    # Export Multi-Sheet Excel Deliverable
    params_df = pd.DataFrame([
        {"Stage": "Stage 1 (Event)", "Parameter": "Curve Number (CN)", "Value": 50.31, "Unit": "-"},
        {"Stage": "Stage 1 (Event)", "Parameter": "SCS Unit Hydrograph Lag", "Value": 1254.5, "Unit": "min"},
        {"Stage": "Stage 1 (Event)", "Parameter": "Baseflow Recession Factor (k)", "Value": 0.923, "Unit": "-"},
        {"Stage": "Chu-Steinman Transfer", "Parameter": "Potential Max Retention S = 25400/CN - 254", "Value": 250.9, "Unit": "mm"},
        {"Stage": "Stage 2 (Continuous SMA)", "Parameter": "Crop Coefficient (Kc)", "Value": 0.757, "Unit": "-"},
        {"Stage": "Stage 2 (Continuous SMA)", "Parameter": "Soil Max Infiltration", "Value": 10.41, "Unit": "mm/hr"},
        {"Stage": "Stage 2 (Continuous SMA)", "Parameter": "Soil Storage Capacity", "Value": 249.6, "Unit": "mm"},
        {"Stage": "Stage 2 (Continuous SMA)", "Parameter": "Soil Tension Capacity", "Value": 235.7, "Unit": "mm"},
        {"Stage": "Stage 2 (Continuous SMA)", "Parameter": "Soil Max Percolation", "Value": 1.86, "Unit": "mm/hr"},
        {"Stage": "Stage 2 (Continuous SMA)", "Parameter": "GW-1 Max Percolation", "Value": 1.42, "Unit": "mm/hr"},
        {"Stage": "Stage 2 (Continuous SMA)", "Parameter": "GW-2 Deep Percolation", "Value": 1.28, "Unit": "mm/hr"},
        {"Stage": "Stage 2 (Continuous SMA)", "Parameter": "GW-1 Routing Coefficient", "Value": 155.6, "Unit": "hr"},
        {"Stage": "Stage 2 (Continuous SMA)", "Parameter": "GW-2 Routing Coefficient", "Value": 420.0, "Unit": "hr"},
    ])

    s1_df = pd.read_csv(STAGE1_CSV) if os.path.exists(STAGE1_CSV) else pd.DataFrame()
    s2_df = pd.read_csv(STAGE2_CSV) if os.path.exists(STAGE2_CSV) else pd.DataFrame()

    with pd.ExcelWriter(EXCEL_OUT, engine="openpyxl") as writer:
        params_df.to_excel(writer, sheet_name="Model_Parameters", index=False)
        if not s1_df.empty:
            s1_df.to_excel(writer, sheet_name="Stage1_Events", index=False)
        if not s2_df.empty:
            s2_df.to_excel(writer, sheet_name="Stage2_Continuous", index=False)
        trend_df.to_excel(writer, sheet_name="Century_Trends_1903_2025", index=False)
        audit_df.to_excel(writer, sheet_name="Regime_Audit_2005_2025", index=False)
        ann.to_excel(writer, sheet_name="Annual_Runoff_1903_2025", index=False)

    print(f"Saved Excel deliverable   -> {EXCEL_OUT}")


if __name__ == "__main__":
    main()