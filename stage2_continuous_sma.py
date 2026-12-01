import os
import re
import subprocess
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib.pyplot as plt

PROJECT_DIR = r"D:\Mizoram\Mizoram_Basin"
BASIN_FILE = os.path.join(PROJECT_DIR, "Mizoram_Catchment.basin")
CONTROL_FILE = os.path.join(PROJECT_DIR, "Control_2024.control")
DSS_OUT = os.path.join(PROJECT_DIR, "Run_2024.dss")
HMS_CMD = r"C:\Program Files\HEC\HEC-HMS\4.13\HEC-HMS.cmd"
JYTHON_SCRIPT = os.path.join(PROJECT_DIR, "run_continuous.script")
SIM_CSV = os.path.join(PROJECT_DIR, "continuous_sim_out.csv")

OBS_CSV = r"D:\Mizoram\tuichang_observed_daily_2005_2025.csv"
RAIN_CSV = r"D:\Mizoram\mizoram_daily_rainfall_1901_2025.csv"
RESULTS_CSV = r"D:\Mizoram\stage2_continuous_results.csv"
DAILY_OUT_CSV = r"D:\Mizoram\stage2_daily_sim_obs_2006_2014.csv"
PLOT_FILE = r"D:\Mizoram\Figure_11_Stage2_Continuous_SMA.png"

obs_all = pd.read_csv(OBS_CSV, parse_dates=["Date"])
rain_all = pd.read_csv(RAIN_CSV)
rain_all.columns = ["Date", "Rain_mm"]
rain_all["Date"] = pd.to_datetime(rain_all["Date"])


def set_continuous_control():
    """Sets Control_2024.control to 2005–2014 (2005 warm-up, 2006–2011 calib, 2012–2014 valid)."""
    with open(CONTROL_FILE, "r") as f:
        txt = f.read()

    txt = re.sub(r"Start Date:.*", "Start Date: 31 December 2004", txt)
    txt = re.sub(r"End Date:.*", "End Date: 31 December 2014", txt)
    with open(CONTROL_FILE, "w") as f:
        f.write(txt)


def set_sma_params(crop_coeff, max_infil, soil_stor, tension_frac, soil_perc, gw1_perc, gw2_perc, gw1_k, gw2_k):
    """Updates Canopy, SMA Loss, and Linear Reservoir Baseflow parameters in Mizoram_Catchment.basin."""
    with open(BASIN_FILE, "r") as f:
        txt = f.read()

    tension_stor = tension_frac * soil_stor

    txt = re.sub(r"Allow Simultaneous Precip Et:\s*\w+", "Allow Simultaneous Precip Et: Yes", txt)
    txt = re.sub(r"Crop Coefficient:\s*[\d.]+", f"Crop Coefficient: {crop_coeff:.3f}", txt)
    txt = re.sub(r"Soil Maximum Infiltration:\s*[\d.]+", f"Soil Maximum Infiltration: {max_infil:.2f}", txt)
    txt = re.sub(r"Soil Storage Capacity:\s*[\d.]+", f"Soil Storage Capacity: {soil_stor:.1f}", txt)
    txt = re.sub(r"Soil Tension Capacity:\s*[\d.]+", f"Soil Tension Capacity: {tension_stor:.1f}", txt)
    txt = re.sub(r"Soil Maximum Percolation:\s*[\d.]+", f"Soil Maximum Percolation: {soil_perc:.2f}", txt)
    txt = re.sub(r"Groundwater 1 Routing Coefficient:\s*[\d.]+", f"Groundwater 1 Routing Coefficient: {gw1_k:.1f}", txt)
    txt = re.sub(r"Groundwater 1 Maximum Percolation:\s*[\d.]+", f"Groundwater 1 Maximum Percolation: {gw1_perc:.2f}", txt)
    txt = re.sub(r"Groundwater 2 Routing Coefficient:\s*[\d.]+", f"Groundwater 2 Routing Coefficient: {gw2_k:.1f}", txt)
    txt = re.sub(r"Groundwater 2 Maximum Percolation:\s*[\d.]+", f"Groundwater 2 Maximum Percolation: {gw2_perc:.2f}", txt)
    txt = re.sub(r"GW-1 Routing Coefficient:\s*[\d.]+", f"GW-1 Routing Coefficient: {gw1_k:.1f}", txt)
    txt = re.sub(r"GW-2 Routing Coefficient:\s*[\d.]+", f"GW-2 Routing Coefficient: {gw2_k:.1f}", txt)

    with open(BASIN_FILE, "w") as f:
        f.write(txt)


def run_hms_continuous():
    """Executes HEC-HMS headlessly for 2005–2014 and returns simulated daily discharge DataFrame."""
    if os.path.exists(DSS_OUT):
        os.remove(DSS_OUT)
    if os.path.exists(SIM_CSV):
        os.remove(SIM_CSV)

    jython = f"""from hms.model.JythonHms import *
from hec.heclib.dss import HecDss
from hec.heclib.util import HecTime
import csv

OpenProject("Mizoram_Basin", r"{PROJECT_DIR}")
Compute("Run_2024")

dss = HecDss.open(r"{DSS_OUT}")
all_paths = dss.getCatalogedPathnames()
flow_paths = [
    p for p in all_paths
    if "MIZORAM_SUBBASIN" in p.upper() and len(p.split("/")) > 3 and p.split("/")[3].upper() == "FLOW"
]
ts = dss.get(flow_paths[0], True)
ht = HecTime()

with open(r"{SIM_CSV}", "wb") as f:
    w = csv.writer(f)
    w.writerow(["Date", "Sim_cms"])
    for t, v in zip(ts.times, ts.values):
        ht.set(t)
        w.writerow([ht.dateAndTime(4), v])

dss.done()
Exit(0)
"""
    with open(JYTHON_SCRIPT, "w") as f:
        f.write(jython)

    subprocess.run(
        [HMS_CMD, "-script", JYTHON_SCRIPT],
        cwd=os.path.dirname(HMS_CMD),
        capture_output=True,
        text=True,
    )
    df = pd.read_csv(SIM_CSV)
    df["Date"] = pd.to_datetime(df["Date"].str.split(",").str[0], format="%d%b%Y")
    return df


def compute_metrics(obs, sim):
    """Computes EF (NSE), NOF, and Percent Bias (PBIAS)."""
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    ef = 1.0 - np.sum((obs - sim) ** 2) / np.sum((obs - np.mean(obs)) ** 2)
    nof = np.sqrt(np.mean((obs - sim) ** 2)) / np.mean(obs)
    pbias = np.sum(sim - obs) / np.sum(obs) * 100.0
    return ef, nof, pbias


def evaluate_simulation(sim_df):
    merged = pd.merge(obs_all, sim_df, on="Date", how="inner")
    merged = pd.merge(merged, rain_all, on="Date", how="left")

    calib = merged[(merged["Date"] >= "2006-01-01") & (merged["Date"] <= "2011-12-31")].copy()
    valid = merged[(merged["Date"] >= "2012-01-01") & (merged["Date"] <= "2014-12-31")].copy()

    calib_m = calib.set_index("Date")[["Discharge_cms", "Sim_cms"]].resample("ME").mean().dropna()
    valid_m = valid.set_index("Date")[["Discharge_cms", "Sim_cms"]].resample("ME").mean().dropna()

    return merged, calib, valid, calib_m, valid_m


def objective(params):
    crop_coeff, max_infil, soil_stor, tension_frac, soil_perc, gw1_perc, gw2_perc, gw1_k, gw2_k = params

    if not (
        0.75 <= crop_coeff <= 1.50
        and 3.0 <= max_infil <= 45.0
        and 120.0 <= soil_stor <= 500.0
        and 0.50 <= tension_frac <= 0.95
        and 0.3 <= soil_perc <= 12.0
        and 0.2 <= gw1_perc <= 8.0
        and 0.0 <= gw2_perc <= 3.5
        and 36.0 <= gw1_k <= 300.0
        and 180.0 <= gw2_k <= 900.0
    ):
        return 1e6

    set_sma_params(crop_coeff, max_infil, soil_stor, tension_frac, soil_perc, gw1_perc, gw2_perc, gw1_k, gw2_k)
    sim_df = run_hms_continuous()
    _, calib, _, calib_m, _ = evaluate_simulation(sim_df)

    ef_d, _, pbias = compute_metrics(calib["Discharge_cms"], calib["Sim_cms"])
    ef_m, _, _ = compute_metrics(calib_m["Discharge_cms"], calib_m["Sim_cms"])

    score = 0.55 * ef_d + 0.45 * ef_m - 0.01 * abs(pbias)
    print(
        f"  Trial: Kc={crop_coeff:.2f}, Soil={soil_stor:.0f} (Tens={tension_frac*soil_stor:.0f}), "
        f"Perc={soil_perc:.2f}, GW2p={gw2_perc:.2f}, GW1k={gw1_k:.0f}, GW2k={gw2_k:.0f} | "
        f"EF_d={ef_d:.3f}, EF_m={ef_m:.3f}, PBIAS={pbias:+.1f}%"
    )
    return -score


def main():
    set_continuous_control()
    print("Running Refined Stage 2 Continuous SMA Calibration (Water-Balance + Timing Closure)...")

    x0 = [1.15, 10.0, 220.0, 0.80, 1.8, 1.5, 1.2, 160.0, 420.0]
    res = minimize(
        objective,
        x0=x0,
        method="Nelder-Mead",
        options={"maxiter": 45, "xatol": 0.5, "fatol": 0.005},
    )

    best_kc, best_infil, best_soil, best_tfrac, best_sperc, best_g1perc, best_g2perc, best_g1k, best_g2k = res.x
    print("\n=== Stage 2 Optimal Continuous SMA Parameters ===")
    print(f"Crop Coefficient (Kc):          {best_kc:.3f}")
    print(f"Soil Max Infiltration (mm/hr):  {best_infil:.2f}")
    print(f"Soil Storage Capacity (mm):     {best_soil:.1f} (Tension: {best_tfrac * best_soil:.1f} mm)")
    print(f"Soil Max Percolation (mm/hr):   {best_sperc:.2f}")
    print(f"GW-1 Max Percolation (mm/hr):   {best_g1perc:.2f}")
    print(f"GW-2 Deep Percolation (mm/hr):  {best_g2perc:.2f}")
    print(f"GW-1 Routing Coeff (hr):        {best_g1k:.1f}")
    print(f"GW-2 Routing Coeff (hr):        {best_g2k:.1f}")

    set_sma_params(best_kc, best_infil, best_soil, best_tfrac, best_sperc, best_g1perc, best_g2perc, best_g1k, best_g2k)
    sim_df = run_hms_continuous()
    merged, calib, valid, calib_m, valid_m = evaluate_simulation(sim_df)

    full_06_14 = merged[(merged["Date"] >= "2006-01-01") & (merged["Date"] <= "2014-12-31")].copy()
    full_06_14.to_csv(DAILY_OUT_CSV, index=False)

    summary_rows = []
    for label, d_df, m_df in [
        ("Calibration (2006–2011)", calib, calib_m),
        ("Validation (2012–2014)", valid, valid_m),
    ]:
        ef_d, nof_d, pbias_d = compute_metrics(d_df["Discharge_cms"], d_df["Sim_cms"])
        ef_m, nof_m, _ = compute_metrics(m_df["Discharge_cms"], m_df["Sim_cms"])
        summary_rows.append({
            "Period": label,
            "Obs_Mean_cms": round(d_df["Discharge_cms"].mean(), 2),
            "Sim_Mean_cms": round(d_df["Sim_cms"].mean(), 2),
            "PBIAS_pct": round(pbias_d, 1),
            "EF_Daily": round(ef_d, 3),
            "NOF_Daily": round(nof_d, 3),
            "EF_Monthly": round(ef_m, 3),
            "NOF_Monthly": round(nof_m, 3),
        })

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(RESULTS_CSV, index=False)
    print("\n=== Stage 2 Continuous SMA Performance Summary ===")
    print(sum_df.to_string(index=False))

    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1.0])

    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(full_06_14["Date"], full_06_14["Discharge_cms"], color="black", linewidth=0.9, alpha=0.85, label="Observed (Tuichang)")
    ax1.plot(full_06_14["Date"], full_06_14["Sim_cms"], color="#1f77b4", linewidth=0.9, alpha=0.85, label="Simulated (HEC-HMS SMA)")
    ax1.axvline(pd.to_datetime("2012-01-01"), color="#d95f02", linestyle="--", linewidth=1.6, label="Calib / Valid Split (2012)")
    ax1.set_title(
        f"(a) Daily Continuous Discharge (2006–2014) | Calib EF={summary_rows[0]['EF_Daily']:.3f}, Valid EF={summary_rows[1]['EF_Daily']:.3f}",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_ylabel("Discharge (m³/s)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=9)

    ax2 = fig.add_subplot(gs[1, 0])
    monthly_all = full_06_14.set_index("Date")[["Discharge_cms", "Sim_cms"]].resample("ME").mean().dropna()
    ax2.plot(monthly_all.index, monthly_all["Discharge_cms"], color="black", linewidth=1.5, label="Observed Monthly")
    ax2.plot(monthly_all.index, monthly_all["Sim_cms"], color="#1f77b4", linestyle="--", linewidth=1.5, label="Simulated Monthly")
    ax2.axvline(pd.to_datetime("2012-01-01"), color="#d95f02", linestyle="--", linewidth=1.4)
    ax2.set_title(
        f"(b) Monthly Mean Discharge | Calib EF={summary_rows[0]['EF_Monthly']:.3f}, Valid EF={summary_rows[1]['EF_Monthly']:.3f}",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_ylabel("Monthly Mean Q (m³/s)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=9)

    ax3 = fig.add_subplot(gs[1, 1])
    obs_sorted = np.sort(full_06_14["Discharge_cms"].dropna())[::-1]
    sim_sorted = np.sort(full_06_14["Sim_cms"].dropna())[::-1]
    exc_obs = np.arange(1, len(obs_sorted) + 1) / (len(obs_sorted) + 1) * 100.0
    exc_sim = np.arange(1, len(sim_sorted) + 1) / (len(sim_sorted) + 1) * 100.0
    ax3.semilogy(exc_obs, obs_sorted, color="black", linewidth=1.6, label="Observed FDC")
    ax3.semilogy(exc_sim, sim_sorted, color="#1f77b4", linestyle="--", linewidth=1.6, label="Simulated FDC")
    ax3.set_title("(c) Flow Duration Curve (2006–2014)", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Exceedance Probability (%)")
    ax3.set_ylabel("Discharge (m³/s, log scale)")
    ax3.grid(True, which="both", linestyle="--", alpha=0.35)
    ax3.legend(loc="upper right", fontsize=9)

    plt.suptitle("Stage 2 Continuous Soil Moisture Accounting (SMA) Modeling — Mizoram Basin", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(PLOT_FILE, dpi=300)
    print(f"\nSaved Stage 2 figure       -> {PLOT_FILE}")
    print(f"Saved Stage 2 summary      -> {RESULTS_CSV}")
    print(f"Saved Stage 2 daily series -> {DAILY_OUT_CSV}")


if __name__ == "__main__":
    main()