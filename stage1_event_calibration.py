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
JYTHON_SCRIPT = os.path.join(PROJECT_DIR, "run_event.script")
SIM_CSV = os.path.join(PROJECT_DIR, "event_sim_out.csv")
OBS_CSV = r"D:\Mizoram\tuichang_observed_daily_2005_2025.csv"
RAIN_CSV = r"D:\Mizoram\mizoram_daily_rainfall_1901_2025.csv"
RESULTS_CSV = r"D:\Mizoram\stage1_event_results.csv"
PLOT_FILE = r"D:\Mizoram\Figure_10_Stage1_Event_Calibration.png"

EVENTS = [
    {"name": "Calib 1 (2006)", "role": "Calibration", "start": "2006-05-27", "end": "2006-06-10"},
    {"name": "Calib 2 (2008)", "role": "Calibration", "start": "2008-07-30", "end": "2008-08-13"},
    {"name": "Verif 1 (2010)", "role": "Verification", "start": "2010-07-11", "end": "2010-07-25"},
    {"name": "Verif 2 (2019)", "role": "Verification", "start": "2019-07-07", "end": "2019-07-21"},
]

obs_all = pd.read_csv(OBS_CSV, parse_dates=["Date"])
rain_all = pd.read_csv(RAIN_CSV)
rain_all.columns = ["Date", "Rain_mm"]
rain_all["Date"] = pd.to_datetime(rain_all["Date"])


def set_control_dates(start_str, end_str):
    """Updates Control_2024.control to the event window (starts 1 day prior at 24:00)."""
    start_dt = pd.to_datetime(start_str) - pd.Timedelta(days=1)
    end_dt = pd.to_datetime(end_str)
    s_txt = start_dt.strftime("%d %B %Y").lstrip("0")
    e_txt = end_dt.strftime("%d %B %Y").lstrip("0")

    with open(CONTROL_FILE, "r") as f:
        txt = f.read()

    txt = re.sub(r"Start Date:.*", f"Start Date: {s_txt}", txt)
    txt = re.sub(r"End Date:.*", f"End Date: {e_txt}", txt)
    with open(CONTROL_FILE, "w") as f:
        f.write(txt)


def set_basin_params(cn, lag, rec_factor, init_q):
    """Updates SCS-CN, Lag, and Exponential Recession Baseflow in Mizoram_Catchment.basin."""
    with open(BASIN_FILE, "r") as f:
        txt = f.read()

    txt = re.sub(r"Curve Number:\s*[\d.]+", f"Curve Number: {cn:.2f}", txt)
    txt = re.sub(r"Lag:\s*[\d.]+", f"Lag: {lag:.1f}", txt)

    baseflow_block = (
        f"     Baseflow: Recession\n"
        f"     Recession Factor: {rec_factor:.3f}\n"
        f"     Initial Baseflow: {init_q:.2f}\n"
        f"     Threshold Flow to Peak Ratio: 0.15"
    )
    txt = re.sub(
        r"     Baseflow:.*?(?=\nEnd:)",
        baseflow_block,
        txt,
        flags=re.DOTALL,
    )
    with open(BASIN_FILE, "w") as f:
        f.write(txt)


def run_hms_event():
    """Executes HEC-HMS headlessly and returns simulated daily discharge DataFrame."""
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
flow_paths = [p for p in all_paths if "MIZORAM_SUBBASIN" in p.upper() and "/FLOW/" in p.upper()]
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
    """Computes Chu & Steinman (2009) EF (NSE) and NOF, plus Peak Error (%)."""
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    ef = 1.0 - np.sum((obs - sim) ** 2) / np.sum((obs - np.mean(obs)) ** 2)
    nof = np.sqrt(np.mean((obs - sim) ** 2)) / np.mean(obs)
    peak_err_pct = (np.max(sim) - np.max(obs)) / np.max(obs) * 100.0
    return ef, nof, peak_err_pct


def simulate_event(ev, cn, lag, rec_factor):
    ev_obs = obs_all[(obs_all["Date"] >= ev["start"]) & (obs_all["Date"] <= ev["end"])].copy()
    init_q = float(ev_obs["Discharge_cms"].iloc[0])
    set_control_dates(ev["start"], ev["end"])
    set_basin_params(cn, lag, rec_factor, init_q)
    sim_df = run_hms_event()
    merged = pd.merge(ev_obs, sim_df, on="Date", how="inner")
    merged = pd.merge(merged, rain_all, on="Date", how="left")
    return merged


def objective(params):
    cn, lag, rec = params
    if not (40.0 <= cn <= 95.0 and 120.0 <= lag <= 2500.0 and 0.50 <= rec <= 0.98):
        return 1e6

    efs = []
    for ev in EVENTS[:2]:
        m = simulate_event(ev, cn, lag, rec)
        ef, _, _ = compute_metrics(m["Discharge_cms"], m["Sim_cms"])
        efs.append(ef)

    mean_ef = np.mean(efs)
    print(f"  Trial: CN={cn:.2f}, Lag={lag:.0f} min, Rec={rec:.3f} | Calib Mean EF={mean_ef:.4f} ({efs[0]:.3f}, {efs[1]:.3f})")
    return -mean_ef


def main():
    print("Starting Stage 1 Joint Event Calibration (2006 & 2008 storms)...")
    res = minimize(
        objective,
        x0=[72.0, 900.0, 0.85],
        method="Nelder-Mead",
        options={"maxiter": 25, "xatol": 0.5, "fatol": 0.005},
    )

    best_cn, best_lag, best_rec = res.x
    print(f"\n=== Stage 1 Optimal Event Parameters ===")
    print(f"Curve Number (CN):     {best_cn:.2f}")
    print(f"Lag Time (min):        {best_lag:.1f}")
    print(f"Recession Factor (k):  {best_rec:.3f}")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    summary = []

    for ax, ev in zip(axes.flat, EVENTS):
        m = simulate_event(ev, best_cn, best_lag, best_rec)
        ef, nof, pk_err = compute_metrics(m["Discharge_cms"], m["Sim_cms"])

        summary.append({
            "Event": ev["name"],
            "Role": ev["role"],
            "Window": f"{ev['start']} to {ev['end']}",
            "Obs_Peak_cms": round(m["Discharge_cms"].max(), 1),
            "Sim_Peak_cms": round(m["Sim_cms"].max(), 1),
            "Peak_Err_pct": round(pk_err, 1),
            "EF_NSE": round(ef, 3),
            "NOF": round(nof, 3),
        })

        ax.plot(m["Date"], m["Discharge_cms"], color="black", linewidth=1.8, label="Observed")
        ax.plot(m["Date"], m["Sim_cms"], color="#1f77b4", linestyle="--", linewidth=1.6, label="Simulated")
        ax.set_title(f"{ev['name']} | EF = {ef:.3f}, NOF = {nof:.3f}", fontsize=11, fontweight="bold")
        ax.set_ylabel("Discharge (m³/s)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.tick_params(axis="x", rotation=30)

        ax2 = ax.twinx()
        ax2.bar(m["Date"], m["Rain_mm"], color="#5dade2", alpha=0.35, width=0.6)
        ax2.invert_yaxis()
        ax2.set_ylim(m["Rain_mm"].max() * 3.5, 0)
        ax2.set_ylabel("Rain (mm)", color="#2e86c1")
        ax.legend(loc="upper right", fontsize=9)

    sum_df = pd.DataFrame(summary)
    sum_df.to_csv(RESULTS_CSV, index=False)
    print("\n=== Stage 1 Event Calibration & Verification Summary ===")
    print(sum_df.to_string(index=False))

    plt.suptitle(
        f"Stage 1 Event Modeling (SCS-CN={best_cn:.1f}, Lag={best_lag:.0f} min, Rec={best_rec:.2f})",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(PLOT_FILE, dpi=300)
    print(f"\nSaved Stage 1 hydrographs -> {PLOT_FILE}")
    print(f"Saved Stage 1 metrics     -> {RESULTS_CSV}")


if __name__ == "__main__":
    main()