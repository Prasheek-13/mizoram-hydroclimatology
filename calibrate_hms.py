import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from automate_hms import update_basin_parameters, run_hec_hms, OUTPUT_CSV

OBSERVED_CSV = r"D:\Mizoram\observed_discharge_2024.csv"
PLOT_FILE = r"D:\Mizoram\Figure_9_Calibrated_Hydrograph.png"

# Parameter bounds: CN in [35, 95], Lag Time in [60, 2000] min
CN_BOUNDS = (35.0, 95.0)
LAG_BOUNDS = (60.0, 2000.0)


def load_simulated(csv_path):
    df = pd.read_csv(csv_path)
    df["Date"] = pd.to_datetime(df["Date"].str.split(",").str[0], format="%d%b%Y")
    return df.rename(columns={"Discharge_cms": "Sim_cms"})


def load_observed(csv_path):
    """Expects a CSV with two columns: Date (YYYY-MM-DD) and Discharge_cms."""
    df = pd.read_csv(csv_path)
    df.columns = ["Date", "Obs_cms"]
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def compute_metrics(obs, sim):
    """Returns NSE, KGE, and RMSE."""
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)

    # Nash-Sutcliffe Efficiency (1.0 = perfect)
    nse = 1.0 - np.sum((obs - sim) ** 2) / np.sum((obs - np.mean(obs)) ** 2)

    # Kling-Gupta Efficiency (1.0 = perfect)
    r = np.corrcoef(obs, sim)[0, 1]
    alpha = np.std(sim) / np.std(obs)
    beta = np.mean(sim) / np.mean(obs)
    kge = 1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)

    rmse = np.sqrt(np.mean((obs - sim) ** 2))
    return nse, kge, rmse


def objective(params, obs_df):
    cn, lag = params
    if not (CN_BOUNDS[0] <= cn <= CN_BOUNDS[1] and LAG_BOUNDS[0] <= lag <= LAG_BOUNDS[1]):
        return 1e6  # Penalty for out-of-bounds parameters

    update_basin_parameters(curve_number=round(cn, 2), lag_time=round(lag, 1))
    run_hec_hms("Run_2024")

    sim_df = load_simulated(OUTPUT_CSV)
    merged = pd.merge(obs_df, sim_df, on="Date", how="inner").dropna()

    nse, kge, rmse = compute_metrics(merged["Obs_cms"], merged["Sim_cms"])
    print(f"  -> CN={cn:.2f}, Lag={lag:.1f} min | NSE={nse:.4f}, KGE={kge:.4f}, RMSE={rmse:.2f} cms")
    return -nse  # Minimize -NSE to maximize NSE


def main():
    if not os.path.exists(OBSERVED_CSV):
        print(f"Waiting for observed data: {OBSERVED_CSV} not found.")
        print("Once your professor sends the streamflow data, save it with columns: Date,Discharge_cms")
        return

    obs_df = load_observed(OBSERVED_CSV)
    initial_guess = [70.0, 600.0]

    print("Starting automated HEC-HMS calibration (maximizing NSE)...")
    res = minimize(
        objective,
        x0=initial_guess,
        args=(obs_df,),
        method="Nelder-Mead",
        options={"maxiter": 25, "xatol": 0.5, "fatol": 0.005},
    )

    best_cn, best_lag = round(res.x[0], 2), round(res.x[1], 1)
    print(f"\n=== Calibration Complete ===")
    print(f"Optimal Curve Number: {best_cn}")
    print(f"Optimal Lag Time:     {best_lag} min")

    # Run once more with optimal parameters and plot Observed vs Simulated
    update_basin_parameters(curve_number=best_cn, lag_time=best_lag)
    run_hec_hms("Run_2024")
    sim_df = load_simulated(OUTPUT_CSV)
    merged = pd.merge(obs_df, sim_df, on="Date", how="inner").dropna()
    nse, kge, rmse = compute_metrics(merged["Obs_cms"], merged["Sim_cms"])

    plt.figure(figsize=(12, 6))
    plt.plot(merged["Date"], merged["Obs_cms"], label="Observed Discharge", color="black", linewidth=1.6)
    plt.plot(merged["Date"], merged["Sim_cms"], label=f"Simulated (CN={best_cn}, Lag={best_lag} min)", color="#1f77b4", linestyle="--", linewidth=1.4)
    plt.title(f"Mizoram Basin Calibration (2024) | NSE = {nse:.3f}, KGE = {kge:.3f}, RMSE = {rmse:.1f} m³/s", fontsize=12, fontweight="bold")
    plt.xlabel("Date (2024)")
    plt.ylabel("Discharge (m³/s)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_FILE, dpi=300)
    print(f"Saved calibrated hydrograph to {PLOT_FILE}")


if __name__ == "__main__":
    main()