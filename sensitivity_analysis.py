import pandas as pd
import matplotlib.pyplot as plt
from automate_hms import update_basin_parameters, run_hec_hms, OUTPUT_CSV

# Parameters to test (keeping Lag Time fixed at 600 min)
CN_VALUES = [55, 65, 75, 85]
FIXED_LAG = 600
RESULTS_CSV = r"D:\Mizoram\cn_sensitivity_summary.csv"
PLOT_FILE = r"D:\Mizoram\Figure_8_CN_Sensitivity.png"


def load_discharge(csv_path):
    """Reads HEC-HMS exported CSV and parses 'DDMonYYYY, 24:00' dates cleanly."""
    df = pd.read_csv(csv_path)
    # Strip ', 24:00' so pandas parses daily dates without 24-hour errors
    df["Date"] = pd.to_datetime(df["Date"].str.split(",").str[0], format="%d%b%Y")
    return df


def main():
    hydrographs = {}
    summary_rows = []

    for cn in CN_VALUES:
        print(f"\n--- Running Sensitivity Test: CN = {cn}, Lag = {FIXED_LAG} min ---")
        update_basin_parameters(curve_number=cn, lag_time=FIXED_LAG)
        run_hec_hms("Run_2024")

        df = load_discharge(OUTPUT_CSV)
        hydrographs[cn] = df

        peak_idx = df["Discharge_cms"].idxmax()
        peak_flow = df.loc[peak_idx, "Discharge_cms"]
        peak_date = df.loc[peak_idx, "Date"].strftime("%Y-%m-%d")
        mean_flow = df["Discharge_cms"].mean()
        # Total annual runoff volume in Million Cubic Meters (MCM)
        total_vol_mcm = (df["Discharge_cms"].sum() * 86400) / 1e6

        summary_rows.append({
            "Curve_Number": cn,
            "Lag_Time_min": FIXED_LAG,
            "Peak_Discharge_cms": round(peak_flow, 2),
            "Peak_Date": peak_date,
            "Mean_Discharge_cms": round(mean_flow, 2),
            "Total_Volume_MCM": round(total_vol_mcm, 2),
        })

    # 1. Save and print summary table
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(RESULTS_CSV, index=False)
    print("\n=== Curve Number Sensitivity Summary (2024) ===")
    print(summary_df.to_string(index=False))

    # 2. Plot all hydrographs on one figure
    plt.figure(figsize=(12, 6))
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]

    for cn, color in zip(CN_VALUES, colors):
        df = hydrographs[cn]
        peak = df["Discharge_cms"].max()
        plt.plot(
            df["Date"],
            df["Discharge_cms"],
            label=f"CN = {cn} (Peak: {peak:.1f} m³/s)",
            color=color,
            linewidth=1.4,
            alpha=0.9,
        )

    plt.title("Mizoram Basin (1,489.38 km²) — 2024 Curve Number Sensitivity Analysis", fontsize=13, fontweight="bold")
    plt.xlabel("Date (2024)", fontsize=11)
    plt.ylabel("Simulated Discharge (m³/s)", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(title="SCS Curve Number (Lag = 600 min)", frameon=True)
    plt.tight_layout()
    plt.savefig(PLOT_FILE, dpi=300)
    print(f"\nSaved plot to {PLOT_FILE}")
    print(f"Saved summary table to {RESULTS_CSV}")

    # 3. Reset basin file back to baseline (CN=70, Lag=600)
    update_basin_parameters(curve_number=70, lag_time=600)


if __name__ == "__main__":
    main()