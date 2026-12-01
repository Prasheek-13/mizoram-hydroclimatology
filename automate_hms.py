import os
import re
import subprocess

# 1. Paths
PROJECT_DIR = r"D:\Mizoram\Mizoram_Basin"
BASIN_FILE = os.path.join(PROJECT_DIR, "Mizoram_Catchment.basin")
HMS_CMD = r"C:\Program Files\HEC\HEC-HMS\4.13\HEC-HMS.cmd"
JYTHON_SCRIPT = os.path.join(PROJECT_DIR, "run_hms.script")
OUTPUT_CSV = r"D:\Mizoram\simulated_discharge_2024.csv"


def update_basin_parameters(curve_number, lag_time):
    """Automatically edits Curve Number and Lag Time in the .basin file."""
    with open(BASIN_FILE, "r") as f:
        content = f.read()

    content = re.sub(r"Curve Number:\s*[\d.]+", f"Curve Number: {curve_number}", content)
    content = re.sub(r"Lag:\s*[\d.]+", f"Lag: {lag_time}", content)

    with open(BASIN_FILE, "w") as f:
        f.write(content)
    print(f"Updated Mizoram_Catchment.basin -> CN={curve_number}, Lag={lag_time} min")


def run_hec_hms(run_name="Run_2024"):
    """Runs HEC-HMS headlessly and exports subbasin outflow from DSS to CSV."""
    dss_file = os.path.join(PROJECT_DIR, f"{run_name}.dss")
    jython_code = f"""from hms.model.JythonHms import *
from hec.heclib.dss import HecDss
from hec.heclib.util import HecTime
import csv

OpenProject("Mizoram_Basin", r"{PROJECT_DIR}")
Compute("{run_name}")

dss = HecDss.open(r"{dss_file}")
all_paths = dss.getCatalogedPathnames()
flow_paths = [p for p in all_paths if "MIZORAM_SUBBASIN" in p.upper() and "/FLOW/" in p.upper()]

if flow_paths:
    print("Matched DSS path:", flow_paths[0])
    ts = dss.get(flow_paths[0], True)
    ht = HecTime()
    with open(r"{OUTPUT_CSV}", "wb") as f:
        writer = csv.writer(f)
        writer.writerow(["Date", "Discharge_cms"])
        for t, v in zip(ts.times, ts.values):
            ht.set(t)
            writer.writerow([ht.dateAndTime(4), v])
else:
    print("No matching FLOW path found. Available paths:")
    for p in all_paths[:20]:
        print("  ", p)

dss.done()
Exit(0)
"""
    with open(JYTHON_SCRIPT, "w") as f:
        f.write(jython_code)

    print(f"Running HEC-HMS simulation '{run_name}' and exporting CSV...")
    result = subprocess.run(
        [HMS_CMD, "-script", JYTHON_SCRIPT],
        cwd=os.path.dirname(HMS_CMD),
        capture_output=True,
        text=True,
    )

    if os.path.exists(OUTPUT_CSV):
        print(f"Done! Discharge exported to {OUTPUT_CSV}")
    else:
        print("CSV not created. HEC-HMS output:")
        for line in result.stdout.splitlines():
            if "path" in line.lower() or "/" in line:
                print(line)
        if result.stderr:
            print("Errors:\n", result.stderr)


if __name__ == "__main__":
    update_basin_parameters(curve_number=65, lag_time=720)
    run_hec_hms("Run_2024")