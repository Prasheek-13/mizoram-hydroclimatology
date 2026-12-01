import os
import re
import subprocess
import pandas as pd

PROJECT_DIR = r"D:\Mizoram\Mizoram_Basin"
RAIN_CSV = r"D:\Mizoram\mizoram_daily_rainfall_1901_2025.csv"
TEMP_CSV = os.path.join(PROJECT_DIR, "rain_2005_2025_hms.csv")
DSS_FILE = os.path.join(PROJECT_DIR, "Mizoram_Basin.dss")
GAGE_FILE = os.path.join(PROJECT_DIR, "Mizoram_Basin.gage")
HMS_CMD = r"C:\Program Files\HEC\HEC-HMS\4.13\HEC-HMS.cmd"
JYTHON_SCRIPT = os.path.join(PROJECT_DIR, "write_rain_dss.script")

# 1. Extract 2005–2025 daily rainfall and format timestamps for HEC-HMS (DDMonYYYY 24:00)
df = pd.read_csv(RAIN_CSV)
df.columns = ["Date", "Rain_mm"]
df["Date"] = pd.to_datetime(df["Date"])
df = df[(df["Date"] >= "2005-01-01") & (df["Date"] <= "2025-12-31")].sort_values("Date")
df["HmsTime"] = df["Date"].dt.strftime("%d%b%Y 24:00")
df[["HmsTime", "Rain_mm"]].to_csv(TEMP_CSV, index=False)
print(f"Prepared {len(df)} days of rainfall ({df['Date'].min().date()} to {df['Date'].max().date()})")

# 2. Write Jython script to push time series into Mizoram_Basin.dss
jython_code = f"""from hms.model.JythonHms import *
from hec.heclib.dss import HecDss
from hec.io import TimeSeriesContainer
from hec.heclib.util import HecTime
import csv

times = []
values = []
ht = HecTime()

with open(r"{TEMP_CSV}", "r") as f:
    reader = csv.reader(f)
    next(reader)  # skip header
    for row in reader:
        ht.set(row[0])
        times.append(ht.value())
        values.append(float(row[1]))

tsc = TimeSeriesContainer()
tsc.fullName = "//IMD_Rain/PRECIP-INC/01JAN2005/1DAY/GAGE/"
tsc.units = "MM"
tsc.type = "PER-CUM"
tsc.interval = 1440
tsc.times = times
tsc.values = values
tsc.numberValues = len(values)
tsc.startTime = times[0]
tsc.endTime = times[-1]

dss = HecDss.open(r"{DSS_FILE}")
dss.put(tsc)
dss.done()
print("SUCCESS: Wrote", len(values), "daily rainfall records to DSS.")
Exit(0)
"""

with open(JYTHON_SCRIPT, "w") as f:
    f.write(jython_code)

print("Writing 2005–2025 rainfall into Mizoram_Basin.dss...")
res = subprocess.run(
    [HMS_CMD, "-script", JYTHON_SCRIPT],
    cwd=os.path.dirname(HMS_CMD),
    capture_output=True,
    text=True,
)

for line in res.stdout.splitlines():
    if "SUCCESS" in line or "Error" in line or "Exception" in line:
        print(line)
if res.stderr:
    print("Stderr:\n", res.stderr)

# 3. Update Mizoram_Basin.gage date window to 2005–2025
with open(GAGE_FILE, "r") as f:
    gage_txt = f.read()

gage_txt = re.sub(r"Start Time:.*", "Start Time: 1 January 2005, 00:00", gage_txt)
gage_txt = re.sub(r"End Time:.*", "End Time: 31 December 2025, 00:00", gage_txt)

with open(GAGE_FILE, "w") as f:
    f.write(gage_txt)

print("Updated Mizoram_Basin.gage window -> 1 January 2005 to 31 December 2025")