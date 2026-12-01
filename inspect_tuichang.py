import pandas as pd

FILE_PATH = r"D:\Mizoram\River Water Discharge_Tuichang.xlsx"

xl = pd.ExcelFile(FILE_PATH)
print("Sheet names:", xl.sheet_names)

for sheet in xl.sheet_names:
    print(f"\n================ Sheet: {sheet} ================")
    df = xl.parse(sheet)
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    print("\nFirst 10 rows:")
    print(df.head(10).to_string())
    print("\nLast 5 rows:")
    print(df.tail(5).to_string())
    print("\nMissing values per column:")
    print(df.isna().sum())