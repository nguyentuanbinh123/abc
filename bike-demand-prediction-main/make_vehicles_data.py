import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

raw_path = "data/raw/hour.csv"
out_path = "data/raw/vehicles_hour.csv"

df = pd.read_csv(raw_path)

# Cấu hình hệ số giả lập theo từng loại xe (chỉ dùng để test pipeline)
vehicle_profiles = {
    
    "bike":    {"base": 1.00, "peak_hr": 1.15, "rain_mult": 0.70},
    "scooter": {"base": 1.20, "peak_hr": 1.30, "rain_mult": 0.85},
    "car":     {"base": 0.90, "peak_hr": 1.10, "rain_mult": 1.05},

}

is_peak = df["hr"].isin([7, 8, 9, 17, 18, 19]).astype(float)
is_rain = (df["weathersit"] >= 3).astype(float)

parts = []
for vtype, cfg in vehicle_profiles.items():
    temp_df = df.copy()
    mult = (
        cfg["base"]
        * np.where(is_peak == 1, cfg["peak_hr"], 1.0)
        * np.where(is_rain == 1, cfg["rain_mult"], 1.0)
        * rng.normal(1.0, 0.08, size=len(temp_df))
    )
    mult = np.clip(mult, 0.1, None)

    for col in ["casual", "registered", "cnt"]:
        if col in temp_df.columns:
            temp_df[col] = np.round(temp_df[col] * mult).astype(int)

    # Nếu có cột cnt nhưng thiếu casual/registered thì vẫn giữ nguyên cnt đã nhân
    if "casual" in temp_df.columns and "registered" in temp_df.columns and "cnt" in temp_df.columns:
        temp_df["cnt"] = temp_df["casual"] + temp_df["registered"]

    temp_df["vehicle_type"] = vtype
    parts.append(temp_df)

out_df = pd.concat(parts, ignore_index=True)

# Sắp xếp đúng thứ tự để tránh trộn dòng khi làm lag/rolling ở bước sau
sort_cols = ["vehicle_type"]
if "dteday" in out_df.columns:
    sort_cols.append("dteday")
if "hr" in out_df.columns:
    sort_cols.append("hr")

out_df = out_df.sort_values(sort_cols).reset_index(drop=True)
out_df.to_csv(out_path, index=False)

print("Saved:", out_path, out_df.shape)
print(out_df["vehicle_type"].value_counts())