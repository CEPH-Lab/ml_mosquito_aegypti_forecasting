import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LAG_DIR = os.path.join(BASE_DIR, "data", "processed", "sdm_models")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")

# Set the winning (temp_lag, precip_lag) for each location based on your terminal output
BEST_ROLLING_N = {
    "keywest":  (3),
    "la":       (2),
    "maricopa": (1),
    "miami":    (2),
}

for loc, n in BEST_ROLLING_N.items():
    src_fp = os.path.join(LAG_DIR, f"sdm{n}_{loc}_aegypti_forecast_scored.csv")
    dst_fp = os.path.join(PROCESSED_DIR, f"sdm_{loc}_aegypti_forecast_scored.csv")

    if not os.path.exists(src_fp):
        print(f"Missing file: {src_fp}")
        continue

    df = pd.read_csv(src_fp)

    # Standardize model name and schema to match what the ensemble script expects
    df["model"] = "SDM"
    df["model_n"] = f"SDM{n}"  # preserves lag info for reference
    
    df.to_csv(dst_fp, index=False)
    print(f"Promoted {loc.upper()} (N{n}) -> {dst_fp}")