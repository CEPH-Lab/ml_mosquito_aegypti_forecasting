import os
import numpy as np
import pandas as pd

# --- PATH SETUP ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MASTER_CSV = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "..", "data", "processed", "all_models_master.csv"))
OUTPUT_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "..", "data", "scores", "wis_components"))
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- YOUR EXACT QUANTILE GRID (101 quantiles: 50 intervals + median) ---
CDC_QUANTILES_SEQ = np.round(
    np.insert(np.arange(0.01, 1.00, 0.01), (2, -2), [0.025, 0.975]),
    6
)
LOWER_QUANTILES = CDC_QUANTILES_SEQ[CDC_QUANTILES_SEQ < 0.5]

def qcol(q: float) -> str:
    return f"q{q:.3f}"

def compute_scoringutils_wis_components(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes WIS, Dispersion, Overprediction, and Underprediction across all
    101 quantiles, matching R's scoringutils::wis(weigh=TRUE, count_median_twice=FALSE).
    """
    y = df["observed_abund"].to_numpy(dtype=float)
    median = df[qcol(0.5)].to_numpy(dtype=float)

    K = len(LOWER_QUANTILES)   # 50 symmetric intervals
    denom = np.sum(LOWER_QUANTILES) + 0.5

    # Median contribution (weight = 0.5; dispersion of median is 0)
    dispersion = np.zeros_like(y, dtype=float)
    overprediction = 1 * np.maximum(median - y, 0.0)
    underprediction = 1 * np.maximum(y - median, 0.0)

    # Interval contributions across all 50 symmetric pairs
    for q_low in LOWER_QUANTILES:
        q_high = round(1.0 - q_low, 6)
        alpha = 2.0 * q_low

        low = df[qcol(q_low)].to_numpy(dtype=float)
        high = df[qcol(q_high)].to_numpy(dtype=float)

        dispersion += (alpha / 2.0) * (high - low)
        overprediction += np.maximum(low - y, 0.0)
        underprediction += np.maximum(y - high, 0.0)

    # Normalize by (K + 1/2)
    dispersion /= denom
    overprediction /= denom
    underprediction /= denom
    wis = dispersion + overprediction + underprediction

    out = df.copy()
    out["WIS_su"] = wis
    out["Dispersion"] = dispersion
    out["Overprediction"] = overprediction
    out["Underprediction"] = underprediction
    return out


# --- LOAD & FILTER ---
df = pd.read_csv(MASTER_CSV)
df["location"] = df["location"].str.strip().str.lower()
df = df[df["species"].str.lower() == "aegypti"]

locations = ["keywest", "la", "maricopa", "miami"]
df = df[df["location"].isin(locations)].copy()

# --- COMPUTE WIS COMPONENTS ---
df = compute_scoringutils_wis_components(df)

# --- AGGREGATE ---
metrics = ["WIS_su", "Dispersion", "Overprediction", "Underprediction"]
agg = (
    df.groupby(["model", "location", "forecast_horizon"])[metrics]
    .mean()
    .reset_index()
)

model_order = [
    "NAIVE", "Seasonal_Naive",
    "SDM1", "SDM2", "SDM3", "SDM4",
    "SARIMAX", "UCM", "ENSEMBLE"
]

# --- BUILD TABLES ---
for loc in locations:
    loc_df = agg[agg["location"] == loc].copy()
    if loc_df.empty:
        continue

    pivoted = loc_df.pivot(index="model", columns="forecast_horizon", values=metrics)

    horizons = sorted(loc_df["forecast_horizon"].unique())
    pivoted = pivoted.reindex(
        columns=pd.MultiIndex.from_product([metrics, horizons])
    )

    pivoted.columns = pd.MultiIndex.from_tuples(
        [("WIS" if m == "WIS_su" else m, h) for m, h in pivoted.columns]
    )

    pivoted = pivoted.round(3)
    pivoted = pivoted.reindex([m for m in model_order if m in pivoted.index])
    pivoted.index.name = "Model"
    pivoted = pivoted.reset_index()

    output_file = os.path.join(OUTPUT_DIR, f"{loc}_aegypti_wis_components.csv")
    pivoted.to_csv(output_file, index=False)
    print(f"Generated WIS Components Table: {output_file}")

print("\nAll WIS component tables generated.")