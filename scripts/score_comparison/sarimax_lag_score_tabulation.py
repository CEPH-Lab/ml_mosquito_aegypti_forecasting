import os
import glob
import itertools
import pandas as pd

# --- PATH SETUP ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROCESSED_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "..", "data", "processed"))
LAG_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "..", "data", "processed", "sarimax_lags"))
OUTPUT_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "..", "data", "scores", "sarimax_lags"))

os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Load all SARIMAX lag CSVs
lag_files = glob.glob(os.path.join(LAG_DIR, "sarimax_t*_p*_*_forecast_scored.csv"))
if not lag_files:
    raise FileNotFoundError(f"No SARIMAX lag files found in {LAG_DIR}")

df = pd.concat([pd.read_csv(f) for f in lag_files], ignore_index=True)
df['location'] = df['location'].str.strip().str.lower()
df = df[df['species'].str.lower() == 'aegypti']

locations = ['keywest', 'la', 'maricopa', 'miami']
df = df[df['location'].isin(locations)]

# 2. Aggregate mean scores per lag model / location / horizon
agg = (
    df.groupby(['model', 'location', 'forecast_horizon'])[['sMAPE', 'WIS', 'cov_95']]
    .mean()
    .reset_index()
)
agg['cov_95'] = agg['cov_95'] * 100

# 3. Calculate rWIS against NAIVE from all_models_master.csv (for consistency with main tables)
naive_files = [
    os.path.join(PROCESSED_DIR, f"naive_{loc}_aegypti_forecast_scored.csv")
    for loc in locations
]
existing_naive_files = [f for f in naive_files if os.path.exists(f)]
missing_naive_files = [os.path.basename(f) for f in naive_files if not os.path.exists(f)]

if missing_naive_files:
    print(f"Warning: Missing NAIVE file(s): {missing_naive_files}")

if existing_naive_files:
    naive_df = pd.concat(
        [
            pd.read_csv(f, usecols=['location', 'species', 'forecast_horizon', 'WIS'])
            for f in existing_naive_files
        ],
        ignore_index=True,
    )
    naive_df['location'] = naive_df['location'].astype(str).str.strip().str.lower()
    naive_df['species'] = naive_df['species'].astype(str).str.strip().str.lower()
    naive_df = naive_df[
        (naive_df['species'] == 'aegypti') &
        (naive_df['location'].isin(locations))
    ]
    naive_wis = (
        naive_df.groupby(['location', 'forecast_horizon'])['WIS']
        .mean()
        .reset_index()
        .rename(columns={'WIS': 'naive_WIS'})
    )
    agg = agg.merge(naive_wis, on=['location', 'forecast_horizon'], how='left')
    agg['rWIS'] = agg['WIS'] / agg['naive_WIS']
else:
    print("Warning: No NAIVE files found in data/processed/. Calculating rWIS relative to SARIMAX_T0_P0 instead.")
    base_wis = (
        agg[agg['model'] == 'SARIMAX_T0_P0'][['location', 'forecast_horizon', 'WIS']]
        .rename(columns={'WIS': 'base_WIS'})
    )
    agg = agg.merge(base_wis, on=['location', 'forecast_horizon'], how='left')
    agg['rWIS'] = agg['WIS'] / agg['base_WIS']

# 4. Define clean row ordering: T0_P0 through T3_P3
model_order = [f"SARIMAX_T{t}_P{p}" for t, p in itertools.product([0, 1, 2, 3], repeat=2)]

# 5. Build and export comparison tables per location
for loc in locations:
    loc_df = agg[agg['location'] == loc].copy()
    if loc_df.empty:
        continue

    pivoted = loc_df.pivot(index='model', columns='forecast_horizon', values=['sMAPE', 'WIS', 'rWIS', 'cov_95'])

    # Group by metric, then horizon
    horizons = sorted(loc_df['forecast_horizon'].unique())
    pivoted = pivoted.reindex(
        columns=pd.MultiIndex.from_product([['sMAPE', 'WIS', 'rWIS', 'cov_95'], horizons])
    )

    # Rename cov_95 label
    pivoted.columns = pd.MultiIndex.from_tuples(
        [('Coverage 95%' if metric == 'cov_95' else metric, h)
         for metric, h in pivoted.columns]
    )

    pivoted = pivoted.round(3)

    # Reorder rows by model_order
    pivoted = pivoted.reindex([m for m in model_order if m in pivoted.index])
    pivoted.index.name = 'Model'
    pivoted = pivoted.reset_index()

    output_file = os.path.join(OUTPUT_DIR, f"{loc}_aegypti_sarimax_lags_comparison.csv")
    pivoted.to_csv(output_file, index=False)

    # Quick terminal summary: best lag by overall mean WIS across all 4 horizons
    best_model = loc_df.groupby('model')['WIS'].mean().idxmin()
    best_wis = loc_df.groupby('model')['WIS'].mean().min()
    print(f"Generated Table: {loc}_aegypti_sarimax_lags_comparison.csv | Best overall WIS: {best_model} ({best_wis:.3f})")

print(f"\nAll SARIMAX lag tables saved to: {OUTPUT_DIR}")