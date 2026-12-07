from pathlib import Path
import pandas as pd

# --- AUTO-LOCATE PROJECT ROOT (works at any subfolder depth & in Jupyter/VS Code) ---
try:
    START_DIR = Path(__file__).resolve().parent
except NameError:
    START_DIR = Path.cwd()

def find_project_root(start: Path) -> Path:
    for candidate in [start, *start.parents]:
        if (candidate / "data" / "processed").is_dir():
            return candidate
    raise FileNotFoundError(f"Could not find 'data/processed' above {start}")

PROJECT_ROOT = find_project_root(START_DIR)
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
LAG_DIR = PROCESSED_DIR / "sdm_models"
OUTPUT_DIR = PROJECT_ROOT / "data" / "scores" / "sdm_best"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"Using processed dir: {LAG_DIR}")

# 1. Load all sdm1...sdm4 CSVs directly from data/processed
lag_files = sorted(LAG_DIR.glob("sdm*.csv"))
if not lag_files:
    raise FileNotFoundError(f"No sdm*.csv files found in {LAG_DIR}")

print(f"Found {len(lag_files)} SDM files.")
df = pd.concat([pd.read_csv(f) for f in lag_files], ignore_index=True)

# Sanity-check required columns
required_cols = {'model', 'location', 'species', 'forecast_horizon', 'sMAPE', 'WIS', 'cov_95'}
missing = required_cols - set(df.columns)
if missing:
    raise KeyError(f"Missing columns {missing}. Actual columns: {list(df.columns)}")

df['model_norm'] = df['model'].astype(str).str.strip().str.upper()
df['location'] = df['location'].astype(str).str.strip().str.lower()
df['species'] = df['species'].astype(str).str.strip().str.lower()

locations = ['keywest', 'la', 'maricopa', 'miami']
df = df[(df['species'] == 'aegypti') & (df['location'].isin(locations))]

if df.empty:
    raise ValueError("DataFrame is empty after filtering for aegypti and target locations.")

# 2. Aggregate mean scores per SDM model / location / horizon
agg = (
    df.groupby(['model_norm', 'location', 'forecast_horizon'])[['sMAPE', 'WIS', 'cov_95']]
    .mean()
    .reset_index()
)
agg['cov_95'] = agg['cov_95'] * 100

# 3. Calculate rWIS against individual NAIVE files in data/processed/
naive_files = [
    PROCESSED_DIR / f"naive_{loc}_aegypti_forecast_scored.csv"
    for loc in locations
]
existing_naive_files = [f for f in naive_files if f.exists()]
missing_naive_files = [f.name for f in naive_files if not f.exists()]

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
    print("Warning: No NAIVE files found in data/processed/. Calculating rWIS relative to SDM2.")
    base_wis = (
        agg[agg['model_norm'] == 'SDM2'][['location', 'forecast_horizon', 'WIS']]
        .rename(columns={'WIS': 'base_WIS'})
    )
    agg = agg.merge(base_wis, on=['location', 'forecast_horizon'], how='left')
    agg['rWIS'] = agg['WIS'] / agg['base_WIS']

# 4. Clean display names & enforce n1 -> n4 row ordering
display_map = {f"SDM{n}": f"SDM{n}" for n in [1, 2, 3, 4]}
agg['Model'] = agg['model_norm'].map(display_map).fillna(agg['model_norm'])
model_order = [f"SDM{n}" for n in [1, 2, 3, 4]]

# 5. Build and export comparison tables per location
for loc in locations:
    loc_df = agg[agg['location'] == loc].copy()
    if loc_df.empty:
        print(f"Skipping {loc}: no rows found.")
        continue

    pivoted = loc_df.pivot(
        index='Model',
        columns='forecast_horizon',
        values=['sMAPE', 'WIS', 'rWIS', 'cov_95'],
    )

    horizons = sorted(loc_df['forecast_horizon'].unique())
    pivoted = pivoted.reindex(
        columns=pd.MultiIndex.from_product([['sMAPE', 'WIS', 'rWIS', 'cov_95'], horizons])
    )
    pivoted.columns = pd.MultiIndex.from_tuples(
        [('Coverage 95%' if metric == 'cov_95' else metric, h)
         for metric, h in pivoted.columns]
    )
    pivoted = pivoted.round(3)

    pivoted = pivoted.reindex([m for m in model_order if m in pivoted.index])
    pivoted.index.name = 'Model'
    pivoted = pivoted.reset_index()

    output_file = OUTPUT_DIR / f"{loc}_aegypti_sdm_comparison.csv"
    pivoted.to_csv(output_file, index=False)

    mean_wis = loc_df.groupby('Model')['WIS'].mean()
    best_model = mean_wis.idxmin()
    best_wis = mean_wis.min()
    print(f"Generated Table: {output_file.name} | Best overall WIS: {best_model} ({best_wis:.3f})")

print(f"\nAll SDM tables saved to: {OUTPUT_DIR}")
