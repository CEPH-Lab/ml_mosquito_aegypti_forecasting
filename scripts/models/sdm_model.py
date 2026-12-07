import sys
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose

# ============================================
# PATH SETUP
# ============================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BASE_DIR)

# Import the scoring logic
from utils.scoring_logic import CDC_QUANTILES_SEQ, calculate_row_metrics

RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data", "processed", "sdm_models")
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

# ============================================
# CONFIGURATION
# ============================================
np.random.seed(100)

SPECIES = ["Aegypti"]

LOCATION_CONFIG = {
    "KeyWest":  {"s": 52, "valid_weeks": None},
    "LA":       {"s": 33, "valid_weeks": list(range(17, 50))},  # Weeks 17 to 49
    "Maricopa": {"s": 35, "valid_weeks": list(range(17, 52))}, # Weeks 17 to 51
    "Miami":    {"s": 52, "valid_weeks": None},
}

# --------------------------------------------
# USER PARAMETERS
# --------------------------------------------
MIN_YEARS_TRAIN = 2          # Start forecasting after 2 years of history
FORECAST_HORIZONS = [1, 2, 3, 4]
ROLLING_N = 4                # Average of past 'n' weeks
NUM_SIMULATIONS = 1000       # Number of Monte Carlo trajectories

def qcol(q: float) -> str:
    return f"q{q:.3f}"

# ============================================
# FORECASTING FUNCTION
# ============================================
def forecast_at_origin(training_df, future_dates, s, location, species):

    # Safety check: Need at least 2 full cycles (104 weeks) + a buffer
    if len(training_df) < (2 * s):
        return []

    y_log = np.log1p(training_df['mosq_per_trap_night'].dropna())

    # 2. Running decomposition
    try:
        decomp = seasonal_decompose(
            y_log,
            model = 'additive',
            period = s,
            two_sided = False, 
            extrapolate_trend = 'freq'
        )
    except ValueError:
        return []

    # 3. Looking up seasonality
    training_df['seasonal_comp'] = decomp.seasonal
    training_df['week_of_year'] = training_df.index.isocalendar().week.astype(int)
    
    seasonal_map = training_df.groupby('week_of_year')['seasonal_comp'].mean().to_dict()

    # 3.1 Building noise distribution
    residuals = decomp.resid
    seasonals = decomp.seasonal
    noise_df = pd.DataFrame({'resid': residuals, 'season': seasonals}).dropna()
    
    high_resid = noise_df.loc[noise_df['season'] >= 0, 'resid']
    low_resid = noise_df.loc[noise_df['season'] < 0, 'resid']
    
    global_sigma = noise_df['resid'].std(ddof=1) if len(noise_df) > 1 else 0
    sigma_high = high_resid.std(ddof=1) if len(high_resid) > 10 else global_sigma
    sigma_low = low_resid.std(ddof=1) if len(low_resid) > 10 else global_sigma

    # 4. Calculating latest start point
    last_n_values = y_log.iloc[-ROLLING_N:]
    if len(last_n_values) < ROLLING_N:
        return [] 

    current_level_t = last_n_values.mean()

    # Current seasonality
    origin_date = training_df.index[-1]
    week_t = int(origin_date.isocalendar().week)
    if week_t not in seasonal_map:
        week_t = list(seasonal_map.keys())[0] 
    seasonality_t = seasonal_map[week_t]

    rows = []

    # 5. Creating linked trajectories
    def get_season(wk: int) -> float:
        if wk in seasonal_map:
            return float(seasonal_map[wk])
        return float(seasonal_map.get(1, 0.0))

    S0 = get_season(int(origin_date.isocalendar().week))
    S_future = [get_season(int(d.isocalendar().week)) for d in future_dates]

    S_all = [S0] + S_future
    delta_S = [S_all[i] - S_all[i-1] for i in range(1, len(S_all))] 

    sigma_star = sigma_high if S_future[0] >= 0 else sigma_low
    sigmas = [sigma_star] * len(FORECAST_HORIZONS)

    regime_star = "High_activity" if S_future[0] >= 0 else "Low_activity"
    regimes = [regime_star] * len(FORECAST_HORIZONS)    

    trajectories = np.zeros((NUM_SIMULATIONS, len(FORECAST_HORIZONS)), dtype=float)
    y_prev = np.full(NUM_SIMULATIONS, current_level_t, dtype=float)

    for step_idx in range(len(FORECAST_HORIZONS)):
        eps = np.random.normal(loc=0.0, scale=sigmas[step_idx], size=NUM_SIMULATIONS)
        y_new = y_prev + delta_S[step_idx] + eps
        y_new = np.maximum(0.0, y_new) 
        trajectories[:, step_idx] = y_new
        y_prev = y_new 

    # Summarize per horizon
    for step_idx, h in enumerate(FORECAST_HORIZONS):
        forecast_date = future_dates[step_idx]
        sims_h = np.maximum(0.0, np.expm1(trajectories[:, step_idx]))

        qvals = np.quantile(sims_h, CDC_QUANTILES_SEQ)
        q_out = {qcol(q): float(v) for q, v in zip(CDC_QUANTILES_SEQ, qvals)}

        forecast_med = q_out[qcol(0.5)]

        observed = np.nan
        if forecast_date in df.index:
            observed = df.loc[forecast_date, "mosq_per_trap_night"]

        # Output structure
        rows.append({
            "model": f"SDM{ROLLING_N}",
            "location": location,
            "species": species,
            "training_date": origin_date.date(),
            "forecast_date": forecast_date.date(),
            "forecast_horizon": h,
            "forecasted_abund": forecast_med,
            "observed_abund": observed,
            "lower.80": q_out[qcol(0.10)],
            "upper.80": q_out[qcol(0.90)],
            "lower.95": q_out[qcol(0.025)],
            "upper.95": q_out[qcol(0.975)],
            "lower.iqr": q_out[qcol(0.25)],
            "upper.iqr": q_out[qcol(0.75)],
            **q_out,
            "current_level_used": current_level_t,
            "seasonality_t": S0,
            "seasonality_t_plus_i": S_future[step_idx],
            "regime": regimes[step_idx],
            "sigma_used": sigmas[step_idx],
        })

    return rows

# ============================================
# MAIN LOOP
# ============================================
for location, config in LOCATION_CONFIG.items():
    for species in SPECIES:
        print(f"\n-> Dynamic Rolling Forecast (n={ROLLING_N}) for {location} - {species}")

        # Reads directly from the raw data
        in_fp = os.path.join(RAW_DATA_DIR, location, f"{location}.{species}.csv")

        if not os.path.exists(in_fp):
            print(f"  Missing file {in_fp}, skipping.")
            continue

        df = pd.read_csv(in_fp)
        if not {"date", "mosq_per_trap_night"}.issubset(df.columns):
            continue

        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").set_index("date")
        df.index = df.index.to_period("W-SUN").end_time.normalize()

        # Expand to full calendar
        full_index = pd.date_range(start=df.index.min(), end=df.index.max(), freq="W-SUN")
        df = df.reindex(full_index)
        
        # Filter out the winter weeks
        valid_weeks = config["valid_weeks"]
        if valid_weeks is not None:
            weeks_idx = df.index.isocalendar().week
            df = df[weeks_idx.isin(valid_weeks)]

        iso_years = df.index.isocalendar().year
        df['mosq_per_trap_night'] = (
            df.groupby(iso_years)['mosq_per_trap_night']
            .transform(lambda x: x.interpolate(method='linear'))
        )

        # Determine dynamic training size
        s = config["s"]
        initial_train_rows = MIN_YEARS_TRAIN * s

        if len(df) < initial_train_rows + max(FORECAST_HORIZONS):
            print("  Not enough data history.")
            continue

        all_forecast_rows = []

        
        for i in range(initial_train_rows, len(df) - max(FORECAST_HORIZONS) + 1):
            
            training_df = df.iloc[:i].copy()
            future_df = df.iloc[i : i + max(FORECAST_HORIZONS)]
            future_dates = future_df.index.tolist()

            rows = forecast_at_origin(
                training_df=training_df, 
                future_dates=future_dates, 
                s=s, 
                location=location, 
                species=species
            )
            
            # Attach truth data after forecast is generated
            for row in rows:
                f_date = pd.to_datetime(row["forecast_date"])
                if f_date in df.index:
                    row["observed_abund"] = df.loc[f_date, "mosq_per_trap_night"]
                    
            all_forecast_rows.extend(rows)

        print(f"  Done. Generated {len(all_forecast_rows)} forecasts.")

        if all_forecast_rows:
            forecast_df = pd.DataFrame(all_forecast_rows)
            
            # Scoring the rows using the function
            print("  Calculating WIS and Coverage metrics...")
            scored_df = calculate_row_metrics(forecast_df)
            
            out_fp = os.path.join(
                PROCESSED_DATA_DIR,
                f"sdm{ROLLING_N}_{location.lower()}_{species.lower()}_forecast_scored.csv"
            )
            scored_df.to_csv(out_fp, index=False)
            print(f"  Saved scored file: {out_fp}")