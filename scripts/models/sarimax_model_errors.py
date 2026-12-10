import sys
import os
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
import warnings
from statsmodels.tools.sm_exceptions import ConvergenceWarning
warnings.simplefilter('ignore', ConvergenceWarning)
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ============================================
# PATH SETUP
# ============================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BASE_DIR)

RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
PLOTS_DIR = os.path.join(BASE_DIR, "visualization", "sarimax_diagnostics")
os.makedirs(PLOTS_DIR, exist_ok=True)

# ============================================
# CONFIG
# ============================================
SPECIES = ["Aegypti"]
ARIMA_ORDER = (1, 1, 2)

LOCATION_CONFIG = {
    "KeyWest":  {"s": 52, "valid_weeks": None},
    "LA":       {"s": 33, "valid_weeks": list(range(17, 50))},
    "Maricopa": {"s": 35, "valid_weeks": list(range(17, 52))},
    "Miami":    {"s": 52, "valid_weeks": None},
}

# ============================================
# MAIN
# ============================================
print(f"\n=== Analyzing ARIMA {ARIMA_ORDER} (Location-Specific Seasonality) Error Distributions ===")

for location, config in LOCATION_CONFIG.items():
    s = config["s"]
    valid_weeks = config["valid_weeks"]
    seasonal_order = (1, 0, 0, s)

    for species in SPECIES:
        print(f"\n Analyzing Multi-Year Error Distribution for {location} - {species} | Seasonal: {seasonal_order}")

        abund_fp   = os.path.join(RAW_DATA_DIR, location, f"{location}.{species}.csv")
        weather_fp = os.path.join(RAW_DATA_DIR, location, f"weekly_weather_{location}.csv")

        if not (os.path.exists(abund_fp) and os.path.exists(weather_fp)):
            print(f" Missing files for {location}-{species}, skipping.")
            continue

        # 1. Data Prep matching your SARIMAX script
        abund_df = pd.read_csv(abund_fp)
        weather_df = pd.read_csv(weather_fp)

        abund_df["date"] = pd.to_datetime(abund_df["date"])
        weather_df["week_end"] = pd.to_datetime(weather_df["week_end"])

        abund_df = abund_df.set_index("date")
        abund_df.index = abund_df.index.to_period("W-SUN").end_time.normalize()

        full_index = pd.date_range(start=abund_df.index.min(), end=abund_df.index.max(), freq="W-SUN")
        full_df = abund_df.reindex(full_index)

        # Filter out winter weeks FIRST (LA & Maricopa)
        if valid_weeks is not None:
            weeks_idx = full_df.index.isocalendar().week
            full_df = full_df[weeks_idx.isin(valid_weeks)]

        # Interpolate strictly within each ISO year / active season
        iso_years = full_df.index.isocalendar().year
        full_df["mosq_per_trap_night"] = (
            full_df.groupby(iso_years)["mosq_per_trap_night"]
            .transform(lambda x: x.interpolate(method="linear").bfill().ffill())
        )

        weather_actual = weather_df[
            ["week_end", "weekly_avg_temperature", "sum_precipitation", "avg_temp_5yr", "sum_precip_5yr"]
        ].rename(
            columns={"week_end": "date", "weekly_avg_temperature": "actual_temp", "sum_precipitation": "actual_precip"}
        ).set_index("date")
        weather_actual.index = weather_actual.index.to_period("W-SUN").end_time.normalize()

        full_df = full_df.merge(weather_actual, left_index=True, right_index=True, how="left")

        full_df["actual_temp"] = full_df["actual_temp"].fillna(full_df["avg_temp_5yr"])
        full_df["actual_precip"] = full_df["actual_precip"].fillna(full_df["sum_precip_5yr"])

        # Train on the whole data
        initial_train_end = full_df.index.max()
        train_slice = slice(None, initial_train_end)

        raw_train_y = full_df.loc[train_slice, "mosq_per_trap_night"]
        train_y = np.log1p(raw_train_y)
        train_exog = full_df.loc[train_slice, ["actual_temp", "actual_precip"]].dropna()

        train_common_idx = train_y.index.intersection(train_exog.index)
        train_y_use = train_y.loc[train_common_idx]
        train_exog_use = train_exog.loc[train_common_idx]

        if len(train_y_use) <= s:
            print(f" Not enough data for >1 season in {location}-{species} (Need >{s}, found {len(train_y_use)} weeks).")
            continue

        # 3. Fit the Model
        print(f" Fitting SARIMAX {ARIMA_ORDER}x{seasonal_order} on whole time period ({len(train_y_use)} weeks)...")
        model = sm.tsa.SARIMAX(
            train_y_use,
            exog=train_exog_use,
            order=ARIMA_ORDER,
            seasonal_order=seasonal_order
        )
        try:
            result = model.fit(maxiter=50, disp=False)
        except Exception as e:
            print(f" Failed to converge: {e}")
            continue

        # 4. Extract and Plot Residuals (skip the first seasonal cycle of length s)
        residuals = result.resid.iloc[s:]

        print(f"\n--- Residual (Error) Stats for {location} (s={s}) ---")
        print(f"Mean Error:      {residuals.mean():.4f}")
        print(f"Standard Dev:    {residuals.std():.4f}")
        print(f"Min Error:       {residuals.min():.4f}")
        print(f"Max Error:       {residuals.max():.4f}")

        # Reindex to continuous weekly dates ONLY for the time-series plot so winter gaps break cleanly
        full_plot_idx = pd.date_range(start=residuals.index.min(), end=residuals.index.max(), freq="W-SUN")
        residuals_plot = residuals.reindex(full_plot_idx)

        # Strip pandas types completely before plotting
        x_dates = residuals_plot.index.to_pydatetime()
        y_plot = residuals_plot.to_numpy(dtype=float)
        resid_vals = residuals.dropna().to_numpy(dtype=float)

        # Create a 2x2 grid for diagnostic plots
        fig, axes = plt.subplots(2, 2, figsize=(14, 9))

        # Plot 1: Residuals Over Time
        axes[0, 0].plot(x_dates, y_plot)
        axes[0, 0].axhline(0, color='black', linestyle='--', alpha=0.5)
        axes[0, 0].set_title("Residuals Over Time")
        axes[0, 0].set_ylabel("Residual")
        axes[0, 0].xaxis.set_major_locator(mdates.YearLocator())
        axes[0, 0].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        axes[0, 0].tick_params(axis='x', rotation=0)

        # Plot 2: Histogram + Estimated Density
        axes[0, 1].hist(resid_vals, bins=30, density=True, alpha=0.6, color='skyblue', edgecolor='black')

        kde = sm.nonparametric.KDEUnivariate(resid_vals)
        kde.fit()
        axes[0, 1].plot(kde.support, kde.density, color='red', label='KDE')

        x_vals = np.linspace(resid_vals.min(), resid_vals.max(), 100)
        axes[0, 1].plot(
            x_vals,
            stats.norm.pdf(x_vals, loc=resid_vals.mean(), scale=resid_vals.std()),
            color='green', linestyle='--', label='Normal'
        )
        axes[0, 1].legend()
        axes[0, 1].set_title("Histogram plus Estimated Density")

        # Plot 3: Normal Q-Q
        sm.qqplot(resid_vals, line='s', ax=axes[1, 0])
        axes[1, 0].set_title("Normal Q-Q")

        # Plot 4: Correlogram (ACF)
        max_lags = min(len(resid_vals) // 2 - 1, 10)
        sm.graphics.tsa.plot_acf(resid_vals, ax=axes[1, 1], lags=max_lags)
        axes[1, 1].set_title("Correlogram (ACF)")

        # fig.suptitle(
        #     f"SARIMAX {ARIMA_ORDER}x{seasonal_order} Residual Diagnostics ({len(train_y_use)} weeks) - {location} {species}",
        #     fontsize=15
        # )

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])

        plot_path = os.path.join(PLOTS_DIR, f"sarimax_error_dist_{location}_{species}.png")
        plt.savefig(plot_path, bbox_inches='tight')
        plt.close(fig)
        print(f" Saved diagnostic plot to {plot_path}")

print("\n=== Finished Analysis ===")
