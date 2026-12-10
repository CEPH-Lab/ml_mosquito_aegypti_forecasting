import sys
import os
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
from statsmodels.tsa.seasonal import seasonal_decompose
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ============================================
# PATH SETUP
# ============================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BASE_DIR)

RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
PLOTS_DIR = os.path.join(BASE_DIR, "visualization", "sdm_diagnostics")
os.makedirs(PLOTS_DIR, exist_ok=True)

# ============================================
# CONFIG
# ============================================
SPECIES = ["Aegypti"]

LOCATION_CONFIG = {
    "KeyWest":  {"s": 52, "valid_weeks": None},
    "LA":       {"s": 33, "valid_weeks": list(range(17, 50))},
    "Maricopa": {"s": 35, "valid_weeks": list(range(17, 52))},
    "Miami":    {"s": 52, "valid_weeks": None},
}

# ============================================
# MAIN
# ============================================
print("\n=== Analyzing Log-Transformed SDM (Classical Additive) Error Distributions ===")

for location, config in LOCATION_CONFIG.items():
    s = config["s"]
    valid_weeks = config["valid_weeks"]

    for species in SPECIES:
        print(f"\n Analyzing Multi-Year Error Distribution for {location} - {species} | s={s}")

        abund_fp = os.path.join(RAW_DATA_DIR, location, f"{location}.{species}.csv")

        if not os.path.exists(abund_fp):
            print(f" Missing file {abund_fp}, skipping.")
            continue

        # 1. Data prep matching your SDM script
        abund_df = pd.read_csv(abund_fp)
        if not {"date", "mosq_per_trap_night"}.issubset(abund_df.columns):
            print(f" Missing required columns in {abund_fp}, skipping.")
            continue

        abund_df["date"] = pd.to_datetime(abund_df["date"])
        abund_df = abund_df.sort_values("date").set_index("date")
        abund_df.index = abund_df.index.to_period("W-SUN").end_time.normalize()

        full_index = pd.date_range(start=abund_df.index.min(), end=abund_df.index.max(), freq="W-SUN")
        full_df = abund_df.reindex(full_index)

        # Filter out winter weeks FIRST (LA & Maricopa)
        if valid_weeks is not None:
            weeks_idx = full_df.index.isocalendar().week
            full_df = full_df[weeks_idx.isin(valid_weeks)]

        # Linear interpolation strictly within each ISO year
        iso_years = full_df.index.isocalendar().year
        full_df["mosq_per_trap_night"] = (
            full_df.groupby(iso_years)["mosq_per_trap_night"]
            .transform(lambda x: x.interpolate(method="linear"))
        )

        # Apply log1p transform on full series
        raw_train_y = full_df["mosq_per_trap_night"].dropna()
        train_y_use = np.log1p(raw_train_y)

        if len(train_y_use) < 2 * s:
            print(f" Not enough data for 2 seasons in {location}-{species} (Need {2*s}, found {len(train_y_use)} weeks).")
            continue

        # 2. Run Classical Additive Decomposition on log1p scale
        print(f" Running Log-SDM (seasonal_decompose, s={s}) on whole time period ({len(train_y_use)} weeks)...")
        try:
            decomp = seasonal_decompose(
                train_y_use,
                model="additive",
                period=s,
                two_sided=False,
                extrapolate_trend="freq"
            )
        except ValueError as e:
            print(f" Decomposition failed: {e}")
            continue

        # 3. Extract residuals (skip first seasonal cycle where trailing MA is extrapolated)
        post_burn = pd.DataFrame({
            "resid": decomp.resid.iloc[s:],
            "season": decomp.seasonal.iloc[s:]
        }).dropna()

        residuals = post_burn["resid"]
        high_resid = post_burn.loc[post_burn["season"] >= 0, "resid"]
        low_resid = post_burn.loc[post_burn["season"] < 0, "resid"]

        print(f"\n--- Log-Scale Residual (Error) Stats for {location} (s={s}) ---")
        print(f"Mean Error:          {residuals.mean():.4f}")
        print(f"Overall Std Dev:     {residuals.std():.4f}")
        print(f"High-Activity Sigma: {high_resid.std():.4f} (n={len(high_resid)})")
        print(f"Low-Activity Sigma:  {low_resid.std():.4f} (n={len(low_resid)})")
        print(f"Min Error:           {residuals.min():.4f}")
        print(f"Max Error:           {residuals.max():.4f}")

        # 4. Create 2x2 diagnostic plots
        # Reindex to continuous weekly dates ONLY for the time-series plot so winter gaps break cleanly
        full_plot_idx = pd.date_range(start=residuals.index.min(), end=residuals.index.max(), freq="W-SUN")
        residuals_plot = residuals.reindex(full_plot_idx)

        # Strip pandas types completely before plotting
        x_dates = residuals_plot.index.to_pydatetime()
        y_plot = residuals_plot.to_numpy(dtype=float)
        resid_vals = residuals.dropna().to_numpy(dtype=float)

        fig, axes = plt.subplots(2, 2, figsize=(14, 9))

        # Plot 1: Residuals Over Time
        axes[0, 0].plot(x_dates, y_plot)
        axes[0, 0].axhline(0, color="black", linestyle="--", alpha=0.5)
        axes[0, 0].set_title("Residuals Over Time")
        axes[0, 0].set_ylabel("Residual")
        axes[0, 0].xaxis.set_major_locator(mdates.YearLocator())
        axes[0, 0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        axes[0, 0].tick_params(axis="x", rotation=0)

        # Plot 2: Histogram + Estimated Density
        axes[0, 1].hist(resid_vals, bins=30, density=True, alpha=0.6, color="skyblue", edgecolor="black")

        kde = sm.nonparametric.KDEUnivariate(resid_vals)
        kde.fit()
        axes[0, 1].plot(kde.support, kde.density, color="red", label="KDE")

        x_vals = np.linspace(resid_vals.min(), resid_vals.max(), 100)
        axes[0, 1].plot(
            x_vals,
            stats.norm.pdf(x_vals, loc=resid_vals.mean(), scale=resid_vals.std()),
            color="green", linestyle="--", label="Normal"
        )
        axes[0, 1].legend()
        axes[0, 1].set_title("Histogram plus Estimated Density")

        # Plot 3: Normal Q-Q
        sm.qqplot(resid_vals, line="s", ax=axes[1, 0])
        axes[1, 0].set_title("Normal Q-Q")

        # Plot 4: Correlogram (ACF)
        max_lags = min(len(resid_vals) // 2 - 1, 10)
        sm.graphics.tsa.plot_acf(resid_vals, ax=axes[1, 1], lags=max_lags)
        axes[1, 1].set_title("Correlogram (ACF)")

        # fig.suptitle(
        #     f"Log-SDM (Classical Additive, s={s}) Residual Diagnostics ({len(train_y_use)} weeks) - {location} {species}",
        #     fontsize=15
        # )

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])

        plot_path = os.path.join(PLOTS_DIR, f"sdm_error_dist_{location}_{species}.png")
        plt.savefig(plot_path, bbox_inches="tight")
        plt.close(fig)
        print(f" Saved diagnostic plot to {plot_path}")

print("\n=== Finished Analysis ===")