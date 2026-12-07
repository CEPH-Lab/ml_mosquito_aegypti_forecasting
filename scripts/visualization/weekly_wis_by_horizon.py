import os
import sys
import warnings
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use('cairo')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

warnings.simplefilter(action='ignore', category=FutureWarning)

# ---------------------------------------------------------
# GLOBAL FONT SETTINGS (Myriad Pro)
# ---------------------------------------------------------
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Myriad Pro', 'Arial', 'DejaVu Sans']

# --- 1. REPOSITORY PATH SETUP ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BASE_DIR)

MASTER_FILE = os.path.join(BASE_DIR, 'data', 'processed', 'all_models_master.csv')
BASE_OUTPUT = os.path.join(BASE_DIR, 'visualization')

ACTIVE_MODELS = [
    'sdm', 'sarimax', 'ucm', 'ensemble'
]
CUSTOM_MODEL_ORDER = ACTIVE_MODELS.copy()
LOCATIONS = ['miami', 'maricopa', 'la', 'keywest']
_LOC_FOLDER_MAP = {'miami': 'Miami', 'maricopa': 'Maricopa', 'la': 'LA', 'keywest': 'KeyWest'}


def load_raw_abundance(location, base_dir):
    folder = _LOC_FOLDER_MAP[location]
    path = os.path.join(base_dir, 'data', 'raw', folder, f'{folder}.Aegypti.csv')
    raw = pd.read_csv(path)
    raw['date'] = pd.to_datetime(raw['date'])
    raw['year'] = raw['date'].dt.year
    raw['Week'] = raw['date'].dt.isocalendar().week.astype(int)
    raw = raw.rename(columns={'mosq_per_trap_night': 'observed_abund'})
    return raw.groupby(['year', 'Week'])['observed_abund'].mean().unstack(level=0)


def plot_weekly_rwis_by_horizon(df, baseline_model, species_target, save_dir):
    """
    For each location, creates a 5-row vertical figure:
      Row 0: Raw abundance time series (Weeks 1-52)
      Rows 1-4: Weekly rWIS heatmaps for Horizons 1, 2, 3, and 4
    """
    os.makedirs(save_dir, exist_ok=True)
    df = df.copy()
    df['Week'] = df['forecast_date'].dt.isocalendar().week.astype(int)

    # 1. Compute mean WIS per location, model, horizon, and week
    weekly_wis = (
        df.groupby(['location', 'model', 'forecast_horizon', 'Week'])['WIS']
        .mean()
        .reset_index()
    )

    baseline_df = (
        weekly_wis[weekly_wis['model'] == baseline_model][['location', 'forecast_horizon', 'Week', 'WIS']]
        .rename(columns={'WIS': 'baseline_WIS'})
    )

    plot_df = weekly_wis.merge(baseline_df, on=['location', 'forecast_horizon', 'Week'], how='left')
    plot_df['Relative_WIS'] = (plot_df['WIS'] / (plot_df['baseline_WIS'] + 1e-5)).clip(upper=2.0)
    plot_df = plot_df[plot_df['model'].isin(CUSTOM_MODEL_ORDER)].dropna(subset=['Relative_WIS'])

    cmap = sns.diverging_palette(240, 15, s=90, l=50, as_cmap=True)
    baseline_label = 'Naive' if baseline_model == 'naive' else 'Seasonal Naive'

    # 2. Generate one figure per location
    for loc in LOCATIONS:
        loc_df = plot_df[plot_df['location'] == loc]
        if loc_df.empty:
            continue

        fig = plt.figure(figsize=(14, 18))
        gs = gridspec.GridSpec(5, 1, height_ratios=[1.2, 2, 2, 2, 2], hspace=0.18)

        # --- TOP PANEL: Raw Abundance Time Series ---
        ax_ts = fig.add_subplot(gs[0])
        yearly_trajectories = load_raw_abundance(loc, BASE_DIR).reindex(range(1, 53))
        yearly_trajectories.loc[1] = yearly_trajectories.loc[1].fillna(0)
        yearly_trajectories.loc[52] = yearly_trajectories.loc[52].fillna(0)
        overall_median = yearly_trajectories.median(axis=1).interpolate(method='linear')

        for yr in yearly_trajectories.columns:
            y_vals = yearly_trajectories[yr].values
            valid_mask = ~np.isnan(y_vals)
            if valid_mask.any():
                ax_ts.plot(
                    yearly_trajectories.index.values[valid_mask],
                    y_vals[valid_mask],
                    color="#919191", alpha=0.5, linewidth=1
                )

        ax_ts.plot(overall_median.index.values, overall_median.values, color='black', linewidth=2)
        ax_ts.set_title(f"{loc.upper()} — Weekly rWIS by Horizon (vs. {baseline_label})", fontweight='bold', fontsize=16, pad=12)
        ax_ts.set_xlim(1, 52)
        ax_ts.tick_params(labelbottom=False, bottom=False)
        ax_ts.set_xticks([])
        ax_ts.set_ylabel('Abundance', fontsize=11)
        ax_ts.grid(True, alpha=0.2, linestyle='--')

        # --- PANELS 1-4: Horizon 1 to Horizon 4 Heatmaps ---
        for h in [1, 2, 3, 4]:
            ax_hm = fig.add_subplot(gs[h])
            subset = (
                loc_df[loc_df['forecast_horizon'] == h]
                .pivot(index='model', columns='Week', values='Relative_WIS')
                .reindex(index=CUSTOM_MODEL_ORDER, columns=range(1, 53))
            )

            sns.heatmap(
                subset, ax=ax_hm, cmap=cmap, center=1.0, vmin=0.6, vmax=1.4,
                annot=False, cbar=False
            )

            # Out-of-season gray masks
            if loc == 'maricopa':
                ax_hm.add_patch(plt.Rectangle((0, 0), 16, len(CUSTOM_MODEL_ORDER), facecolor='#D3D3D3', edgecolor='#D3D3D3', zorder=100))
                ax_hm.add_patch(plt.Rectangle((51, 0), 1, len(CUSTOM_MODEL_ORDER), facecolor='#D3D3D3', edgecolor='#D3D3D3', zorder=100))
                ax_hm.text(0.16, 0.5, 'OUT OF SEASON', transform=ax_hm.transAxes, ha='center', va='center', fontweight='bold', color="#5A5A5A", fontsize=10, zorder=101)
            elif loc == 'la':
                ax_hm.add_patch(plt.Rectangle((0, 0), 16, len(CUSTOM_MODEL_ORDER), facecolor='#D3D3D3', edgecolor='#D3D3D3', zorder=100))
                ax_hm.add_patch(plt.Rectangle((49, 0), 3, len(CUSTOM_MODEL_ORDER), facecolor='#D3D3D3', edgecolor='#D3D3D3', zorder=100))
                ax_hm.text(0.16, 0.5, 'OUT OF SEASON', transform=ax_hm.transAxes, ha='center', va='center', fontweight='bold', color="#5A5A5A", fontsize=10, zorder=101)

            ax_hm.set_title(f"Horizon {h}", fontweight='bold', fontsize=12, loc='left', pad=4)
            ax_hm.set_yticklabels([m.upper() for m in CUSTOM_MODEL_ORDER], rotation=0, fontsize=9)
            ax_hm.set_ylabel('')

            # Only show Week of Year ticks/label on the bottom-most heatmap (Horizon 4)
            if h < 4:
                ax_hm.tick_params(labelbottom=False, bottom=False)
                ax_hm.set_xlabel('')
            else:
                ax_hm.set_xlabel('Week of Year', fontsize=12)

        # Shared horizontal colorbar at the top
        fig.subplots_adjust(top=0.90)
        cbar_ax = fig.add_axes([0.35, 0.94, 0.3, 0.012])
        norm = plt.Normalize(vmin=0.6, vmax=1.4)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
        cbar.set_label(f'rWIS vs. {baseline_label} (Blue < 1 is Better)', labelpad=6)
        cbar.ax.xaxis.set_label_position('top')

        save_path = os.path.join(save_dir, f"{loc}_{species_target}_rel_{baseline_model}_weekly_by_horizon.pdf")
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close()
        print(f"Saved: {save_path}")


# --- 3. PROCESSING ENGINE ---
print("Loading Master Data...")
df = pd.read_csv(MASTER_FILE, low_memory=False)
df['model'] = df['model'].astype(str).str.lower()
df['location'] = df['location'].astype(str).str.lower()
df['species'] = df['species'].astype(str).str.lower()
df['forecast_date'] = pd.to_datetime(df['forecast_date'])

all_needed_models = ACTIVE_MODELS + ['naive', 'seasonal_naive']
df_filtered = df[df['model'].isin(all_needed_models)].copy()

for species_name, species_df in df_filtered.groupby('species'):
    print(f"\nGenerating Weekly Horizon Heatmaps (vs. Naive) for {species_name}...")
    plot_weekly_rwis_by_horizon(
        species_df,
        baseline_model='naive',
        species_target=species_name,
        save_dir=os.path.join(BASE_OUTPUT, "7_Rel_Naive_WIS_Weekly_By_Horizon")
    )

    print(f"\nGenerating Weekly Horizon Heatmaps (vs. Seasonal Naive) for {species_name}...")
    plot_weekly_rwis_by_horizon(
        species_df,
        baseline_model='seasonal_naive',
        species_target=species_name,
        save_dir=os.path.join(BASE_OUTPUT, "8_Rel_SNaive_WIS_Weekly_By_Horizon")
    )

print("\nAll horizon-separated weekly heatmaps generated.")