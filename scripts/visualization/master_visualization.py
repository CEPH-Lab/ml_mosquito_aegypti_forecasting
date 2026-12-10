import os
import sys
import warnings
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib

# Must be set BEFORE importing pyplot so Cairo initializes properly for Illustrator
matplotlib.use('cairo')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

warnings.simplefilter(action='ignore', category=FutureWarning)

# ---------------------------------------------------------
# GLOBAL FONT SETTINGS (Myriad Pro + Larger Base Sizes)
# ---------------------------------------------------------
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Myriad Pro', 'Arial', 'DejaVu Sans']
plt.rcParams['font.size'] = 14
plt.rcParams['axes.titlesize'] = 20
plt.rcParams['axes.labelsize'] = 20
plt.rcParams['xtick.labelsize'] = 20
plt.rcParams['ytick.labelsize'] = 20

# --- 1. REPOSITORY PATH SETUP ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BASE_DIR)

MASTER_FILE = os.path.join(BASE_DIR, 'data', 'processed', 'all_models_master.csv')
BASE_OUTPUT = os.path.join(BASE_DIR, 'visualization')

ACTIVE_MODELS = ['sdm', 'sarimax', 'ucm', 'ensemble']
CUSTOM_MODEL_ORDER = ['sdm', 'sarimax', 'ucm', 'ensemble']

COLORS = {
    'sdm': '#f768a1',
    'naive': '#d7301f',
    'sarimax': '#8c6bb1',
    'ucm': '#4eb3d3',
    'ensemble': '#08589e',
}

_LOC_FOLDER_MAP = {'miami': 'Miami', 'maricopa': 'Maricopa', 'la': 'LA', 'keywest': 'KeyWest'}

LOCATION_LABELS = {
    'miami':    'Miami-Dade County, FL',
    'maricopa': 'Maricopa County, AZ',
    'la':       'Los Angeles County, CA',
    'keywest':  'Key West, FL',
}
ORDERED_LOCATIONS = ['miami', 'maricopa', 'la', 'keywest']


def load_raw_abundance(location, base_dir):
    folder = _LOC_FOLDER_MAP[location]
    path = os.path.join(base_dir, 'data', 'raw', folder, f'{folder}.Aegypti.csv')
    raw = pd.read_csv(path)
    raw['date'] = pd.to_datetime(raw['date'])
    raw['year'] = raw['date'].dt.year
    raw['Week'] = raw['date'].dt.isocalendar().week.astype(int)
    raw = raw.rename(columns={'mosq_per_trap_night': 'observed_abund'})
    return raw.groupby(['year', 'Week'])['observed_abund'].mean().unstack(level=0)


def add_top_colorbar_left_label(fig, cmap, label_text, vmin=0.6, vmax=1.4, rect=None):
    """Adds a horizontal colorbar at the top with bold ticks and a bold label on the left."""
    if rect is None:
        rect = [0.38, 0.93, 0.30, 0.02]
    cbar_ax = fig.add_axes(rect)
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
    cbar.ax.tick_params(labelsize=20)
    plt.setp(cbar.ax.get_xticklabels(), fontweight='bold')
    cbar_ax.text(
        -0.04, 0.5, label_text,
        transform=cbar_ax.transAxes,
        ha='right', va='center',
        fontsize=24, fontweight='bold'
    )
    return cbar


# =========================================================
# 1 & 2. PER-LOCATION HORIZON rWIS HEATMAPS
# =========================================================
def _plot_rel_wis_location_heatmap(df, baseline_model, species_target, save_dir, filename):
    agg_df = df.groupby(['model', 'location', 'forecast_horizon'])['WIS'].mean().reset_index()
    base_df = agg_df[agg_df['model'] == baseline_model]
    base_ref = base_df.set_index(['location', 'forecast_horizon'])['WIS'].to_dict()

    def calculate_relative(row):
        baseline = base_ref.get((row['location'], row['forecast_horizon']))
        return row['WIS'] / baseline if baseline else None

    agg_df['Relative_WIS'] = agg_df.apply(calculate_relative, axis=1)
    plot_df = agg_df[agg_df['model'] != baseline_model].dropna()

    # Taller figure gives room for 26pt labels + vertical padding between rows
    fig, axes = plt.subplots(2, 2, figsize=(18, 16), sharey=True)
    cmap = sns.diverging_palette(240, 15, s=90, l=50, as_cmap=True)
    horizons = [1, 2, 3, 4]

    for i, loc in enumerate(ORDERED_LOCATIONS):
        row, col = divmod(i, 2)
        ax = axes[row, col]
        subset = plot_df[plot_df['location'] == loc].pivot(
            index='model', columns='forecast_horizon', values='Relative_WIS'
        )
        subset = subset.reindex(index=CUSTOM_MODEL_ORDER, columns=horizons)
        subset.index = [m.upper() for m in subset.index]

        sns.heatmap(
            subset, ax=ax, annot=True, fmt='.2f',
            annot_kws={'size': 22, 'weight': 'bold'},
            cmap=cmap, center=1, vmin=0.6, vmax=1.4, cbar=False
        )

        ax.set_title(LOCATION_LABELS.get(loc, loc.capitalize()), fontweight='bold', fontsize=26, pad=14)
        ax.set_xticklabels([f'{h}' for h in horizons], rotation=0, fontsize=26, fontweight='bold')
        ax.tick_params(axis='y', labelrotation=0, labelsize=26)
        plt.setp(ax.get_yticklabels(), fontweight='bold')
        ax.set_xlabel('Forecast Horizon (Weeks)', fontsize=26, fontweight='bold', labelpad=12)
        ax.set_ylabel('Model' if col == 0 else '', fontsize=26, fontweight='bold', labelpad=12)

    # Increased hspace (0.48) adds clear vertical padding between Row 1 x-label and Row 2 titles
    fig.subplots_adjust(left=0.14, right=0.96, bottom=0.07, top=0.84, wspace=0.15, hspace=0.48)

    # Global colorbar at top with bold "rWIS" to the left
    add_top_colorbar_left_label(fig, cmap, label_text='rWIS', rect=[0.38, 0.93, 0.30, 0.02])

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.45)
    plt.close()


def plot_rel_naive_wis_heatmap(df, species_target, save_dir):
    _plot_rel_wis_location_heatmap(
        df, baseline_model='naive', species_target=species_target,
        save_dir=save_dir, filename=f"rel_naive_wis_location_{species_target}.png"
    )


def plot_rel_snaive_wis_heatmap(df, species_target, save_dir):
    _plot_rel_wis_location_heatmap(
        df, baseline_model='seasonal_naive', species_target=species_target,
        save_dir=save_dir, filename=f"rel_snaive_wis_location_{species_target}.png"
    )


# =========================================================
# 3 & 4. WEEKLY ABUNDANCE + WEEKLY rWIS HEATMAPS
# =========================================================
# =========================================================
# 3 & 4. WEEKLY ABUNDANCE + WEEKLY rWIS HEATMAPS
# =========================================================
def _plot_rel_wis_per_week(df, baseline_model, species_target, save_dir, filename):
    df = df.copy()
    df['Week'] = df['forecast_date'].dt.isocalendar().week.astype(int)
    weekly_wis = df.groupby(['location', 'model', 'Week'])['WIS'].mean().reset_index()
    base_col = f'{baseline_model}_WIS'
    base_df = weekly_wis[weekly_wis['model'] == baseline_model][['location', 'Week', 'WIS']].rename(
        columns={'WIS': base_col}
    )

    plot_df = weekly_wis.merge(base_df, on=['location', 'Week'], how='left')
    plot_df['Relative_WIS'] = (plot_df['WIS'] / (plot_df[base_col] + 1e-5)).clip(upper=2.0)
    plot_df = plot_df[plot_df['model'] != baseline_model].dropna(subset=['Relative_WIS'])

    # Wider canvas so all 52 bold week numbers fit cleanly without overlapping
    fig = plt.figure(figsize=(22, 24))
    outer_grid = gridspec.GridSpec(4, 1, hspace=0.45)
    cmap = sns.diverging_palette(240, 15, s=90, l=50, as_cmap=True)

    for row, loc in enumerate(ORDERED_LOCATIONS):
        inner_grid = gridspec.GridSpecFromSubplotSpec(
            2, 1, subplot_spec=outer_grid[row], height_ratios=[1, 2], hspace=0.08
        )
        ax_ts = fig.add_subplot(inner_grid[0])
        ax_hm = fig.add_subplot(inner_grid[1])

        # --- TIME SERIES ---
        yearly_trajectories = load_raw_abundance(loc, BASE_DIR).reindex(range(1, 53))
        yearly_trajectories.loc[1] = yearly_trajectories.loc[1].fillna(0)
        yearly_trajectories.loc[52] = yearly_trajectories.loc[52].fillna(0)
        overall_median = yearly_trajectories.median(axis=1).interpolate(method='linear')

        # Shift x by -0.5 onto [0, 52] so every week aligns pixel-for-pixel with the heatmap cells
        x_centers = yearly_trajectories.index.values - 0.5

        for yr in yearly_trajectories.columns:
            y_vals = yearly_trajectories[yr].values
            valid_mask = ~np.isnan(y_vals)
            if valid_mask.any():
                ax_ts.plot(
                    x_centers[valid_mask],
                    y_vals[valid_mask],
                    color="#919191", alpha=0.5, linewidth=1.2
                )

        ax_ts.plot(overall_median.index.values - 0.5, overall_median.values, color='black', linewidth=2.4)

        # Matching out-of-season gray blocks on the time series
        if loc == 'maricopa':
            ax_ts.axvspan(0, 16, facecolor='#D3D3D3', edgecolor='none', zorder=100)
            ax_ts.axvspan(51, 52, facecolor='#D3D3D3', edgecolor='none', zorder=100)
            ax_ts.text(8 / 52, 0.5, 'OUT OF SEASON', transform=ax_ts.transAxes, ha='center', va='center', fontweight='bold', color='#5A5A5A', fontsize=14, zorder=101)
        elif loc == 'la':
            ax_ts.axvspan(0, 16, facecolor='#D3D3D3', edgecolor='none', zorder=100)
            ax_ts.axvspan(49, 52, facecolor='#D3D3D3', edgecolor='none', zorder=100)
            ax_ts.text(8 / 52, 0.5, 'OUT OF SEASON', transform=ax_ts.transAxes, ha='center', va='center', fontweight='bold', color='#5A5A5A', fontsize=14, zorder=101)

        ax_ts.set_title(LOCATION_LABELS.get(loc, loc.upper()), fontweight='bold', fontsize=24, pad=12)
        ax_ts.set_xlim(0, 52)
        ax_ts.tick_params(axis='x', labelbottom=False, bottom=False)
        ax_ts.set_xticks([])
        ax_ts.tick_params(axis='y', labelsize=14)
        plt.setp(ax_ts.get_yticklabels(), fontweight='bold')
        ax_ts.set_ylabel(
            'Number of collections\nper trap night',
            fontsize=15, fontweight='bold',
            rotation=0, ha='right', va='center', labelpad=14
        )
        ax_ts.grid(True, alpha=0.2, linestyle='--')

        # --- HEATMAP ---
        subset = plot_df[plot_df['location'] == loc].pivot(index='model', columns='Week', values='Relative_WIS')
        subset = subset.reindex(index=CUSTOM_MODEL_ORDER, columns=range(1, 53))
        subset.index = [m.upper() for m in subset.index]

        sns.heatmap(
            subset, ax=ax_hm, cmap=cmap, center=1, vmin=0.6, vmax=1.4,
            annot=False, cbar=False, xticklabels=True
        )

        if loc == 'maricopa':
            ax_hm.add_patch(plt.Rectangle((0, 0), 16, len(CUSTOM_MODEL_ORDER), facecolor='#D3D3D3', edgecolor='#D3D3D3', zorder=100))
            ax_hm.add_patch(plt.Rectangle((51, 0), 1, len(CUSTOM_MODEL_ORDER), facecolor='#D3D3D3', edgecolor='#D3D3D3', zorder=100))
            ax_hm.text(8 / 52, 0.5, 'OUT OF SEASON', transform=ax_hm.transAxes, ha='center', va='center', fontweight='bold', color="#5A5A5A", fontsize=14, zorder=101)
        elif loc == 'la':
            ax_hm.add_patch(plt.Rectangle((0, 0), 16, len(CUSTOM_MODEL_ORDER), facecolor='#D3D3D3', edgecolor='#D3D3D3', zorder=100))
            ax_hm.add_patch(plt.Rectangle((49, 0), 3, len(CUSTOM_MODEL_ORDER), facecolor='#D3D3D3', edgecolor='#D3D3D3', zorder=100))
            ax_hm.text(8 / 52, 0.5, 'OUT OF SEASON', transform=ax_hm.transAxes, ha='center', va='center', fontweight='bold', color="#5A5A5A", fontsize=14, zorder=101)

        ax_hm.set_xlabel('Epidemiological week', fontsize=22, fontweight='bold', labelpad=12)
        ax_hm.set_ylabel('Model', fontsize=26, fontweight='bold', labelpad=12)
        ax_hm.tick_params(axis='y', labelrotation=0, labelsize=16)
        ax_hm.tick_params(axis='x', labelrotation=0, labelsize=12)
        plt.setp(ax_hm.get_yticklabels(), fontweight='bold')
        plt.setp(ax_hm.get_xticklabels(), fontweight='bold')

    # Extra left margin for the 2-line horizontal y-axis label + top room for colorbar
    fig.subplots_adjust(left=0.18, right=0.96, bottom=0.05, top=0.90)
    add_top_colorbar_left_label(
        fig, cmap, label_text='rWIS', rect=[0.42, 0.945, 0.28, 0.013]
    )

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.45)
    plt.close()


def plot_rel_naive_wis_per_week(df, species_target, save_dir):
    _plot_rel_wis_per_week(
        df, baseline_model='naive', species_target=species_target,
        save_dir=save_dir, filename=f"rel_naive_WIS_Per_Week_{species_target}.png"
    )


def plot_rel_snaive_wis_per_week(df, species_target, save_dir):
    _plot_rel_wis_per_week(
        df, baseline_model='seasonal_naive', species_target=species_target,
        save_dir=save_dir, filename=f"rel_snaive_WIS_Per_Week_{species_target}.png"
    )


# --- 3. PROCESSING ENGINE ---
print("Loading Master Data...")
df = pd.read_csv(MASTER_FILE, low_memory=False)

df['model'] = df['model'].astype(str).str.lower()
df['location'] = df['location'].astype(str).str.lower()
df['species'] = df['species'].astype(str).str.lower()

df['forecast_date'] = pd.to_datetime(df['forecast_date'])
df['year'] = df['forecast_date'].dt.year

all_needed_models = ACTIVE_MODELS + ['naive', 'seasonal_naive']
df_filtered = df[df['model'].isin(all_needed_models)].copy()

# 1. Overall Relative WIS Heatmaps (vs. Naive)
print("Generating Per-Location Horizon Heatmaps (vs. Naive)...")
for species_name, species_df in df_filtered.groupby('species'):
    target_dir = os.path.join(BASE_OUTPUT, "1_Rel_Naive_WIS_Horizon")
    plot_rel_naive_wis_heatmap(species_df, species_name, target_dir)

# 2. Overall Relative WIS Heatmaps (vs. Seasonal Naive)
print("Generating Per-Location Horizon Heatmaps (vs. Seasonal Naive)...")
for species_name, species_df in df_filtered.groupby('species'):
    target_dir = os.path.join(BASE_OUTPUT, "2_Rel_SNaive_WIS_Horizon")
    plot_rel_snaive_wis_heatmap(species_df, species_name, target_dir)

# 3. Weekly Abundance and rWIS Heatmaps (vs. Naive)
print("Generating Weekly Abundance/rWIS Plots (vs. Naive)...")
for species_name, species_df in df_filtered.groupby('species'):
    target_dir = os.path.join(BASE_OUTPUT, "3_Rel_Naive_WIS_Weekly")
    plot_rel_naive_wis_per_week(species_df, species_name, target_dir)

# 4. Weekly Abundance and rWIS Heatmaps (vs. Seasonal Naive)
print("Generating Weekly Abundance/rWIS Plots (vs. Seasonal Naive)...")
for species_name, species_df in df_filtered.groupby('species'):
    target_dir = os.path.join(BASE_OUTPUT, "4_Rel_SNaive_WIS_Weekly")
    plot_rel_snaive_wis_per_week(species_df, species_name, target_dir)

print("Visualizations Complete. All plots successfully saved to visualization/")
