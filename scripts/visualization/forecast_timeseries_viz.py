import os
import warnings
import pandas as pd
import numpy as np
import matplotlib

# Used cairo for editing plots in Illustrator
matplotlib.use('cairo')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import matplotlib.ticker as mticker

warnings.simplefilter(action='ignore', category=FutureWarning)

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MASTER_FILE = os.path.join(BASE_DIR, 'data', 'processed', 'all_models_master.csv')
BASE_OUTPUT = os.path.join(BASE_DIR, 'visualization', '6_Forecast_TimeSeries')

plt.rcParams['font.family']      = 'sans-serif'
plt.rcParams['font.sans-serif']  = ['Myriad Pro', 'Arial', 'DejaVu Sans']
plt.rcParams['font.weight']      = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.linewidth']   = 0.8

LOCATION_LABELS = {
    'la':       'Los Angeles County, CA',
    'maricopa': 'Maricopa County, AZ',
    'keywest':  'Key West, FL',
    'miami':    'Miami-Dade County, FL',
}

# Active forecast weeks matching your modeling scripts (None = year-round)
VALID_WEEKS = {
    'keywest':  None,
    'miami':    None,
    'la':       set(range(17, 50)),  # Weeks 17 to 49
    'maricopa': set(range(17, 52)),  # Weeks 17 to 51
}

# panel layout: A = top left, B = top right, C = bottom left, D = bottom right
LOCATION_GRID = [
    [('miami', 'A'),   ('maricopa', 'B')],
    [('la',    'C'),   ('keywest',  'D')],
]

INTERVAL_QUANTILES = {
    90: ('q0.050', 'q0.950'),
    80: ('q0.100', 'q0.900'),
    95: ('q0.025', 'q0.975'),
    50: ('q0.250', 'q0.750'),
}

OBS_COLOR  = 'black'
BAND_ALPHA = 0.2
OOS_COLOR  = '#D3D3D3'

MODEL_COLORS = {
    'sdm': '#f768a1',
    'naive': '#d7301f',
    'sarimax': '#8c6bb1',
    'ucm': '#4eb3d3',
    'ensemble': '#08589e',
    'seasonal_naive': '#993404',
}


def plot_forecast_timeseries(
    df,
    model_name: str,
    horizon: int,
    species: str,
    interval: int,
    save_dir: str = None,
):
    if save_dir is None:
        save_dir = BASE_OUTPUT
    os.makedirs(save_dir, exist_ok=True)

    if interval not in INTERVAL_QUANTILES:
        raise ValueError(f"interval must be one of {list(INTERVAL_QUANTILES)}; got {interval}")

    lo_col, hi_col = INTERVAL_QUANTILES[interval]

    mask = (
        (df['model']            == model_name) &
        (df['forecast_horizon'] == horizon)    &
        (df['species']          == species)
    )
    sub = df[mask].copy()
    if sub.empty:
        print(f"[warn] No rows for model={model_name!r}, horizon={horizon}, species={species!r}")
        return None

    sub['forecast_date'] = pd.to_datetime(sub['forecast_date']).dt.normalize()

    agg_cols = ['observed_abund', 'forecasted_abund', lo_col, hi_col]
    sub = (
        sub.groupby(['location', 'forecast_date'])[agg_cols]
        .mean()
        .reset_index()
        .sort_values(['location', 'forecast_date'])
    )

    color = MODEL_COLORS.get(model_name, '#333333')

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    for row_idx, row_locs in enumerate(LOCATION_GRID):
        for col_idx, (loc, panel_label) in enumerate(row_locs):
            ax = axes[row_idx, col_idx]
            loc_df = sub[sub['location'] == loc].copy()

            ax.text(0, 1.04, f'{panel_label})  {LOCATION_LABELS.get(loc, loc)}',
                    transform=ax.transAxes,
                    fontsize=14, fontweight='bold', va='bottom', ha='left')

            if loc_df.empty:
                ax.text(0.5, 0.5, 'No data', transform=ax.transAxes,
                        ha='center', va='center', color='gray')
                _style_ax(ax)
                continue

            # Keep actual data dates for axis bounds and year tick placement
            actual_dates     = loc_df['forecast_date']
            first_year       = actual_dates.iloc[0].year
            last_date        = actual_dates.iloc[-1]
            last_year        = last_date.year
            first_year_start = pd.Timestamp(f'{first_year}-01-01')

            # Build a continuous W-SUN weekly grid so missing/winter weeks become NaN (breaks lines & bands)
            grid_start = first_year_start - pd.Timedelta(days=(first_year_start.weekday() + 1) % 7)
            full_grid  = pd.date_range(start=grid_start, end=last_date, freq='W-SUN')

            plot_df = loc_df.set_index('forecast_date')[agg_cols].reindex(full_grid)

            # Mask & shade off-season winter weeks for LA and Maricopa
            valid_wks = VALID_WEEKS.get(loc)
            if valid_wks is not None:
                iso_weeks = plot_df.index.isocalendar().week.to_numpy()
                is_oos    = ~np.isin(iso_weeks, list(valid_wks))

                # Guarantee no stray values are plotted inside off-season windows
                plot_df.loc[is_oos, agg_cols] = np.nan

                padded = np.pad(is_oos, (1, 1), mode='constant', constant_values=False)
                edges  = np.diff(padded.astype(int))
                starts = np.where(edges == 1)[0]
                ends   = np.where(edges == -1)[0] - 1

                for s_idx, e_idx in zip(starts, ends):
                    # Span cleanly from last active week to next active week (clamped to x-limits)
                    span_start = full_grid[s_idx - 1] if s_idx > 0 else first_year_start
                    span_end   = full_grid[e_idx + 1] if e_idx < len(full_grid) - 1 else last_date

                    span_start = max(span_start, first_year_start)
                    span_end   = min(span_end, last_date)

                    if span_end > span_start:
                        ax.axvspan(
                            span_start, span_end,
                            facecolor=OOS_COLOR, alpha=1.0,
                            edgecolor='none', zorder=1
                        )

            dates    = plot_df.index.to_numpy()
            observed = plot_df['observed_abund'].to_numpy()
            median   = plot_df['forecasted_abund'].to_numpy()
            lo       = np.clip(plot_df[lo_col].to_numpy(), 0, None)
            hi       = plot_df[hi_col].to_numpy()

            ax.fill_between(dates, lo, hi,
                            color=color, alpha=BAND_ALPHA, linewidth=0, zorder=2)
            ax.plot(dates, np.clip(median, 0, None),
                    color=color, linestyle='--', linewidth=1.3, zorder=3)
            ax.plot(dates, observed,
                    color=OBS_COLOR, linewidth=1.1, zorder=4)

            ax.set_xlim(first_year_start, last_date)
            ax.set_ylim(bottom=0)

            if col_idx == 0:
                ax.set_ylabel('Mosquitoes per trap night', fontsize=12, fontweight='bold')
            else:
                ax.set_ylabel('')

            pts_per_year = actual_dates.dt.year.value_counts()
            min_pts      = 4
            label_nums, label_texts = [], []
            for yr in range(first_year, last_year):
                if pts_per_year.get(yr, 0) < min_pts:
                    continue
                label_nums.append(mdates.date2num(pd.Timestamp(f'{yr}-07-01')))
                label_texts.append(str(yr))
            if pts_per_year.get(last_year, 0) >= min_pts:
                last_yr_start = pd.Timestamp(f'{last_year}-01-01')
                label_nums.append(mdates.date2num(last_yr_start + (last_date - last_yr_start) / 2))
                label_texts.append(str(last_year))

            ax.xaxis.set_major_locator(mticker.FixedLocator(label_nums))
            ax.xaxis.set_major_formatter(mticker.FixedFormatter(label_texts))
            ax.xaxis.set_minor_locator(mdates.YearLocator())
            ax.tick_params(axis='x', which='major', length=0, labelsize=14, labelrotation=0)
            ax.tick_params(axis='x', which='minor', length=6, width=1.5, labelsize=0)
            ax.tick_params(axis='y', length=6, width=1.5, labelsize=14)

            _style_ax(ax)

    legend_elements = [
        mlines.Line2D([], [], color=OBS_COLOR, linewidth=1.3,
                      label='Observed data'),
        mpatches.Patch(facecolor=color, alpha=BAND_ALPHA,
                       label=f'{horizon} weeks ahead {interval}% PI forecast'),
        mlines.Line2D([], [], color=color, linestyle='--', linewidth=1.3,
                      label=f'{horizon} weeks ahead median forecast'),
        mpatches.Patch(facecolor=OOS_COLOR, edgecolor='none',
                       label='Off-season (no forecast)'),
    ]
    fig.legend(handles=legend_elements,
               loc='upper center', ncol=4, fontsize=13,
               frameon=False, bbox_to_anchor=(0.5, 0.99))

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    fname    = f'timeseries_{model_name}_{species}_h{horizon}_{interval}pct.png'
    out_path = os.path.join(save_dir, fname)
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'Saved: {out_path}')
    return out_path


def _style_ax(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)
    ax.grid(axis='y', linestyle=':', alpha=0.4, linewidth=0.6)


if __name__ == '__main__':
    SPECIES  = 'aegypti'
    INTERVAL = 90
    HORIZONS = [1, 2, 3, 4]

    print(f'Loading {MASTER_FILE} ...')
    df = pd.read_csv(MASTER_FILE, low_memory=False)
    df['model']    = df['model'].str.lower()
    df['location'] = df['location'].str.lower()
    df['species']  = df['species'].str.lower()

    all_models = sorted(df['model'].unique().tolist())
    print(f'Models found: {all_models}')

    for horizon in HORIZONS:
        for model in all_models:
            print(f'  horizon={horizon}w  model={model!r}')
            plot_forecast_timeseries(
                df,
                model_name=model,
                horizon=horizon,
                species=SPECIES,
                interval=INTERVAL,
            )

# import os
# import warnings
# import pandas as pd
# import numpy as np
# import matplotlib

# # Used cairo for editing plots in Illustrator
# matplotlib.use('cairo')
# import matplotlib.pyplot as plt
# import matplotlib.dates as mdates
# import matplotlib.patches as mpatches
# import matplotlib.lines as mlines
# import matplotlib.ticker as mticker

# warnings.simplefilter(action='ignore', category=FutureWarning)

# BASE_DIR    = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# MASTER_FILE = os.path.join(BASE_DIR, 'data', 'processed', 'all_models_master.csv')
# BASE_OUTPUT = os.path.join(BASE_DIR, 'visualization', '6_Forecast_TimeSeries')

# plt.rcParams['font.family']      = 'sans-serif'
# plt.rcParams['font.sans-serif']  = ['Myriad Pro', 'Arial', 'DejaVu Sans']
# plt.rcParams['font.weight']      = 'bold'
# plt.rcParams['axes.titleweight'] = 'bold'
# plt.rcParams['axes.labelweight'] = 'bold'
# plt.rcParams['axes.linewidth']   = 0.8

# LOCATION_LABELS = {
#     'la':       'Los Angeles County, CA',
#     'maricopa': 'Maricopa County, AZ',
#     'keywest':  'Key West, FL',
#     'miami':    'Miami-Dade County, FL',
# }

# # panel layout: A = top left, B = top right, C = bottom left, D = bottom right
# LOCATION_GRID = [
#     [('miami', 'A'),   ('maricopa', 'B')],
#     [('la',    'C'),   ('keywest',  'D')],
# ]

# INTERVAL_QUANTILES = {
#     90: ('q0.050', 'q0.950'),
#     80: ('q0.100', 'q0.900'),
#     95: ('q0.025', 'q0.975'),
#     50: ('q0.250', 'q0.750'),
# }

# OBS_COLOR  = 'black'
# BAND_ALPHA = 0.2

# MODEL_COLORS = {
#     'sdm': '#f768a1',
#     'naive':       '#d7301f',
#     'sarimax':       '#8c6bb1',
#     'ucm':         '#4eb3d3',
#     'ensemble':    '#08589e',
#     'seasonal_naive': '#993404'
# }


# def plot_forecast_timeseries(
#     df,
#     model_name: str,
#     horizon: int,
#     species: str,
#     interval: int,
#     save_dir: str = None,
# ):
#     if save_dir is None:
#         save_dir = BASE_OUTPUT
#     os.makedirs(save_dir, exist_ok=True)

#     if interval not in INTERVAL_QUANTILES:
#         raise ValueError(f"interval must be one of {list(INTERVAL_QUANTILES)}; got {interval}")

#     lo_col, hi_col = INTERVAL_QUANTILES[interval]

#     mask = (
#         (df['model']            == model_name) &
#         (df['forecast_horizon'] == horizon)    &
#         (df['species']          == species)
#     )
#     sub = df[mask].copy()
#     if sub.empty:
#         print(f"[warn] No rows for model={model_name!r}, horizon={horizon}, species={species!r}")
#         return None

#     sub['forecast_date'] = pd.to_datetime(sub['forecast_date'])

#     # some location/date combos appear more than once depending on how the master was built
#     agg_cols = ['observed_abund', 'forecasted_abund', lo_col, hi_col]
#     sub = (
#         sub.groupby(['location', 'forecast_date'])[agg_cols]
#         .mean()
#         .reset_index()
#         .sort_values(['location', 'forecast_date'])
#     )

#     color = MODEL_COLORS.get(model_name, '#333333')

#     fig, axes = plt.subplots(2, 2, figsize=(14, 8))

#     for row_idx, row_locs in enumerate(LOCATION_GRID):
#         for col_idx, (loc, panel_label) in enumerate(row_locs):
#             ax = axes[row_idx, col_idx]
#             loc_df = sub[sub['location'] == loc]

#             ax.text(0, 1.04, f'{panel_label})  {LOCATION_LABELS.get(loc, loc)}',
#                     transform=ax.transAxes,
#                     fontsize=14, fontweight='bold', va='bottom', ha='left')

#             if loc_df.empty:
#                 ax.text(0.5, 0.5, 'No data', transform=ax.transAxes,
#                         ha='center', va='center', color='gray')
#                 _style_ax(ax)
#                 continue

#             dates    = loc_df['forecast_date'].values
#             observed = loc_df['observed_abund'].values
#             median   = loc_df['forecasted_abund'].values
#             lo       = np.clip(loc_df[lo_col].values, 0, None)
#             hi       = loc_df[hi_col].values

#             ax.fill_between(dates, lo, hi,
#                             color=color, alpha=BAND_ALPHA, linewidth=0)
#             ax.plot(dates, np.clip(median, 0, None),
#                     color=color, linestyle='--', linewidth=1.3)
#             ax.plot(dates, observed,
#                     color=OBS_COLOR, linewidth=1.1)

#             # To make first tick visible
#             first_year_start = pd.Timestamp(f'{pd.Timestamp(dates[0]).year}-01-01')
#             ax.set_xlim(first_year_start, dates[-1])
#             ax.set_ylim(bottom=0)

#             # --- ADD OUT OF SEASON SHADING FOR LA ---
#             if loc == 'la':

#                 ## New method to add gray area
#                 smoothed = pd.Series(observed).fillna(0).rolling(window=3, min_periods=1, center=True).mean()
#                 is_oob = (observed < 0.1)

#                 padded = np.pad(is_oob, (1,1), mode = 'constant', constant_values = False)
#                 edges = np.diff(padded.astype(int))
#                 starts = np.where(edges == 1)[0]
#                 ends = np.where(edges == -1)[0] - 1

#                 for s, e in zip(starts, ends):
#                     if (e - s + 1) < 4:
#                         continue
#                     if s == e:
#                         end_date = dates[e] + pd.Timedelta(days = 7)
#                     else:
#                         end_date = dates[e]
#                     ax.axvspan(dates[s], end_date, facecolor = '#D3D3D3', alpha = 1.0, zorder = 5, edgecolor = 'none')

#             if col_idx == 0:
#                 ax.set_ylabel('Mosquitoes per trap night', fontsize=12, fontweight='bold')
#             else:
#                 ax.set_ylabel('')

#             first_year   = pd.Timestamp(dates[0]).year
#             last_date    = pd.Timestamp(dates[-1])
#             last_year    = last_date.year
#             pts_per_year = pd.Series(pd.to_datetime(dates)).dt.year.value_counts()
#             min_pts      = 4
#             label_nums, label_texts = [], []
#             for yr in range(first_year, last_year):
#                 if pts_per_year.get(yr, 0) < min_pts:
#                     continue
#                 label_nums.append(mdates.date2num(pd.Timestamp(f'{yr}-07-01')))
#                 label_texts.append(str(yr))
#             if pts_per_year.get(last_year, 0) >= min_pts:
#                 last_yr_start = pd.Timestamp(f'{last_year}-01-01')
#                 label_nums.append(mdates.date2num(last_yr_start + (last_date - last_yr_start) / 2))
#                 label_texts.append(str(last_year))

#             ax.xaxis.set_major_locator(mticker.FixedLocator(label_nums))
#             ax.xaxis.set_major_formatter(mticker.FixedFormatter(label_texts))
#             ax.xaxis.set_minor_locator(mdates.YearLocator())
#             ax.tick_params(axis='x', which='major', length=0, labelsize=14, labelrotation=0)
#             ax.tick_params(axis='x', which='minor', length=6, width=1.5, labelsize=0)
#             ax.tick_params(axis='y', length=6, width=1.5, labelsize=14)

#             _style_ax(ax)

#     legend_elements = [
#         mlines.Line2D([], [], color=OBS_COLOR, linewidth=1.3,
#                       label='Observed data'),
#         mpatches.Patch(facecolor=color, alpha=BAND_ALPHA,
#                        label=f'{horizon} weeks ahead {interval}% IQR forecast'),
#         mlines.Line2D([], [], color=color, linestyle='--', linewidth=1.3,
#                       label=f'{horizon} weeks ahead median forecast'),
#     ]
#     fig.legend(handles=legend_elements,
#                loc='upper center', ncol=3, fontsize=14,
#                frameon=False, bbox_to_anchor=(0.5, 0.99))

#     plt.tight_layout(rect=[0, 0, 1, 0.95])

#     fname    = f'timeseries_{model_name}_{species}_h{horizon}_{interval}pct.png'
#     out_path = os.path.join(save_dir, fname)
#     plt.savefig(out_path, dpi=200, bbox_inches='tight')
#     plt.close()
#     print(f'Saved: {out_path}')
#     return out_path


# def _style_ax(ax):
#     for spine in ax.spines.values():
#         spine.set_visible(True)
#         spine.set_linewidth(0.6)
#     ax.grid(axis='y', linestyle=':', alpha=0.4, linewidth=0.6)


# if __name__ == '__main__':
#     SPECIES  = 'aegypti'
#     INTERVAL = 90
#     HORIZONS = [1, 2, 3, 4]

#     print(f'Loading {MASTER_FILE} ...')
#     df = pd.read_csv(MASTER_FILE, low_memory=False)
#     df['model']    = df['model'].str.lower()
#     df['location'] = df['location'].str.lower()
#     df['species']  = df['species'].str.lower()

#     all_models = sorted(df['model'].unique().tolist())
#     print(f'Models found: {all_models}')

#     for horizon in HORIZONS:
#         for model in all_models:
#             print(f'  horizon={horizon}w  model={model!r}')
#             plot_forecast_timeseries(
#                 df,
#                 model_name=model,
#                 horizon=horizon,
#                 species=SPECIES,
#                 interval=INTERVAL,
#             )
