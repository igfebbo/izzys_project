import os
import pickle
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap

# --- 1. Settings ---
ROI = 'if31_if33_VPM'
PKL_FILES = [
    "/home/izzy/data/if31/day_1/analysis_1/if31_TSI_full_trial_FDR_0.01.pkl",
    "/home/izzy/data/if33/day_1/analysis_1/if33_TSI_full_trial_FDR_0.01.pkl"
]
SAVE_PATH = f"/home/izzy/data/results_plots/thalamus/{ROI}_Population_Selectivity.png"

# Poster Palette
EXT_NAVY = '#0E2346'
EXT_SAGE = '#3D5A5A' 
EXT_PINK = '#A64D54'

# --- 2. Load and Aggregate Data ---
all_rows = []
all_bin_data = {}

# Iterate through specific pkl files
for f_path in PKL_FILES:
    with open(f_path, "rb") as f:
        data = pickle.load(f)
    
    mouse_id = data['mouse']
    cluster_dict = data['cluster_data']
    win_start = data['metadata']['analysis_win'][0]
    bin_ms = data['metadata']['bin_ms']

    for cid, info in cluster_dict.items():
        # Only include high-quality, responsive neurons
        if info.get('is_responsive') and info['status'] != 'mua_or_noise':
            details = info.get('bin_tsi_details', [])
            
            # 1. Filter out neurons with baseline selectivity
            has_baseline_sel = False
            for b_info in details:
                t_center = win_start + (b_info['bin_idx'] * (bin_ms/1000.0)) + (bin_ms/2000.0)
                if t_center < 0 and b_info.get('is_selective'):
                    has_baseline_sel = True
                    break
            
            if has_baseline_sel:
                print(f"Excluding {mouse_id}_{cid} due to baseline selectivity.")
                continue

            # 2. Flip TSI for if31 (Rough/Smooth swap)
            if mouse_id == 'if31':
                for b_info in details:
                    if not np.isnan(b_info.get('tsi', np.nan)):
                        b_info['tsi'] = -b_info['tsi']

            all_rows.append({
                'unique_id': f"{mouse_id}_{cid}",
                'depth': info.get('depth', 0),
                'mouse': mouse_id
            })
            all_bin_data[f"{mouse_id}_{cid}"] = details

# Sort population by depth for a cleaner anatomical visualization
df_pop = pd.DataFrame(all_rows).sort_values('depth', ascending=False)

# --- 3. Build Matrices ---
matrix_selective = []
matrix_responsive = []
times = []
sel_cluster_count = 0

# Get time labels from the first available cluster
if all_bin_data:
    sample_cid = list(all_bin_data.keys())[0]
    for b in all_bin_data[sample_cid]:
        t_center = win_start + (b['bin_idx'] * (bin_ms/1000.0)) + (bin_ms/2000.0)
        times.append(t_center)

for uid in df_pop['unique_id']:
    bins = all_bin_data[uid]
    sel_row, res_row = [], []
    has_any_sel = False
    for b in bins:
        if b.get('is_selective'):
            sel_row.append(b['tsi'])
            res_row.append(np.nan)
            has_any_sel = True
        elif not np.isnan(b.get('tsi', np.nan)):
            sel_row.append(np.nan)
            res_row.append(1) 
        else:
            sel_row.append(np.nan)
            res_row.append(np.nan)
    matrix_selective.append(sel_row)
    matrix_responsive.append(res_row)
    if has_any_sel: sel_cluster_count += 1

print(f"Plotting {len(df_pop)} neurons, including {sel_cluster_count} selective ones.")

# --- 4. Plotting ---
custom_rdylgn = LinearSegmentedColormap.from_list("SagePink", [EXT_SAGE, "#FDFDFD", EXT_PINK])
navy_cmap = ListedColormap([EXT_NAVY])

# Create figure with two subplots: heatmap (top) and stimulus bar (bottom)
fig, (ax, ax_stim) = plt.subplots(2, 1, figsize=(16, 14), gridspec_kw={'height_ratios': [15, 1]}, sharex=True)
fig.patch.set_facecolor('white')

# Top Heatmap: Background (General Responsiveness) - SUBTLE
sns.heatmap(matrix_responsive, cmap=navy_cmap, alpha=0.15, cbar=False, 
            yticklabels=False, xticklabels=10, ax=ax, zorder=1)

# Top Heatmap: Foreground (Significant Selectivity) - OPAQUE
sns.heatmap(matrix_selective, cmap=custom_rdylgn, center=0, vmin=-1, vmax=1,
            yticklabels=False, xticklabels=10, ax=ax, zorder=2,
            cbar_kws={'label': 'Selectivity Index (TSI)'})

# Update heatmap formatting
ax.set_ylabel(f"Neurons (n={len(df_pop)})", fontweight='bold', fontsize=28, labelpad=20)
#ax.set_title(f"{ROI} Population Selectivity (n_selective={sel_cluster_count})", fontsize=38, fontweight='bold', color=EXT_NAVY, pad=30)

# Customize the colorbar label/ticks
cbar = ax.collections[1].colorbar
cbar.set_label('Selectivity Index', fontweight='bold', fontsize=24, labelpad=20)
cbar.ax.tick_params(labelsize=20)

# Stimulus Marker at 0s
try:
    times_arr = np.array(times)
    t0_idx = np.argmin(np.abs(times_arr - 0))
    ax.axvline(x=t0_idx, color=EXT_NAVY, linestyle='--', linewidth=3, alpha=0.8)
    ax.text(t0_idx, 0, 'STIM ON', color=EXT_NAVY, fontweight='bold', ha='center', fontsize=20)
except: pass

# --- Bottom: Ramp and Hold Stimulus Visualization ---
# Times are bin centers. We want to draw a ramp from win_start to 0, then hold.
times_array = np.array(times)
stim_y = np.zeros_like(times_array)

# Ramp: -1 to 0
ramp_mask = (times_array >= -1.0) & (times_array <= -0.05)
# Normalize ramp from 0 to 1
if np.any(ramp_mask):
    t_min = times_array[ramp_mask].min()
    t_max = times_array[ramp_mask].max()
    if t_max > t_min:
        stim_y[ramp_mask] = (times_array[ramp_mask] - t_min) / (t_max - t_min)
    else:
        stim_y[ramp_mask] = 1.0

# Hold: 0 to 5.0 (typical stim duration)
hold_mask = (times_array > -0.05) & (times_array <= 5.0)
stim_y[hold_mask] = 1.0

# Off: After 5.0
# stim_y becomes 0 (already initialized)

ax_stim.fill_between(np.arange(len(times)), 0, stim_y, color=EXT_NAVY, alpha=0.8)
ax_stim.set_ylim(-0.2, 1.2)
ax_stim.set_yticks([]) # Hide Y ticks
ax_stim.spines['top'].set_visible(False)
ax_stim.spines['right'].set_visible(False)
ax_stim.spines['left'].set_visible(False)
ax_stim.set_ylabel("Texture", fontweight='bold', fontsize=20, rotation=0, labelpad=50, va='center')

# Final Formatting for shared X axis
xticks = ax_stim.get_xticks()
ax_stim.set_xticklabels([f"{times[int(i)]:.1f}" if (0 <= i < len(times)) else "" for i in xticks], fontsize=20)
ax_stim.set_xlabel("Time from Stimulus (s)", fontweight='bold', fontsize=28)

plt.tight_layout()
plt.savefig(SAVE_PATH, dpi=300, bbox_inches='tight')
plt.close(fig)

print(f"Done! Poster-ready POm plot saved to: {SAVE_PATH}")