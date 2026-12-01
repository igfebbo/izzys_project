import os
import pickle
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap

# --- 1. Load Data ---
PKL_FILES = [
    "/home/izzy/data/if53/day_1/analysis_1/if53_TSI_Cortex_FDR_0.05_inverted_aligned.pkl",
    "/home/izzy/data/if54/day_1/analysis_2/if54_TSI_Cortex_FDR_0.05_inverted_aligned.pkl",
]
OUTPUT_PATH = "/home/izzy/data/results_plots/cortex/if53_if54_laminar_texture_map.png"

cluster_dict = {}
meta = None
for pkl_path in PKL_FILES:
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    if meta is None:
        meta = data['metadata']
    mouse_id = data['mouse']
    for cid, info in data['cluster_data'].items():
        cluster_dict[f"{mouse_id}_{cid}"] = info

bin_ms = meta['bin_ms']
win_start = meta['analysis_win'][0]

# Poster Palette
EXT_NAVY = '#0E2346'
EXT_SAGE = '#3D5A5A'  # Darkened Sage
EXT_PINK = '#A64D54'  # Darkened Pink

# --- 2. Extract & Sort by Depth ---
rows = []
for cid, info in cluster_dict.items():
    if info['status'] != 'mua_or_noise':
        # Include both responsive and unresponsive (but persistent)
        
        # Exclusion criteria: remove neurons with pre-stimulus selectivity
        has_baseline_selectivity = False
        if 'bin_tsi_details' in info:
            for b_info in info['bin_tsi_details']:
                t_center = win_start + (b_info['bin_idx'] * (bin_ms/1000.0)) + (bin_ms/2000.0)
                if t_center < 0 and b_info.get('is_selective', False):
                    has_baseline_selectivity = True
                    break
        
        if not has_baseline_selectivity:
            rows.append({
                'cid': cid,
                'layer': info.get('layer', 'Unknown'),
                'cortical_depth': info.get('cortical_depth', 0),
                'status': info.get('status', 'unresponsive')
            })
        else:
            print(f"Excluding Cluster {cid} due to baseline selectivity.")

if not rows:
    print("No valid clusters found after filtering.")
    exit()

df_plot = pd.DataFrame(rows).sort_values('cortical_depth', ascending=True)

# --- 3. Build Matrices ---
matrix_selective = []
matrix_responsive = []
times = []

# Get time labels from a RESPONSIVE cluster
sample_cid = None
for cid in df_plot['cid']:
    if cluster_dict[cid].get('status') == 'responsive' and 'bin_tsi_details' in cluster_dict[cid]:
        sample_cid = cid
        break

if sample_cid is None:
    print("No responsive clusters found to define time bins.")
    exit()

for b in cluster_dict[sample_cid]['bin_tsi_details']:
    t_center = win_start + (b['bin_idx'] * (bin_ms/1000.0)) + (bin_ms/2000.0)
    times.append(t_center)

for cid in df_plot['cid']:
    info = cluster_dict[cid]
    sel_row, res_row = [], []

    if 'bin_tsi_details' in info and info.get('status') == 'responsive':
        for b in info['bin_tsi_details']:
            if b['is_selective']:
                sel_row.append(b['tsi'])
                res_row.append(np.nan)
            elif not np.isnan(b.get('tsi', np.nan)):
                sel_row.append(np.nan)
                res_row.append(1) 
            else:
                sel_row.append(np.nan); res_row.append(np.nan)
    else:
        # Unresponsive or no details -> Empty row (transparent/white)
        # OR use a specific value for 'Unresponsive' background if desired
        sel_row = [np.nan] * len(times)
        res_row = [np.nan] * len(times)

    matrix_selective.append(sel_row)
    matrix_responsive.append(res_row)

# --- 4. Custom Visuals ---
custom_rdylgn = LinearSegmentedColormap.from_list("SagePink", [EXT_SAGE, "#FDFDFD", EXT_PINK])
navy_cmap = ListedColormap([EXT_NAVY])

# --- 5. Plotting (Subplot Structure) ---
fig, (ax, ax_stim) = plt.subplots(2, 1, figsize=(16, 14), gridspec_kw={'height_ratios': [15, 1]}, sharex=True)
fig.patch.set_facecolor('white')

# Background: Responsive (Subtle Alpha)
sns.heatmap(matrix_responsive, cmap=navy_cmap, alpha=0.15, cbar=False, 
            yticklabels=False, xticklabels=10, ax=ax, zorder=1)

# Foreground: Selective (Significant)
sns.heatmap(matrix_selective, cmap=custom_rdylgn, center=0, vmin=-1, vmax=1,
            yticklabels=False, xticklabels=10, ax=ax, zorder=2,
            cbar_kws={'label': 'Selectivity Index (TSI)'})

# Update heatmap formatting
ax.set_ylabel(f"Neurons (n={len(df_plot)})", fontweight='bold', fontsize=28, labelpad=20)
# Title removed as requested

# Customize the colorbar label/ticks
cbar = ax.collections[1].colorbar
cbar.set_label('Selectivity Index', fontweight='bold', fontsize=24, labelpad=20)
cbar.ax.tick_params(labelsize=20)

# --- 6. Layer Labels & Dividers ---
current_y = 0
layer_order = ["L1", "L2/3", "L4", "L5a", "L5b", "L6a", "L6b"]
for layer_name in layer_order:
    n_clusters = len(df_plot[df_plot['layer'] == layer_name])
    if n_clusters > 0:
        ax.axhline(current_y + n_clusters, color=EXT_NAVY, linewidth=2, alpha=0.6)
        ax.text(0.5, current_y + (n_clusters/2), layer_name, 
                va='center', ha='left', fontweight='bold', fontsize=24, color=EXT_NAVY)
        current_y += n_clusters

# Stimulus Marker at 0s
try:
    times_arr = np.array(times)
    t0_idx = np.argmin(np.abs(times_arr - 0))
    ax.axvline(x=t0_idx, color=EXT_NAVY, linestyle='--', linewidth=3, alpha=0.8)
    ax.text(t0_idx, -0.5, 'STIM ON', color=EXT_NAVY, fontweight='bold', ha='center', fontsize=20)
except: pass

# --- 7. Bottom: Texture Stimulus Visualization ---
times_array = np.array(times)
stim_y = np.zeros_like(times_array)

# Ramp: -1 to 0
ramp_mask = (times_array >= -1.0) & (times_array <= -0.05)
if np.any(ramp_mask):
    t_min = times_array[ramp_mask].min()
    t_max = times_array[ramp_mask].max()
    if t_max > t_min:
        stim_y[ramp_mask] = (times_array[ramp_mask] - t_min) / (t_max - t_min)
    else:
        stim_y[ramp_mask] = 1.0

# Hold: 0 to 5.0
hold_mask = (times_array > -0.05) & (times_array <= 5.0)
stim_y[hold_mask] = 1.0

ax_stim.fill_between(np.arange(len(times)), 0, stim_y, color=EXT_NAVY, alpha=0.8)
ax_stim.set_ylim(-0.2, 1.2)
ax_stim.set_yticks([]) 
ax_stim.spines['top'].set_visible(False)
ax_stim.spines['right'].set_visible(False)
ax_stim.spines['left'].set_visible(False)
ax_stim.set_ylabel("Texture", fontweight='bold', fontsize=20, rotation=0, labelpad=50, va='center')

# Final Formatting
xticks = ax_stim.get_xticks()
ax_stim.set_xticklabels([f"{times[int(i)]:.1f}" if (0 <= i < len(times)) else "" for i in xticks], fontsize=20)
ax_stim.set_xlabel("Time from Stimulus (s)", fontweight='bold', fontsize=28)

plt.tight_layout()
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches='tight')
plt.close(fig)

print(f"Done! Poster-ready heatmap saved to: {OUTPUT_PATH}")
