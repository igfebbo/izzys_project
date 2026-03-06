import pickle
import numpy as np
import matplotlib.pyplot as plt
import os

# 1. Config
MOUSE = "kl15"
DAY = 1
CID = 167
PKL_PATH = f"/home/izzy/data/kathis_POm_clusters_FDR.0.1/kl15_day_1_POm_TSI.pkl"
OUTPUT_PATH = f"/home/izzy/data/results_plots/thalamus/{MOUSE}_cid{CID}_tsi_over_time.png"

# Poster Aesthetics
EXT_NAVY = '#0E2346'
EXT_WHITE = '#FFFFFF'
EXT_SAGE = '#BACDB0'
EXT_PINK = '#E8C1C5'

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 20,
    'axes.labelsize': 25,
    'axes.titlesize': 30,
    'xtick.labelsize': 20,
    'ytick.labelsize': 20,
})

# 2. Load Data
with open(PKL_PATH, "rb") as f:
    data = pickle.load(f)

meta = data['metadata']
bin_ms = meta['bin_ms']
win_start = meta['analysis_win'][0]

cluster_info = data['cluster_data'][CID]
bin_details = cluster_info['bin_tsi_details']

# Extract values
times = []
tsi = []
is_selective = []

for b in bin_details:
    t_center = win_start + (b['bin_idx'] * (bin_ms/1000.0)) + (bin_ms/2000.0)
    times.append(t_center)
    tsi.append(b['tsi'])
    is_selective.append(b['is_selective'])

# 3. Plotting
fig, ax = plt.subplots(figsize=(14, 8))
fig.patch.set_facecolor(EXT_WHITE)
ax.set_facecolor(EXT_WHITE)

# Convert to numpy arrays for masking
times = np.array(times)
tsi = np.array(tsi)

# Plotting Logic: Dotted for Non-responsive, Solid for Responsive
# 1. Full dotted line at zero where NaNs are replaced by 0.0
# This fills the "gaps" with a dotted line at the baseline.
tsi_filled = np.nan_to_num(tsi, nan=0.0)
ax.plot(times, tsi_filled, color=EXT_NAVY, linestyle=':', linewidth=5, alpha=0.4, label="Non-responsive (TSI=0)")

# 2. Solid TSI line (will have gaps where NaNs are)
# This will overlay precisely on the dotted line for active segments
ax.plot(times, tsi, color=EXT_NAVY, linewidth=5, alpha=1.0, zorder=3, label="Responsive")

# Highlight selective bins
sel_times = times[np.array(is_selective)]
sel_vals = tsi[np.array(is_selective)]
if len(sel_times) > 0:
    ax.scatter(sel_times, sel_vals, color='red', s=150, zorder=5, label="Selective (p<0.01)")

# Aesthetics
ax.axhline(0, color=EXT_NAVY, linestyle='-', alpha=0.3, linewidth=3)
ax.axvline(0, color=EXT_NAVY, linestyle='-', alpha=0.3, linewidth=3)

# Label preference
ax.text(6.05, 0.8, 'Rough', color=EXT_PINK, fontweight='bold', fontsize=20, va='center')
ax.text(6.05, -0.8, 'Smooth', color=EXT_SAGE, fontweight='bold', fontsize=20, va='center')

ax.set_xlabel("Time from stimulus onset (s)", fontweight='bold')
ax.set_ylabel("TSI", fontweight='bold')
ax.set_title(f"Texture Selectivity Index over Time", fontweight='bold', pad=25, color=EXT_NAVY)

ax.set_ylim(-1.05, 1.05)
ax.set_xlim(meta['analysis_win'][0], meta['analysis_win'][1] + 0.8) # Room for labels

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
for spine in ax.spines.values():
    spine.set_linewidth(2)

ax.grid(True, linestyle=':', alpha=0.4, color=EXT_NAVY)
ax.legend(frameon=True, facecolor='white', edgecolor=EXT_NAVY, fontsize=18, loc='upper left')

plt.tight_layout()
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
plt.savefig(OUTPUT_PATH, dpi=300)
print(f"Plot saved to {OUTPUT_PATH}")
