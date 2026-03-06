import pickle
import numpy as np
import matplotlib.pyplot as plt
import os

# 1. Config
MOUSE = "if46"
DAY = 2
CID = 182
PKL_PATH = f"/home/izzy/data/{MOUSE}/day_{DAY}/analysis_1/{MOUSE}_TSI_full_trial.pkl"
OUTPUT_PATH = f"/home/izzy/data/results_plots/cortex/{MOUSE}_cid{CID}_abs_tsi_over_time.png"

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
# Bins are sequential, 200ms each
times = []
abs_tsi = []
is_selective = []

for b in bin_details:
    # Center of the bin for plotting
    t_center = win_start + (b['bin_idx'] * (bin_ms/1000.0)) + (bin_ms/2000.0)
    times.append(t_center)
    abs_tsi.append(abs(b['tsi']))
    is_selective.append(b['is_selective'])

# 3. Plotting
fig, ax = plt.subplots(figsize=(14, 8))
fig.patch.set_facecolor(EXT_WHITE)
ax.set_facecolor(EXT_WHITE)

# Plot absolute TSI line
ax.plot(times, abs_tsi, color=EXT_NAVY, linewidth=4, alpha=0.8, label="|TSI|")

# Highlight selective bins
sel_times = [times[i] for i in range(len(times)) if is_selective[i]]
sel_vals = [abs_tsi[i] for i in range(len(times)) if is_selective[i]]
if sel_times:
    ax.scatter(sel_times, sel_vals, color='red', s=150, zorder=5, label="Selective (p<0.01)")

# Aesthetics
ax.axvline(0, color=EXT_NAVY, linestyle='-', alpha=0.3, linewidth=3)
ax.set_xlabel("Time from stimulus onset (s)", fontweight='bold')
ax.set_ylabel("Absolute TSI", fontweight='bold')
ax.set_title(f"Absolute Texture Selectivity Index over Time (CID {CID})", fontweight='bold', pad=25, color=EXT_NAVY)

ax.set_ylim(-0.05, 1.05)
ax.set_xlim(meta['analysis_win'])

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
for spine in ax.spines.values():
    spine.set_linewidth(2)

ax.grid(True, linestyle=':', alpha=0.4, color=EXT_NAVY)
ax.legend(frameon=True, facecolor='white', edgecolor=EXT_NAVY, fontsize=18)

plt.tight_layout()
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
plt.savefig(OUTPUT_PATH, dpi=300)
print(f"Plot saved to {OUTPUT_PATH}")
