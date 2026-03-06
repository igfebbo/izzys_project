import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import sem

# 1. Setup paths and parameters
files = [
    "/home/izzy/data/if31/day_1/analysis_1/if31_TSI_full_trial.pkl",
    "/home/izzy/data/if33/day_1/analysis_1/if33_TSI_full_trial.pkl"
]

output_folder = "/home/izzy/data/results_plots/"
os.makedirs(output_folder, exist_ok=True)

ANALYSIS_START_MS = -1000
BIN_MS = 200

# Poster Aesthetics
EXT_NAVY = '#0E2346'
EXT_WHITE = '#FFFFFF'
EXT_SAGE = '#BACDB0'
EXT_PINK = '#E8C1C5'

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'legend.fontsize': 12,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12
})

# 2. Data Aggregation
# We want to aggregate ALL absolute TSI values for responsive Shank 2 units across both mice
# Structure: bin_to_vals[bin_idx] = [abs_tsi_unit1, abs_tsi_unit2, ...]
bin_to_vals = {}

total_units_found = 0

for f_path in files:
    if not os.path.exists(f_path):
        print(f"Warning: {f_path} not found.")
        continue
    
    with open(f_path, "rb") as f:
        d = pickle.load(f)
    
    for cid, info in d['cluster_data'].items():
        # Filter for responsive Shank 2 neurons
        if info.get('status') == 'responsive' and info.get('shank', 0) > 1.0:
            total_units_found += 1
            if 'bin_tsi_details' in info:
                for bin_info in info['bin_tsi_details']:
                    b_idx = bin_info['bin_idx']
                    abs_tsi = abs(bin_info['tsi'])
                    
                    if b_idx not in bin_to_vals:
                        bin_to_vals[b_idx] = []
                    bin_to_vals[b_idx].append(abs_tsi)

print(f"Aggregated data for {total_units_found} responsive Shank 2 VPM neurons.")

# 3. Calculate Population Stats
bins = sorted(bin_to_vals.keys())
times = [ANALYSIS_START_MS + (b * BIN_MS) for b in bins]
means = [np.mean(bin_to_vals[b]) for b in bins]
sems = [sem(bin_to_vals[b]) if len(bin_to_vals[b]) > 1 else 0 for b in bins]

# 4. Plotting
save_path = os.path.join(output_folder, "temporal_mean_abs_tsi_shank2.png")
fig, ax = plt.subplots(figsize=(10, 6))
fig.patch.set_facecolor(EXT_WHITE)
ax.set_facecolor(EXT_WHITE)

# Plot mean line
ax.plot(times, means, label=f"VPM neurons (n={total_units_found})", color=EXT_NAVY, linewidth=2.5)

# Plot SEM shading
ax.fill_between(times, 
                np.array(means) - np.array(sems), 
                np.array(means) + np.array(sems), 
                color=EXT_SAGE, alpha=0.4)

# Add stimulus onset line
ax.axvline(0, color=EXT_NAVY, linestyle='-', linewidth=2, alpha=0.3)
ax.text(50, 0.9, 'Stimulus Onset', color=EXT_NAVY, alpha=0.8, fontweight='bold')

# Axes labels and title
ax.set_xlabel("Time relative to stimulus onset (ms)", fontweight='bold')
ax.set_ylabel("Mean |TSI|", fontweight='bold')
ax.set_title("Population Texture Selectivity Magnitude Over Time (Shank 2)", fontweight='bold', pad=20)

# Aesthetics refinement
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_color(EXT_NAVY)
ax.spines['bottom'].set_color(EXT_NAVY)

ax.grid(True, linestyle=':', alpha=0.4, color=EXT_NAVY)
ax.legend(frameon=True, facecolor='white', edgecolor=EXT_NAVY)
ax.set_ylim(0, 1.0)
ax.set_xlim(ANALYSIS_START_MS, times[-1])

plt.tight_layout()

print(f"Saving plot to {save_path}...")
plt.savefig(save_path, facecolor=fig.get_facecolor(), dpi=300)
plt.close()

print("Success!")
