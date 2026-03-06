import pickle
import numpy as np
import matplotlib.pyplot as plt
import os

# 1. Config
MOUSE = "if46"
DAY = 2
PKL_PATH = f"/home/izzy/data/{MOUSE}/day_{DAY}/analysis_1/{MOUSE}_TSI_full_trial.pkl"
OUTPUT_PATH = f"/home/izzy/data/results_plots/cortex/{MOUSE}_selective_distribution_depth.png"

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
if not os.path.exists(PKL_PATH):
    print(f"Error: {PKL_PATH} not found.")
    exit()

with open(PKL_PATH, "rb") as f:
    data = pickle.load(f)

cluster_data = data['cluster_data']

# 3. Identify Selective Neurons
selective_depths = []
all_depths = []

for cid, info in cluster_data.items():
    depth = info.get('depth', 0)
    all_depths.append(depth)
    
    # A neuron is "selective" if it has at least one selective bin
    bin_details = info.get('bin_tsi_details', [])
    if any(b.get('is_selective', False) for b in bin_details):
        selective_depths.append(depth)

print(f"Total Clusters: {len(all_depths)}")
print(f"Selective Clusters: {len(selective_depths)}")

# 4. Binning
bin_size = 150 # microns
depth_min = 0
depth_max = 1402 # Typical max depth
bins = np.arange(depth_min, depth_max + bin_size, bin_size)

# Histogram for selective neurons
counts, bin_edges = np.histogram(selective_depths, bins=bins)
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

# Filter out bins with zero counts for cleaner plotting if desired, 
# but a full profile is usually better.
# Also, probe depth is usually plotted with 0 at the top (surface).

# 5. Plotting
fig, ax = plt.subplots(figsize=(10, 12))
fig.patch.set_facecolor(EXT_WHITE)
ax.set_facecolor(EXT_WHITE)

#  plot vertical line plot
ax.plot(counts, bin_centers, color=EXT_NAVY, linewidth=4, marker='o', markersize=6, markerfacecolor=EXT_PINK, markeredgecolor=EXT_NAVY, label='Selective Neurons')

# Fill the area between the line and the Y-axis for a "profile" look
ax.fill_betweenx(bin_centers, 0, counts, color=EXT_NAVY, alpha=0.2)

# Set the x-axis to range from 0 to 5
ax.set_xlim(0, 8)

# Aesthetics
ax.set_xlabel("Number of Selective Neurons", fontweight='bold')
ax.set_ylabel("Depth from Probe Tip (μm)", fontweight='bold')
ax.set_title(f"Distribution of Selective Neurons (if46_day_2)\nn={len(selective_depths)} selective / {len(all_depths)} total", 
             fontweight='bold', pad=30, color=EXT_NAVY)

# Invert Y axis so deeper is lower (or as per probe convention)
# Usually, 0 is the tip or surface. If depth increases with deeper insertion:
ax.invert_yaxis() 

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
for spine in ax.spines.values():
    spine.set_linewidth(2)

ax.grid(True, axis='x', linestyle=':', alpha=0.4, color=EXT_NAVY)

plt.tight_layout()
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
plt.savefig(OUTPUT_PATH, dpi=300)
print(f"Plot saved to {OUTPUT_PATH}")
