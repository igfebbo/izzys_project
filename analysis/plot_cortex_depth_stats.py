import pickle
import numpy as np
import matplotlib.pyplot as plt
import os

# 1. Config
MOUSE = "if46"
DAY = 2
PKL_PATH = f"/home/izzy/data/{MOUSE}/day_{DAY}/analysis_1/{MOUSE}_TSI_full_trial_consecbins.pkl"
OUTPUT_PATH = f"/home/izzy/data/results_plots/cortex/{MOUSE}_depth_recruitment.png"

# Poster Aesthetics
EXT_NAVY = '#0E2346'
EXT_WHITE = '#FFFFFF'
EXT_SAGE = '#3D5A5A'  # Darkened Sage
EXT_PINK = '#A64D54'  # Darkened Pink

# Layer Map (from adjust_pkl_for_layermap.py)
SHIFT = 60
ATLAS_LAYERS = [
    {"name": "L1",   "top": 0,    "bottom": 141,   "color": "#E8E8E8"},
    {"name": "L2/3", "top": 141,  "bottom": 419,   "color": "#DCDCDC"},
    {"name": "L4",   "top": 419,  "bottom": 626,   "color": "#D1D1D1"},
    {"name": "L5a",  "top": 626,  "bottom": 733,   "color": "#C6C6C6"},
    {"name": "L5b",  "top": 733,  "bottom": 1006,  "color": "#BBBBBB"},
    {"name": "L6a",  "top": 1006, "bottom": 1294,  "color": "#B0B0B0"},
    {"name": "L6b",  "top": 1294, "bottom": 1366,  "color": "#A5A5A5"},
]

# 2. Load Data
if not os.path.exists(PKL_PATH):
    raise FileNotFoundError(f"Could not find {PKL_PATH}")

with open(PKL_PATH, 'rb') as f:
    data = pickle.load(f)

cluster_data = data['cluster_data']

# 3. Process Data
# Define bins for depth (0 to 1400, 50um bins)
bin_size = 50 # um
depth_bins = np.arange(0, 1401, bin_size) # Start at 0 to exclude negative depths
bin_centers = depth_bins[:-1] + bin_size/2

resp_counts = np.zeros(len(bin_centers))
sel_counts = np.zeros(len(bin_centers))

for cid, info in cluster_data.items():
    p_depth = info['depth']
    c_depth = p_depth - SHIFT
    
    # Exclude negative shifted depth
    if c_depth < 0:
        continue
        
    # Responsive check
    is_resp = info.get('is_responsive', False) or info.get('status') == 'responsive'
    
    # Selective check
    is_sel = False
    if 'bin_tsi_details' in info:
        is_sel = any(b_info.get('is_selective', False) for b_info in info['bin_tsi_details'])
    
    # Find bin index
    b_idx = np.searchsorted(depth_bins, c_depth) - 1
    if 0 <= b_idx < len(bin_centers):
        if is_resp:
            resp_counts[b_idx] += 1
        if is_sel:
            sel_counts[b_idx] += 1

# 4. Plotting
fig, ax = plt.subplots(figsize=(12, 16)) # Slightly taller for poster
fig.patch.set_facecolor(EXT_WHITE)
ax.set_facecolor(EXT_WHITE)

# Depth axis setup
ax.set_ylim(1400, 0)
ax.set_title("Cortical Recruitment", fontweight='bold', color=EXT_NAVY, pad=40, fontsize=45)
ax.set_ylabel("Cortical Depth (µm)", fontweight='bold', fontsize=35, labelpad=20)
ax.set_xlabel("Neuron Count", fontweight='bold', fontsize=35, labelpad=20)
ax.grid(True, linestyle=':', alpha=0.3, color=EXT_NAVY)

# Shade layers
for l in ATLAS_LAYERS:
    ax.axhspan(l['top'], l['bottom'], color=l['color'], alpha=0.2, zorder=0)
    ax.text(-0.8, (l['top'] + l['bottom'])/2, l['name'], 
            va='center', ha='right', fontweight='bold', color=EXT_NAVY, fontsize=28)

# Plot 1: Responsive (Navy) - Shaded back to y-axis
ax.plot(resp_counts, bin_centers, color=EXT_NAVY, marker='o', markersize=12, linewidth=5, label="Responsive", zorder=3)
ax.fill_betweenx(bin_centers, 0, resp_counts, color=EXT_NAVY, alpha=0.15, zorder=2)

# Plot 2: Selective (Pink) - Shaded back to y-axis
ax.plot(sel_counts, bin_centers, color=EXT_PINK, marker='o', markersize=12, linewidth=5, label="Selective", zorder=5)
ax.fill_betweenx(bin_centers, 0, sel_counts, color=EXT_PINK, alpha=0.25, zorder=4)

# Spines & Ticks
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(4)
ax.spines['bottom'].set_linewidth(4)
ax.tick_params(labelsize=28, width=4, length=12)

ax.legend(frameon=True, facecolor='white', edgecolor=EXT_NAVY, fontsize=28, loc='lower right', borderpad=1)

plt.tight_layout(rect=[0.12, 0.05, 1, 0.95]) # More room for larger labels
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
plt.savefig(OUTPUT_PATH, dpi=300)
print(f"Poster-ready depth plot saved to {OUTPUT_PATH}")
