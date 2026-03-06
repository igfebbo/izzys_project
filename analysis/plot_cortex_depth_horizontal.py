import pickle
import numpy as np
import matplotlib.pyplot as plt
import os

# 1. Config
MOUSE = "if46"
DAY = 2
PKL_PATH = f"/home/izzy/data/{MOUSE}/day_{DAY}/analysis_1/{MOUSE}_TSI_full_trial_consecbins_aligned.pkl"
OUTPUT_PATH = f"/home/izzy/data/results_plots/cortex/{MOUSE}_depth_recruitment_horizontal.png"

# Poster Aesthetics (Matching Recruitment Plot)
EXT_NAVY = '#1C2C46'
EXT_GREY = '#CBD5DB'
EXT_RED = '#A62A2A'
EXT_WHITE = '#FFFFFF'

# Layer Map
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
    # Fallback to current FDR 0.05 file if aligned one not found (though user asked for aligned)
    # But since we are creating a horizontal plot scipt from scratch, checking for aligned first
    if not os.path.exists(PKL_PATH):
       print(f"File {PKL_PATH} not found.")

with open(PKL_PATH, 'rb') as f:
    data = pickle.load(f)

cluster_data = data['cluster_data']

# 3. Process Data
# Define bins for depth (0 to 1400, 50um bins)
bin_size = 50 # um
depth_bins = np.arange(0, 1401, bin_size) 
bin_centers = depth_bins[:-1] + bin_size/2

resp_counts = np.zeros(len(bin_centers))
sel_counts = np.zeros(len(bin_centers))

for cid, info in cluster_data.items():
    # Use aligned depth directly
    c_depth = info.get('cortical_depth', -1)
    
    # Exclude negative depth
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
fig, ax = plt.subplots(figsize=(18, 8)) # Wider to accommodate legend
fig.patch.set_facecolor(EXT_WHITE)
ax.set_facecolor(EXT_WHITE)

# Depth axis setup (Horizontal)
ax.set_xlim(0, 1400)
# No title as requested
ax.set_xlabel("Cortical Depth (µm)", fontweight='bold', fontsize=30, labelpad=20)
ax.set_ylabel("Neuron Count", fontweight='bold', fontsize=30, labelpad=20)
ax.grid(True, linestyle=':', alpha=0.3, color=EXT_NAVY)

# Shade layers (Vertical Spans)
for i, l in enumerate(ATLAS_LAYERS):
    # Alternating shading
    shade_color = '#DCDCDC' if i % 2 == 0 else 'none'
    ax.axvspan(l['top'], l['bottom'], color=shade_color, alpha=0.3, zorder=0)
    
    # Place layer labels at the top
    ax.text((l['top'] + l['bottom'])/2, ax.get_ylim()[1]*0.95 if ax.get_ylim()[1] > 1 else 0.95, l['name'], 
            transform=ax.get_xaxis_transform(),
            va='top', ha='center', fontweight='bold', color=EXT_NAVY, fontsize=24)

# Plot 1: Responsive (Navy) - Horizontal - MAIN POPULATION
ax.plot(bin_centers, resp_counts, color=EXT_NAVY, marker='o', markersize=8, linewidth=4, label="Responsive", zorder=2)
ax.fill_between(bin_centers, resp_counts, color=EXT_NAVY, alpha=0.25, zorder=1) # Increased visibility

# Plot 2: Selective (Red) - Horizontal - HIGHLIGHT SUBSET
ax.plot(bin_centers, sel_counts, color=EXT_RED, marker='o', markersize=10, markerfacecolor=EXT_RED, markeredgecolor=EXT_WHITE, markeredgewidth=2, linewidth=3, label="Selective", zorder=4)
ax.fill_between(bin_centers, sel_counts, color=EXT_RED, alpha=0.3, zorder=3) # Shaded Red

# Spines & Ticks
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(3)
ax.spines['bottom'].set_linewidth(3)
ax.tick_params(labelsize=24, width=3, length=10)

ax.legend(frameon=True, facecolor='white', edgecolor=EXT_NAVY, fontsize=24, 
          loc='center left', bbox_to_anchor=(1, 0.5), borderpad=1)

# Adjust layout to make room for legend on the right
plt.tight_layout(rect=[0, 0, 0.85, 1]) 
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
plt.savefig(OUTPUT_PATH, dpi=300)
print(f"Poster-ready horizontal depth plot saved to {OUTPUT_PATH}")
