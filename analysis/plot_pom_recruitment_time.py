import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

# 1. Setup paths
files = [
    "/home/izzy/data/kathis_POm_clusters_FDR.0.1/kl15_day_1_POm_TSI.pkl",
    "/home/izzy/data/kathis_POm_clusters_FDR.0.1/kl16_day_1_POm_TSI.pkl",
    "/home/izzy/data/kathis_POm_clusters_FDR.0.1/kl17_day_1_POm_TSI.pkl"
]
output_folder = "/home/izzy/data/results_plots/thalamus/"
os.makedirs(output_folder, exist_ok=True)

# Plotting config & Palette (POm Pink Theme)
EXT_NAVY = '#0E2346'  # Oxford Blue (Line & Markers)
EXT_PINK = '#C57B75'  # Muted Terracotta (Fill)
EXT_BERRY = '#0E2346' # Navy (Lines/Markers)
EXT_WHITE = '#FFFFFF'

# 2.Data Processing
pom_counts = {}
max_bin_idx = 0
unique_selective_cids = set()

for f_path in files:
    if not os.path.exists(f_path):
        print(f"Skipping: {f_path} (not found)")
        continue
    
    with open(f_path, "rb") as f:
        d = pickle.load(f)
    
    metadata = d.get('metadata', {})
    bin_ms = metadata.get('bin_ms', 100)
    win_start = metadata.get('analysis_win', [-1.0])[0]
    
    for cid, info in d['cluster_data'].items():
        details = info.get('bin_tsi_details', [])
        if not details: continue
        
        has_sel = False
        for bin_info in details:
            b_idx = bin_info['bin_idx']
            max_bin_idx = max(max_bin_idx, b_idx)
            
            if bin_info.get('is_selective', False):
                pom_counts[b_idx] = pom_counts.get(b_idx, 0) + 1
                has_sel = True
        
        if has_sel: unique_selective_cids.add(cid)

print(f"Total Unique POm Selective Neurons: {len(unique_selective_cids)}")

# 3. Prepare vectors for plotting
bins = range(max_bin_idx + 1)
# Calculate time vector
# Assumes standard 100ms bins starting at -1.0s
analysis_start_ms = -1000
bin_step_ms = 100
times = [(analysis_start_ms + (b * bin_step_ms) + (bin_step_ms/2)) for b in bins]
counts = [pom_counts.get(b, 0) for b in bins]

# 4. Plotting
fig, ax = plt.subplots(figsize=(14, 8))
fig.patch.set_facecolor(EXT_WHITE)

# Draw the recruitment curve
ax.plot(times, counts, color=EXT_BERRY, linewidth=4, marker='o', 
        markersize=12, markerfacecolor=EXT_PINK, markeredgecolor=EXT_BERRY, zorder=3)

# Fill with the pink palette
ax.fill_between(times, counts, color=EXT_PINK, alpha=0.6, zorder=2)

# Annotations
ax.axvline(0, color=EXT_NAVY, linestyle='--', linewidth=3, alpha=0.8)
max_y = max(counts) + 1 if counts else 10
ax.text(50, max_y * 0.9, 'STIM ONSET', color=EXT_NAVY, fontweight='bold', fontsize=22)

# Aesthetics
# Aesthetics
ax.set_ylim(0, 3.2)
ax.set_yticks([0, 1, 2, 3])
ax.set_xlim(-1000, 4000) # Similar to VPM plot range

ax.set_xlabel("Time relative to stimulus (ms)", fontsize=24, fontweight='bold', labelpad=15)
ax.set_ylabel("Selective Neurons (POm)", fontsize=24, fontweight='bold', labelpad=15)
ax.tick_params(axis='both', which='major', labelsize=18)

# Remove top/right spines for premium look
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(2)
ax.spines['bottom'].set_linewidth(2)

plt.tight_layout()
save_path = os.path.join(output_folder, "POm_Selective_Recruitment_Time.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Success! POm Selective Recruitment plot saved to: {save_path}")
