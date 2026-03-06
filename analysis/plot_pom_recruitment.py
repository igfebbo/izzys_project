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

# Plotting config & Palette (Softened Pink Theme to match POm Pie)
EXT_NAVY = '#0E2346'  # Oxford Blue (Line & Markers)
EXT_ROSE = '#D1A7AB'  # Muted Dusty Rose
EXT_WHITE = '#FFFFFF'

# 2. Data Processing
pom_counts = {}
bin_ms = 100 
analysis_start_ms = -1000

for f_path in files:
    if not os.path.exists(f_path):
        print(f"Skipping: {f_path} (not found)")
        continue
    
    with open(f_path, "rb") as f:
        d = pickle.load(f)
    
    bin_ms = d.get('metadata', {}).get('bin_ms', 100)
    win_start = d.get('metadata', {}).get('analysis_win', [-1.0])[0]
    analysis_start_ms = int(win_start * 1000)
    
    for cid, info in d['cluster_data'].items():
        # High-quality/Persistent and Responsive only
        if info.get('is_responsive') and info.get('status') != 'mua_or_noise':
            details = info.get('bin_tsi_details', [])
            
            # Filter out neurons with baseline selectivity (Consistency with VPM)
            has_baseline_sel = False
            for bin_info in details:
                t_center = win_start + (bin_info['bin_idx'] * (bin_ms/1000.0)) + (bin_ms/2000.0)
                if t_center < 0 and bin_info.get('is_selective'):
                    has_baseline_sel = True
                    break
            
            if has_baseline_sel:
                continue

            # Accumulate significant bins
            for bin_info in details:
                if bin_info.get('is_selective', False):
                    b_idx = bin_info['bin_idx']
                    pom_counts[b_idx] = pom_counts.get(b_idx, 0) + 1

# 3. Prepare vectors for plotting
# Ensure we cover the full range of bins
max_bin = max(pom_counts.keys()) if pom_counts else 34
bins = range(max_bin + 1)
half_bin = bin_ms / 2.0
times = [analysis_start_ms + (b * bin_ms + half_bin) for b in bins]
counts = [pom_counts.get(b, 0) for b in bins]

# 4. Plotting
fig, ax = plt.subplots(figsize=(14, 8))
fig.patch.set_facecolor(EXT_WHITE)

# Draw the recruitment curve
ax.plot(times, counts, color=EXT_NAVY, linewidth=4, marker='o', 
        markersize=12, markerfacecolor=EXT_ROSE, markeredgecolor=EXT_NAVY, zorder=3)

# Fill with the softened pink palette
ax.fill_between(times, counts, color=EXT_ROSE, alpha=0.4, zorder=2)

# Annotations
ax.axvline(0, color=EXT_NAVY, linestyle='--', linewidth=3, alpha=0.8)
max_y = max(counts) + 1 if counts else 5
ax.text(50, max_y * 0.9, 'STIM ONSET', color=EXT_NAVY, fontweight='bold', fontsize=22)

# Aesthetics
ax.set_ylim(0, 6)
ax.set_xlim(-1000, 6000)

ax.set_xlabel("Time relative to stimulus (ms)", fontsize=24, fontweight='bold', labelpad=15)
ax.set_ylabel("Selective Neurons", fontsize=24, fontweight='bold', labelpad=15)
ax.tick_params(axis='both', which='major', labelsize=18)

# Remove top/right spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(2)
ax.spines['bottom'].set_linewidth(2)

plt.tight_layout()
save_path = os.path.join(output_folder, "POm_Selective_Recruitment_Time.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Success! POm Selective Recruitment plot saved to: {save_path}")
