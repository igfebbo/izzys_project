import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

# 1. Setup paths
files = [
    '/home/izzy/data/if46/day_2/analysis_1/if46_TSI_Cortex_FDR_0.05.pkl',
    '/home/izzy/data/if47/day_1/analysis_1/if47_TSI_Cortex_FDR_0.05.pkl',
    '/home/izzy/data/if48/day_1/analysis_1/if48_TSI_Cortex_FDR_0.05.pkl'
]
output_folder = "/home/izzy/data/results_plots/"
os.makedirs(output_folder, exist_ok=True)

# Plotting config & Palette (Matching User Image Style)
EXT_NAVY = '#1C2C46'  # Darker Blue/Navy
EXT_GREY = '#CBD5DB'  # Light Blue-Grey fill
EXT_RED = '#A62A2A'   # Deep Red for markers
EXT_WHITE = '#FFFFFF'

# 2. Data Processing
cortex_counts = {}
bin_ms = 100 
analysis_start_ms = -1000
total_neurons = 0

for f_path in files:
    if not os.path.exists(f_path): continue
    with open(f_path, "rb") as f:
        d = pickle.load(f)
    
    bin_ms = d.get('metadata', {}).get('bin_ms', 100)
    win_start = d.get('metadata', {}).get('analysis_win', [-1.0])[0]
    
    for cid, info in d['cluster_data'].items():
        if info.get('is_responsive') and info.get('status') != 'mua_or_noise':
            details = info.get('bin_tsi_details', [])
            has_baseline_sel = False
            for bin_info in details:
                t_center = win_start + (bin_info['bin_idx'] * (bin_ms/1000.0)) + (bin_ms/2000.0)
                if t_center < 0 and bin_info.get('is_selective'):
                    has_baseline_sel = True; break
            
            if has_baseline_sel: continue
            total_neurons += 1
            for bin_info in details:
                if bin_info.get('is_selective', False):
                    b_idx = bin_info['bin_idx']
                    cortex_counts[b_idx] = cortex_counts.get(b_idx, 0) + 1

# 3. Prepare vectors
max_bin = max(cortex_counts.keys()) if cortex_counts else 34
bins = range(max_bin + 1)
half_bin = bin_ms / 2.0
times = [analysis_start_ms + (b * bin_ms + half_bin) for b in bins]
counts = [cortex_counts.get(b, 0) for b in bins]

# 4. Plotting
fig, ax = plt.subplots(figsize=(14, 8))
fig.patch.set_facecolor(EXT_WHITE)

# Draw the recruitment curve with red markers
ax.plot(times, counts, color=EXT_NAVY, linewidth=2.5, marker='o', 
        markersize=6, markerfacecolor=EXT_RED, markeredgecolor=EXT_NAVY, 
        label=f'Cortex neurons (n={total_neurons})', zorder=3)

# Fill with the light grey palette
ax.fill_between(times, counts, color=EXT_GREY, alpha=0.7, zorder=2)

# Grid - matching the light appearance in the image
ax.grid(True, linestyle='-', alpha=0.3, zorder=1)

# Annotations (matching stim onset line)
ax.axvline(0, color=EXT_NAVY, linestyle='-', linewidth=1.5, alpha=0.3)

# Aesthetics
ax.set_ylim(0, 6) 
ax.set_xlim(-1000, 6000)

ax.set_title("Cortical Selective Recruitment Over Time", fontsize=28, fontweight='bold', pad=20)
ax.set_xlabel("Time relative to stimulus onset (ms)", fontsize=22, fontweight='bold')
ax.set_ylabel("Number of Selective Neurons", fontsize=22, fontweight='bold')
ax.tick_params(axis='both', which='major', labelsize=16)

ax.legend(fontsize=18, frameon=True)

# Remove top/right spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(2)
ax.spines['bottom'].set_linewidth(2)

plt.tight_layout()
save_path = os.path.join(output_folder, "Cortex_Selective_Recruitment_Time.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Success! Cortex Selective Recruitment plot saved to: {save_path}")
