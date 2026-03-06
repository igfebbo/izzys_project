import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

# 1. Setup paths (Using the new high-confidence VPM data)
files = [
    "/home/izzy/data/if31/day_1/analysis_1/if31_TSI_full_trial_FDR_0.01.pkl",
    "/home/izzy/data/if33/day_1/analysis_1/if33_TSI_full_trial_FDR_0.01.pkl"
]
output_folder = "/home/izzy/data/results_plots/thalamus/"
os.makedirs(output_folder, exist_ok=True)

# Plotting config & Palette (Sage Theme)
EXT_NAVY = '#0E2346'  # Oxford Blue (Line & Markers)
EXT_SAGE = '#BACDB0'  # Sage (Main Fill & Markers)
EXT_WHITE = '#FFFFFF'

# 2. Data Processing
vpm_counts = {}
bin_ms = 100 # Default fallback
analysis_start_ms = -1000

for f_path in files:
    if not os.path.exists(f_path):
        print(f"Skipping: {f_path} (not found)")
        continue
    
    with open(f_path, "rb") as f:
        d = pickle.load(f)
    
    mouse_id = d['mouse']
    bin_ms = d.get('metadata', {}).get('bin_ms', 100)
    win_start = d.get('metadata', {}).get('analysis_win', [-1.0])[0]
    analysis_start_ms = int(win_start * 1000)
    
    for cid, info in d['cluster_data'].items():
        # Consistency Check: Match Shank 1.0 and exclude baseline selectivity
        if info.get('is_responsive') and info.get('shank') == 1.0:
            details = info.get('bin_tsi_details', [])
            
            # Baseline selectivity check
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
                    vpm_counts[b_idx] = vpm_counts.get(b_idx, 0) + 1

# 3. Prepare vectors for plotting
bins = range(max(vpm_counts.keys()) + 1) if vpm_counts else range(35)
half_bin = bin_ms / 2.0
times = [analysis_start_ms + (b * bin_ms + half_bin) for b in bins]
counts = [vpm_counts.get(b, 0) for b in bins]

# 4. Plotting
fig, ax = plt.subplots(figsize=(14, 8))
fig.patch.set_facecolor(EXT_WHITE)

# Draw the recruitment curve
ax.plot(times, counts, color=EXT_NAVY, linewidth=4, marker='o', 
        markersize=12, markerfacecolor=EXT_SAGE, markeredgecolor=EXT_NAVY, zorder=3)

# Fill with the sage green palette
ax.fill_between(times, counts, color=EXT_SAGE, alpha=0.6, zorder=2)

# Annotations
ax.axvline(0, color=EXT_NAVY, linestyle='--', linewidth=3, alpha=0.8)
max_y = max(counts) + 1 if counts else 10
ax.text(50, max_y * 0.9, 'STIM ONSET', color=EXT_NAVY, fontweight='bold', fontsize=22)

# Aesthetics
ax.set_ylim(0, 6)
ax.set_xlim(-1000, 6000)

ax.set_xlabel("Time relative to stimulus (ms)", fontsize=24, fontweight='bold', labelpad=15)
ax.set_ylabel("Selective Neurons", fontsize=24, fontweight='bold', labelpad=15)
ax.tick_params(axis='both', which='major', labelsize=18)

# Remove top/right spines for premium look
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(2)
ax.spines['bottom'].set_linewidth(2)

plt.tight_layout()
save_path = os.path.join(output_folder, "VPM_Selective_Recruitment_Time.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Success! VPM Selective Recruitment plot saved to: {save_path}")
print(f"Total selective neurons processed: {sum(1 for f in files for cid, info in pickle.load(open(f, 'rb'))['cluster_data'].items() if info.get('is_responsive') and info.get('shank')==1.0)}")