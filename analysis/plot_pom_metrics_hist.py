import pickle
import numpy as np
import matplotlib.pyplot as plt
import os
import seaborn as sns

# 1. Config
FILES = [
    '/home/izzy/data/kathis_POm_clusters_FDR.0.1/kl15_day_1_POm_TSI.pkl'
]
OUTPUT_DIR = "/home/izzy/data/results_plots/thalamus/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Aesthetic
EXT_PINK = '#A64D54'
EXT_NAVY = '#0E2346'
EXT_WHITE = '#FFFFFF'

# 2. Collect Data
# For comparison to VPM, we follow the same logic.
tsi_values = []

for f_path in FILES:
    if not os.path.exists(f_path):
        print(f"File not found: {f_path}")
        continue
        
    with open(f_path, 'rb') as f:
        data = pickle.load(f)
        
    cluster_dict = data['cluster_data']
    win_start = data['metadata']['analysis_win'][0]
    bin_ms = data['metadata']['bin_ms']
    
    for cid, info in cluster_dict.items():
        if info['status'] == 'mua_or_noise':
            continue
            
        if 'bin_tsi_details' in info:
            for b in info['bin_tsi_details']:
                # Filter for response window (0 to 5s)
                t_center = win_start + (b['bin_idx'] * (bin_ms/1000.0)) + (bin_ms/2000.0)
                if 0 <= t_center <= 5.0:
                    if b.get('is_selective'): # Include only selective bins for fair comparison
                        tsi_values.append(abs(b['tsi'])) 

# 3. Plot |TSI|
fig, ax = plt.subplots(figsize=(6, 5)) 
fig.patch.set_facecolor(EXT_WHITE)
ax.set_facecolor(EXT_WHITE)

# Use Pink
sns.histplot(tsi_values, binwidth=0.05, binrange=(0, 1), color=EXT_PINK, edgecolor=EXT_WHITE, stat='percent', ax=ax)

# Same Axis limits for direct visual comparison
ax.set_xlim(0, 1.0)
ax.set_ylim(0, 30) # Fixed Y for comparison with VPM
ax.set_xlabel("|Selectivity Index|", fontweight='bold', fontsize=14)
ax.set_ylabel("Percent of Selective Bins", fontweight='bold', fontsize=14)
ax.set_title("POm Selectivity Magnitude", fontweight='bold', color=EXT_NAVY, fontsize=16)

# Spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(2)
ax.spines['bottom'].set_linewidth(2)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/POm_TSI_Magnitude.png", dpi=300)
print(f"Saved POm |TSI| histogram with {len(tsi_values)} selective bins.")
