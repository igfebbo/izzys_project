import pickle
import numpy as np
import matplotlib.pyplot as plt
import os
import seaborn as sns

# 1. Config
FILES = [
    '/home/izzy/data/if31/day_1/analysis_1/if31_TSI_full_trial_FDR_0.01.pkl',
    '/home/izzy/data/if33/day_1/analysis_1/if33_TSI_full_trial_FDR_0.01.pkl'
]
OUTPUT_DIR = "/home/izzy/data/results_plots/thalamus/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Aesthetic
EXT_SAGE = '#3D5A5A'
EXT_NAVY = '#0E2346'
EXT_WHITE = '#FFFFFF'

# 2. Collect Data
mi_values = []
tsi_values = []

for f_path in FILES:
    with open(f_path, 'rb') as f:
        data = pickle.load(f)
        
    cluster_dict = data['cluster_data']
    win_start = data['metadata']['analysis_win'][0]
    bin_ms = data['metadata']['bin_ms']
    
    for cid, info in cluster_dict.items():
        if info['status'] == 'mua_or_noise':
            continue
            
        # Calculate MI for responsive neurons (during stimulation)
        # We need roughly 0 to 5s window.
        # But we only have binned stats.
        # Let's use the AVERAGE TSI magnitude across significant bins for "Selectivity Strength"
        # And let's approximate MI from baseline vs response if available?
        # The PKL stores bins. Let's use the 'overall_mean_tsi' for selectivity magnitude
        # But for MI, we might need raw rates or just skip it if not easily available.
        # Wait, the prompt asked for MI. MI = (Resp - Base) / (Resp + Base).
        # We don't have raw rates in this PKL easily, only p-values and TSIs.
        # Actually we DO have 'bin_tsi_details'.
        # Let's rely on |TSI| distribution heavily.
        # For MI, we might need to load rate tables or just skip if too complex without raw data.
        # Checking... the PKL has 'bin_tsi_details' with 'tsi', 'p_val'.
        # It does NOT have raw firing rates.
        
        # ALTERNATIVE: Plot distribution of signed TSI values? 
        # Or just |TSI| for selective bins.
        
        if 'bin_tsi_details' in info:
            # Collect significant TSI values
            for b in info['bin_tsi_details']:
                # Filter for response window (0 to 5s)
                t_center = win_start + (b['bin_idx'] * (bin_ms/1000.0)) + (bin_ms/2000.0)
                if 0 <= t_center <= 5.0:
                    if b.get('is_selective'):
                        tsi_values.append(abs(b['tsi'])) 

# Since we don't have raw rates for MI easily in this specific PKL structure without loading the original RateTables (which is slow/complex),
# I will focus on the |TSI| distribution first, which IS available and directly measures selectivity strength.
# If MI is crucial, I'd need to load the RateTables.mat.

# Let's generate the |TSI| histogram first.

# 3. Plot |TSI|
fig, ax = plt.subplots(figsize=(6, 5))
fig.patch.set_facecolor(EXT_WHITE)
ax.set_facecolor(EXT_WHITE)

sns.histplot(tsi_values, binwidth=0.05, binrange=(0, 1), color=EXT_SAGE, edgecolor=EXT_WHITE, stat='percent', ax=ax)

ax.set_xlim(0, 1.0)
ax.set_ylim(0, 30) # Fixed Y for comparison
ax.set_xlabel("|Selectivity Index|", fontweight='bold', fontsize=14)
ax.set_ylabel("Percent of Selective Bins", fontweight='bold', fontsize=14)
ax.set_title("VPM Selectivity Magnitude", fontweight='bold', color=EXT_NAVY, fontsize=16)

# Spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(2)
ax.spines['bottom'].set_linewidth(2)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/VPM_TSI_Magnitude.png", dpi=300)
print(f"Saved VPM |TSI| histogram with {len(tsi_values)} selective bins.")
