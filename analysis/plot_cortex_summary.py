import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import sem

# 1. Setup paths and parameters
files = [
    "/home/izzy/data/if46/day_2/analysis_1/if46_TSI_full_trial.pkl",
    "/home/izzy/data/if47/day_1/analysis_1/if47_TSI_full_trial.pkl",
    "/home/izzy/data/if48/day_1/analysis_1/if48_TSI_full_trial.pkl"
]

output_folder = "/home/izzy/data/results_plots/cortex/"
os.makedirs(output_folder, exist_ok=True)

ANALYSIS_START_MS = -1000
BIN_MS = 200

# Poster Aesthetics
EXT_NAVY = '#1C2C46'
EXT_LIGHT_NAVY = '#CBD5DB'
EXT_WHITE = '#FFFFFF'
EXT_RED = '#A62A2A'    # Selective highlight dots
EXT_GREY = '#EAE3DF'    # Unresponsive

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
bin_to_vals = {}
bin_to_sig_count = {}
# Counts: Selective (n=13), Responsive (n=53), Unresponsive (n=44)
counts = {'Selective': 0, 'Responsive': 0, 'Unresponsive': 0}

total_responsive_n = 0

for f_path in files:
    if not os.path.exists(f_path):
        print(f"Warning: {f_path} not found.")
        continue
    
    with open(f_path, "rb") as f:
        d = pickle.load(f)
    
    for cid, info in d['cluster_data'].items():
        status = info.get('status', 'unclassified')
        
        if status == 'responsive':
            total_responsive_n += 1
            is_any_selective = False
            
            if 'bin_tsi_details' in info:
                for b_info in info['bin_tsi_details']:
                    b_idx = b_info['bin_idx']
                    abs_tsi = abs(b_info['tsi'])
                    is_sig = b_info.get('is_selective', False)
                    
                    # Magnitude update
                    bin_to_vals.setdefault(b_idx, []).append(abs_tsi)
                    
                    # Recruitment update
                    if is_sig:
                        bin_to_sig_count[b_idx] = bin_to_sig_count.get(b_idx, 0) + 1
                        is_any_selective = True
            
            if is_any_selective:
                counts['Selective'] += 1
            else:
                counts['Responsive'] += 1
                
        elif status == 'unresponsive':
            counts['Unresponsive'] += 1

# --- PLOT 1: Mean Absolute TSI Magnitude ---
bins = sorted(bin_to_vals.keys())
times = [ANALYSIS_START_MS + (b * BIN_MS) for b in bins]
means = [np.mean(bin_to_vals[b]) for b in bins]
sems = [sem(bin_to_vals[b]) if len(bin_to_vals[b]) > 1 else 0 for b in bins]

fig1, ax1 = plt.subplots(figsize=(10, 6))
ax1.plot(times, means, label=f"Cortex neurons (n={total_responsive_n})", color=EXT_NAVY, linewidth=2.5)
ax1.fill_between(times, np.array(means) - np.array(sems), np.array(means) + np.array(sems), color=EXT_NAVY, alpha=0.2)
ax1.axvline(0, color=EXT_NAVY, linestyle='-', linewidth=2, alpha=0.3)
ax1.text(50, 0.9, 'Stimulus Onset', color=EXT_NAVY, alpha=0.8, fontweight='bold')
ax1.set_xlabel("Time relative to stimulus onset (ms)", fontweight='bold')
ax1.set_ylabel("Mean |TSI|", fontweight='bold')
ax1.set_title("Cortical Selectivity Magnitude Over Time", fontweight='bold', pad=20)
ax1.set_ylim(0, 1.0)
ax1.spines['top'].set_visible(False); ax1.spines['right'].set_visible(False)
ax1.grid(True, linestyle=':', alpha=0.4, color=EXT_NAVY)
ax1.legend()
plt.tight_layout()
fig1.savefig(os.path.join(output_folder, "cortex_mean_abs_tsi.png"), dpi=300)

# --- PLOT 2: Selective Recruitment count ---
sig_counts = [bin_to_sig_count.get(b, 0) for b in bins]

fig2, ax2 = plt.subplots(figsize=(10, 6))
ax2.plot(times, sig_counts, label=f"Cortex neurons (n={total_responsive_n})", color=EXT_RED, linewidth=2.5, marker='o', markersize=6, markerfacecolor=EXT_RED)
ax2.fill_between(times, sig_counts, color=EXT_RED, alpha=0.2)
ax2.axvline(0, color=EXT_NAVY, linestyle='-', linewidth=2, alpha=0.3)
ax2.set_xlabel("Time relative to stimulus onset (ms)", fontweight='bold')
ax2.set_ylabel("Number of Selective Neurons", fontweight='bold')
ax2.set_title("Cortical Selective Recruitment Over Time", fontweight='bold', pad=20)
ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)
ax2.grid(True, linestyle=':', alpha=0.4, color=EXT_NAVY)
ax2.legend()
plt.tight_layout()
fig2.savefig(os.path.join(output_folder, "cortex_selective_recruitment.png"), dpi=300)

# --- PLOT 3: Cluster Status Pie Chart ---
fig3, ax3 = plt.subplots(figsize=(12, 12))
fig3.patch.set_facecolor(EXT_WHITE)

labels = [
    f"Selective\n(n={counts['Selective']})", 
    f"Responsive\n(n={counts['Responsive']})", 
    f"Unresponsive\n(n={counts['Unresponsive']})"
]
values = [counts['Selective'], counts['Responsive'], counts['Unresponsive']]
pie_colors = [EXT_NAVY, EXT_LIGHT_NAVY, EXT_GREY]

# Slightly explode the Selective portion for emphasis
explode = (0.08, 0, 0) 

wedges, texts, autotexts = ax3.pie(
    values, 
    labels=labels, 
    autopct='%1.1f%%', 
    startangle=140, 
    colors=pie_colors,
    explode=explode,
    pctdistance=0.75,
    labeldistance=1.05,
    wedgeprops={'edgecolor': 'white', 'linewidth': 4},
    textprops={'color': EXT_NAVY, 'fontweight': 'bold', 'fontsize': 30}
)

# Customize percentage text for readability
for i, autotext in enumerate(autotexts):
    autotext.set_color('white' if i != 2 else EXT_NAVY) # White text for dark segments
    autotext.set_fontsize(25)

ax3.axis('equal')  
ax3.set_title(f"Cortical Population Distribution \n(n={counts['Selective'] + counts['Responsive'] + counts['Unresponsive']})", 
          fontweight='bold', pad=60, color=EXT_NAVY, fontsize=35)

plt.tight_layout()
fig3.savefig(os.path.join(output_folder, "cortex_cluster_pie.png"), dpi=300, bbox_inches='tight')

print(f"Plots saved to {output_folder}")
