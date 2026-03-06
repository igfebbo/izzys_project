import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

# 1. Config
POM_DIR = "/home/izzy/data/kathis_POm_clusters_FDR.0.1"
# VPM_DIR = "/home/izzy/data/kathis_VPM_clusters_FDR" # Can switch to this for VPM
OUTPUT_PATH = "/home/izzy/data/results_plots/thalamus/POm_Neuron_Distribution_Pie.png"

# Poster Aesthetics
EXT_NAVY = '#0E2346'
EXT_WHITE = '#FFFFFF'

# "POm Pink Color Scheme" - A gradient of premium pinks/reds
# High-contrast palette for poster
COLOR_SELECTIVE = '#0E2346' # Navy
COLOR_RESPONSIVE = '#C57B75' # Muted Terracotta
COLOR_UNRESPONSIVE = '#EAE3DF' # Warm Grey

# 2. Data Aggregation
counts = {
    'Selective': 0,
    'Responsive': 0,
    'Unresponsive': 0
}

if not os.path.exists(POM_DIR):
    raise FileNotFoundError(f"Directory {POM_DIR} not found.")

pkl_files = [f for f in os.listdir(POM_DIR) if f.endswith('.pkl')]

for f_name in pkl_files:
    f_path = os.path.join(POM_DIR, f_name)
    with open(f_path, 'rb') as f:
        data = pickle.load(f)
    
    for cid, info in data['cluster_data'].items():
        status = info.get('status', '')
        
        # We only care about neurons that were classified in our ROIs
        if status == 'responsive':
            # Check for any selective bins (using FDR-corrected tags)
            is_any_selective = False
            if info.get('bin_tsi_details'):
                for bin_info in info['bin_tsi_details']:
                    if bin_info.get('is_selective'):
                        is_any_selective = True
                        break
            
            if is_any_selective:
                counts['Selective'] += 1
            else:
                counts['Responsive'] += 1
        elif status == 'unresponsive':
            counts['Unresponsive'] += 1

total_n = sum(counts.values())
print(f"Aggregation complete.")
print(f"Total Persistent POm Neurons: {total_n}")
print(f"Counts: {counts}")

# 3. Plotting
fig, ax = plt.subplots(figsize=(15, 15))
fig.patch.set_facecolor(EXT_WHITE)

labels = [
    f"Selective\n(n={counts['Selective']})", 
    f"Responsive\n(n={counts['Responsive']})", 
    f"Unresponsive\n(n={counts['Unresponsive']})"
]
values = [counts['Selective'], counts['Responsive'], counts['Unresponsive']]
colors = [COLOR_SELECTIVE, COLOR_RESPONSIVE, COLOR_UNRESPONSIVE]

# Slightly explode the Selective portion for emphasis
explode = (0.08, 0, 0) 

wedges, texts, autotexts = ax.pie(
    values, 
    labels=labels, 
    autopct='%1.1f%%', 
    startangle=140, 
    colors=colors,
    explode=explode,
    pctdistance=0.75,
    wedgeprops={'edgecolor': 'white', 'linewidth': 4},
    textprops={'color': EXT_NAVY, 'fontweight': 'bold', 'fontsize': 45}
)

# Customize percentage text for readability
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontsize(40)

# Aspect ratio ensures circle
ax.axis('equal')  

plt.title(f"POm Population Distribution\n(n={total_n})", 
          fontweight='bold', pad=80, color=EXT_NAVY, fontsize=55)

plt.tight_layout()
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
plt.savefig(OUTPUT_PATH, dpi=300)
plt.close()

print(f"Pie chart saved to {OUTPUT_PATH}")
