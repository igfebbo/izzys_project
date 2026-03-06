import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

# 1. Setup paths and parameters
files = [
    "/home/izzy/data/if31/day_1/analysis_1/if31_TSI_full_trial.pkl",
    "/home/izzy/data/if33/day_1/analysis_1/if33_TSI_full_trial.pkl"
]

output_folder = "/home/izzy/data/results_plots/"
os.makedirs(output_folder, exist_ok=True)

# Poster Aesthetics
EXT_NAVY = '#0E2346'
EXT_WHITE = '#FFFFFF'
EXT_SAGE = '#BACDB0'
EXT_PINK = '#E8C1C5'

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 20,
    'axes.labelsize': 25,
    'axes.titlesize': 30,
    'figure.facecolor': EXT_WHITE,
    'axes.facecolor': EXT_WHITE,
    'savefig.facecolor': EXT_WHITE,
})

# Categories
# Hierarchy: Selective > Responsive > Persistent
counts = {
    'Selective': 0,
    'Responsive': 0,
    'Persistent': 0
}

# 2. Data Processing
for f_path in files:
    if not os.path.exists(f_path):
        print(f"Warning: {f_path} not found.")
        continue
    
    with open(f_path, "rb") as f:
        d = pickle.load(f)
    
    for cid, info in d['cluster_data'].items():
        # Filter for Shank 2 (VPM Neurons)
        if info.get('shank', 0) > 1.0:
            status = info.get('status', '')
            
            # Skip noise/mua or non-persistent
            if status not in ['responsive', 'unresponsive']:
                continue
                
            # Check for any selectivity
            is_any_selective = False
            if info.get('bin_tsi_details'):
                for bin_info in info['bin_tsi_details']:
                    if bin_info.get('is_selective'):
                        is_any_selective = True
                        break
            
            if is_any_selective:
                counts['Selective'] += 1
            elif info.get('is_responsive'):
                counts['Responsive'] += 1
            else:
                counts['Persistent'] += 1

total_n = sum(counts.values())
print(f"Total Persistent Neurons on Shank 2: {total_n}")
print(f"Counts: {counts}")

# 3. Plotting
save_path = os.path.join(output_folder, "vpm_neuron_distribution_pie.png")
fig, ax = plt.subplots(figsize=(20, 20))
fig.patch.set_facecolor(EXT_WHITE)

labels = [f"Selective\n(n={counts['Selective']})", 
          f"Responsive\n(n={counts['Responsive']})", 
          f"Persistent\n(n={counts['Persistent']})"]
values = [counts['Selective'], counts['Responsive'], counts['Persistent']]
colors = [EXT_NAVY, EXT_SAGE, EXT_PINK]

# Explode the Selective slice
explode = (0.05, 0, 0) 

wedges, texts, autotexts = ax.pie(
    values, 
    labels=labels, 
    autopct='%1.1f%%', 
    startangle=140, 
    colors=colors,
    explode=explode,
    pctdistance=0.75,
    textprops={'color': EXT_NAVY, 'fontweight': 'bold', 'fontsize': 50}
)

# Customizing percentage text
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontsize(50)

# Equal aspect ratio ensures that pie is drawn as a circle.
ax.axis('equal')  
plt.title(f"VPM Neuron Distribution (n={total_n})", fontweight='bold', pad=100, color=EXT_NAVY, fontsize=65)

plt.tight_layout()
print(f"Saving pie chart to {save_path}...")
plt.savefig(save_path, facecolor=fig.get_facecolor(), dpi=300)
plt.close()
print("Done.")
