import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

# 1. Config
FILES = [
    '/home/izzy/data/if46/day_2/analysis_1/if46_TSI_Cortex_FDR_0.05.pkl',
    '/home/izzy/data/if47/day_1/analysis_1/if47_TSI_Cortex_FDR_0.05.pkl',
    '/home/izzy/data/if48/day_1/analysis_1/if48_TSI_Cortex_FDR_0.05.pkl'
]
OUTPUT_PATH = "/home/izzy/data/results_plots/Cortex_Combined_Distribution_Pie.png"

# Poster Aesthetics
EXT_WHITE = '#FFFFFF'
EXT_NAVY = '#0E2346'

# Colors matched to the poster style
CORTEX_COLORS = {
    'Selective': '#1C2C46',   # navy
    'Responsive': '#CBD5DB',  # light grey-blue
    'Unresponsive': '#EAE3DF' # warm grey / bone
}

def generate_combined_cortex_pie(files, colors):
    print(f"Aggregating cortical data from {len(files)} sessions...")
    
    counts = {'Selective': 0, 'Responsive': 0, 'Unresponsive': 0}
    
    for p in files:
        if not os.path.exists(p):
            print(f"Warning: {p} not found.")
            continue
            
        with open(p, 'rb') as f:
            data = pickle.load(f)
        
        for cid, info in data['cluster_data'].items():
            status = info.get('status', '')
            
            if status == 'responsive':
                # Check for any selective bins (FDR-corrected)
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
    print(f"Total Persistent Cortical Neurons (Pooled): {total_n}")
    print(f"Counts: {counts}")

    # Plotting
    fig, ax = plt.subplots(figsize=(15, 15))
    fig.patch.set_facecolor(EXT_WHITE)

    labels = [
        f"Selective\n(n={counts['Selective']})", 
        f"Responsive\n(n={counts['Responsive']})", 
        f"Unresponsive\n(n={counts['Unresponsive']})"
    ]
    values = [counts['Selective'], counts['Responsive'], counts['Unresponsive']]
    pie_colors = [colors['Selective'], colors['Responsive'], colors['Unresponsive']]

    explode = (0.08, 0, 0) 

    wedges, texts, autotexts = ax.pie(
        values, 
        labels=labels, 
        autopct='%1.1f%%', 
        startangle=140, 
        colors=pie_colors,
        explode=explode,
        pctdistance=0.75,
        labeldistance=1.05,
        wedgeprops={'edgecolor': 'white', 'linewidth': 4},
        textprops={'color': EXT_NAVY, 'fontweight': 'bold', 'fontsize': 40}
    )

    for i, autotext in enumerate(autotexts):
        autotext.set_color('white' if i < 1 else EXT_NAVY)
        autotext.set_fontsize(35)

    ax.axis('equal')  
    plt.title(f"Cortical Population Distribution \n(n={total_n})", 
              fontweight='bold', pad=100, color=EXT_NAVY, fontsize=55)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches='tight') 
    plt.close()
    print(f"Combined pie chart saved to {OUTPUT_PATH}")

if __name__ == "__main__":
    generate_combined_cortex_pie(FILES, CORTEX_COLORS)
