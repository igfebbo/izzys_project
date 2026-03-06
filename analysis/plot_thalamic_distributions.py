import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

# 1. Config
VPM_FILES = [
    "/home/izzy/data/if31/day_1/analysis_1/if31_TSI_full_trial_FDR_0.01.pkl",
    "/home/izzy/data/if33/day_1/analysis_1/if33_TSI_full_trial_FDR_0.01.pkl"
]
POM_DIR = "/home/izzy/data/kathis_POm_clusters_FDR.0.1"
OUTPUT_DIR = "/home/izzy/data/results_plots/thalamus/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Poster Aesthetics
EXT_WHITE = '#FFFFFF'
EXT_NAVY = '#0E2346'

# --- PALETTES ---
VPM_COLORS = {
    'Selective': '#0E2346',   # oxford blue
    'Responsive': '#BACDB0',  # ash grey 
    'Unresponsive': '#E8C1C5' # cotton rose
}

POM_COLORS = {
    'Selective': '#0E2346',   # oxford blue 
    'Responsive': '#D1A7AB',  # muted dusty rose
    'Unresponsive': '#F2EAEA' # soft porcelain blush
}

def generate_pie(input_source, roi_name, colors):
    print(f"\nProcessing {roi_name}...")
    
    counts = {'Selective': 0, 'Responsive': 0, 'Unresponsive': 0}
    
    if isinstance(input_source, str):
        if not os.path.exists(input_source):
            print(f"Warning: {input_source} not found.")
            return
        pkl_files = [os.path.join(input_source, f) for f in os.listdir(input_source) if f.endswith('.pkl')]
    else:
        pkl_files = input_source

    for f_path in pkl_files:
        if not os.path.exists(f_path):
            print(f"Warning: {f_path} not found.")
            continue
            
        with open(f_path, 'rb') as f:
            data = pickle.load(f)
        
        # Get metadata for baseline masking
        win_start = data.get('metadata', {}).get('analysis_win', [-1.0])[0]
        bin_ms = data.get('metadata', {}).get('bin_ms', 100)
        
        for cid, info in data['cluster_data'].items():
            status = info.get('status', '')
            
            if status == 'responsive':
                details = info.get('bin_tsi_details', [])
                
                # Check for baseline selectivity (Consistency with heatmap)
                has_baseline_sel = False
                is_any_selective = False
                
                for b_info in details:
                    t_center = win_start + (b_info['bin_idx'] * (bin_ms/1000.0)) + (bin_ms/2000.0)
                    if b_info.get('is_selective'):
                        if t_center < 0:
                            has_baseline_sel = True
                        else:
                            is_any_selective = True
                
                if has_baseline_sel:
                    # In heatmap, we excluded the whole neuron.
                    # For the pie chart, if it has baseline selectivity, should it be Unresponsive or just removed?
                    # User said "remove the cluster", so we treat it as if it didn't pass quality control.
                    continue

                if is_any_selective:
                    counts['Selective'] += 1
                else:
                    counts['Responsive'] += 1
            elif status == 'unresponsive':
                counts['Unresponsive'] += 1

    total_n = sum(counts.values())
    print(f"Total Persistent {roi_name} Neurons: {total_n}")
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
    plt.title(f"Population Distribution \n(n={total_n})", 
              fontweight='bold', pad=100, color=EXT_NAVY, fontsize=55)

    save_path = os.path.join(OUTPUT_DIR, f"{roi_name}_Neuron_Distribution_Pie.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight') 
    plt.close()
    print(f"Pie chart saved to {save_path}")

# Run for both (VPM now uses if31/if33 specific files)
generate_pie(VPM_FILES, "VPM", VPM_COLORS)
generate_pie(POM_DIR, "POm", POM_COLORS)
