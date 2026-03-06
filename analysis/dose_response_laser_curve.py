import pickle
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import matplotlib.cm as cm

# 1. Load the data
file_path = "/home/izzy/data/results_plots/cortex/if46_day_2_laser_results.pkl"
with open(file_path, 'rb') as f:
    data = pickle.load(f)

# 2. Extract and Filter
plot_rows = []
primary_info = [] # Store (cid, depth) for the color mapping

for cid, info in data.items():
    dr = info['dose_response']
    depth = info['depth']
    
    # Identify Primary: Significant, Fast (<10ms), and Excited (>0Hz) at ANY laser intensity
    is_primary = False
    for block_name, stats in dr.items():
        # Skip baseline and non-laser blocks if necessary
        if 'mw' not in stats or stats['mw'] <= 0:
            continue
            
        is_fast = stats.get('latency_ms') is not None and stats['latency_ms'] <= 10
        is_excited = stats['peak_delta_hz'] > 0
        
        if stats.get('is_significant') and is_fast and is_excited:
            is_primary = True
            break
            
    if is_primary:
        primary_info.append({'cid': cid, 'depth': depth})
        for block_name, stats in dr.items():
            plot_rows.append({
                'cid': cid, 'mw': stats['mw'], 
                'delta_hz': stats['peak_delta_hz'], 'depth': depth
            })

df = pd.DataFrame(plot_rows)

if df.empty:
    print("No primary responders found.")
else:
    plt.figure(figsize=(10, 6))
    
    # 3. Setup Colormap for Depth
    # Using 'viridis' or 'plasma'—surface (0) will be one color, deep will be another
    norm = plt.Normalize(df['depth'].min(), df['depth'].max())
    colormap = cm.viridis 

    # 4. Plot individual lines color-coded by depth
    for item in primary_info:
        cid = item['cid']
        depth = item['depth']
        cell_data = df[df['cid'] == cid].sort_values('mw')
        
        plt.plot(cell_data['mw'], cell_data['delta_hz'], 
                 color=colormap(norm(depth)), alpha=0.5, linewidth=1.5)

    # 5. Plot the Population Mean (Bold)
    summary = df.groupby('mw')['delta_hz'].agg(['mean', 'sem']).reset_index()
    plt.errorbar(summary['mw'], summary['mean'], yerr=summary['sem'], 
                 fmt='-o', color='black', linewidth=4, markersize=10, 
                 label=f'Mean (n={len(primary_info)})', capsize=5, zorder=10)

    # 6. Add Colorbar for Depth
    sm = plt.cm.ScalarMappable(cmap=colormap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=plt.gca(), label='Neuron Depth ($\mu$m)')
    cbar.ax.invert_yaxis() # Invert so 0 is at the top of the colorbar visually

    # Formatting
    plt.xlabel('Laser Intensity (mw)', fontsize=12, fontweight='bold')
    plt.ylabel('Peak $\Delta$ Firing Rate (Hz)', fontsize=12, fontweight='bold')
    plt.title(f'Primary Responders: Dose-Response by Depth\nMouse if46 Day 2', fontsize=13)
    plt.legend(loc='upper left')
    plt.grid(True, linestyle=':', alpha=0.6)
    
    plt.savefig("/home/izzy/data/results_plots/cortex/if46_day_2_depth_dose_response.png", dpi=300)
    plt.show()

    print(f"Plotted {len(primary_info)} primary neurons color-coded by depth.")